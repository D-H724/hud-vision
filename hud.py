"""
HUD Vision - helmet-style heads-up display on a live camera, rendered in Full HD or higher.

camera -> YOLO26 detection + BoT-SORT tracking (worker thread)
       -> track confirmation, label voting, de-duplication
       -> ranging (optical or Depth Anything) -> closing speed / time-to-contact -> threat
       -> HUD at native screen resolution (targets, primary lock, contacts, alerts, telemetry)

Run:
    python hud.py                      # webcam 0, best model for your hardware, fullscreen
    python hud.py --windowed           # in a window instead of fullscreen
    python hud.py --depth              # add Depth Anything V2 metric depth
    python hud.py --source clip.mp4    # video file (or an image) instead of the webcam
    python hud.py --source phone       # the phone's own camera via its browser (no app), over Wi-Fi
    python hud.py --source http://192.168.1.20:8080/video   # phone IP-camera app over Wi-Fi
    python hud.py --list-cameras       # find the index of a phone connected as a webcam
    python hud.py --calibrate          # print the focal length when you stand exactly 2 m away
    python hud.py --source phone --collect   # also save frames for training (see TRAINING in README)

Keys: Q/Esc quit, F fullscreen, O filter (all / priority only), S snapshot,
      D depth view, C mark this frame for training (with --collect), H show key help
"""
import argparse
import hashlib
import json
import math
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from render import HUDRenderer, PairingScreen
from vision import MetricDepth, TrackManager, alerts_for, focal_from_hfov, REAL_SIZE_M

HERE = Path(__file__).resolve().parent
WINDOW = "HUD Vision"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ------------------------------------------------------------------ capture
class LiveCamera:
    """Reads the camera on its own thread and always hands out the newest frame (low latency)."""

    def __init__(self, cap):
        self.cap = cap
        self.cond = threading.Condition()
        self.frame, self.ok, self.seq, self.read_seq = None, True, 0, 0
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            ok, f = self.cap.read()
            with self.cond:
                self.ok, self.frame = ok, f
                self.seq += 1
                self.cond.notify_all()
            if not ok:
                break

    def read(self, timeout=2.0):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > self.read_seq or not self.ok, timeout)
            self.read_seq = self.seq
            return self.ok and self.frame is not None, self.frame

    def release(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


class FileSource:
    def __init__(self, path):
        self.image = cv2.imread(path) if Path(path).suffix.lower() in IMAGE_EXT else None
        self.cap = None if self.image is not None else cv2.VideoCapture(path)
        if self.image is None and not self.cap.isOpened():
            raise SystemExit(f"Could not open source {path}")
        self.next_t = 0.0

    def read(self):
        if self.image is not None:
            # an image plays like a 30 FPS camera: wait only for the rest of the frame interval
            now = time.perf_counter()
            self.next_t = max(self.next_t + 1 / 30, now)
            time.sleep(max(0.0, self.next_t - now))
            return True, self.image.copy()
        return self.cap.read()

    def fps(self):
        return self.cap.get(cv2.CAP_PROP_FPS) if self.cap else 30.0

    def release(self):
        if self.cap:
            self.cap.release()


def open_camera(index, want_w, want_h):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF] if os.name == "nt" else [cv2.CAP_ANY]
    for be in backends:
        cap = cv2.VideoCapture(index, be)
        if cap.isOpened():
            break
    else:
        raise SystemExit(f"Could not open camera {index}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # needed for HD at 30 FPS
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, want_w)                        # driver picks its best match
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, want_h)
    cap.set(cv2.CAP_PROP_FPS, 30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def open_stream(url):
    """Network camera, e.g. a phone IP-camera app (http://.../video or rtsp://...)."""
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise SystemExit(f"Could not open stream {url} (check the phone app is streaming and the URL)")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def is_blank(frame):
    """True for a (nearly) all-black frame: what a phone-webcam driver such as DroidCam sends
    when its PC client is not connected to the phone (black, or black with a small 'no phone'
    icon). A real camera, even in a dark room, has sensor noise over most of the image."""
    gray = cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA),
                        cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray < 6)) > 0.93


NO_PICTURE_HELP = """\
  This camera opens but sends only black frames.
  A laptop webcam: open its privacy shutter, check the camera on/off key (often F10 or a key
  with a camera icon), and make sure the room is not completely dark.
  A phone webcam app (DroidCam): its PC client is not connected to the phone:
    1. Unlock the phone. If it asks "Allow USB debugging?", tick "Always allow" and tap Allow.
       (If no prompt appears: unplug and replug the cable, or in Developer options tap
        "Revoke USB debugging authorizations" and replug.)
    2. Open the DroidCam app on the phone and leave it on screen.
    3. In the DroidCam PC client choose USB, then press Start: the phone picture must show there.
    4. Then run:  python hud.py --list-cameras   and use the index marked LIVE."""


def list_cameras(max_index=6):
    """Print every camera Windows exposes (a phone used as a webcam appears here too)."""
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)   # quiet probe failures
    except Exception:
        pass
    found = blank_seen = False
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(i)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
            f, blank = None, True
            for _ in range(15):                     # cameras often send a few dark frames on start
                ok, img = cap.read()
                if ok:
                    f = img
                    if not is_blank(img):
                        blank = False
                        break
            if f is not None:
                found = True
                blank_seen |= blank
                state = "NO PICTURE (black)" if blank else "LIVE"
                print(f"  camera {i}: {f.shape[1]}x{f.shape[0]}  {state:<18}  ->  python hud.py --source {i}")
        cap.release()
    if not found:
        print("  no cameras found")
    elif blank_seen:
        print()
        print(NO_PICTURE_HELP)


# ------------------------------------------------------------------ recording
class Recorder:
    """
    Encodes video on its own thread so recording never slows the HUD.
    Live sources are written on a fixed 30 FPS clock (frames repeated as needed), so the
    file plays back in real time whatever the HUD frame rate was. Files keep their own FPS.
    """

    def __init__(self, path, size, fps, realtime):
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        if not self.writer.isOpened():
            raise SystemExit(f"Could not open {path} for writing")
        self.fps, self.realtime = fps, realtime
        self.t0, self.written = None, 0
        self.q = queue.Queue(maxsize=8)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            frame, repeats = item
            for _ in range(repeats):
                self.writer.write(frame)

    def write(self, frame, t):
        if not self.realtime:
            repeats = 1
        else:
            if self.t0 is None:
                self.t0 = t
            due = int((t - self.t0) * self.fps) + 1
            repeats = max(0, due - self.written)
        if repeats:
            self.written += repeats
            self.q.put((frame, repeats))

    def close(self):
        self.q.put(None)
        self.thread.join()
        self.writer.release()


# ------------------------------------------------------------------ detection worker
class Detector:
    """YOLO detection + tracking (and optional depth) for one frame; runs on a worker thread."""

    def __init__(self, model, track_kw, depth_model=None, depth_every=3):
        self.model, self.track_kw = model, track_kw
        self.depth_model, self.depth_every = depth_model, max(1, depth_every)
        self.depth_map, self.i = None, 0

    def __call__(self, frame, t_capture):
        t0 = time.perf_counter()
        res = self.model.track(frame, **self.track_kw)[0]
        dets = []
        b = res.boxes
        if b is not None and b.id is not None and len(b):
            dets = list(zip(b.id.int().tolist(), b.cls.int().tolist(), b.conf.tolist(),
                            b.xyxy.cpu().numpy()))
        ms = (time.perf_counter() - t0) * 1000
        if self.depth_model is not None and self.i % self.depth_every == 0:
            self.depth_map = self.depth_model(frame)
        self.i += 1
        return frame, t_capture, dets, self.depth_map, ms


# ------------------------------------------------------------------ setup helpers
def parse_size(s):
    w, h = s.lower().split("x")
    return int(w), int(h)


def hardware():
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            for junk in ("NVIDIA ", "GeForce ", " Laptop GPU", " GPU"):
                name = name.replace(junk, "")
            return 0, True, f"GPU {name.strip()}"
    except Exception:
        pass
    return "cpu", False, "CPU"


def fp16_args():
    """FP16 on the GPU: newer Ultralytics names it `quantize`, older releases `half`."""
    from ultralytics.cfg import DEFAULT_CFG_DICT
    return {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


# ------------------------------------------------------------------ TensorRT
def tensorrt_available():
    try:
        import importlib
        importlib.import_module("tensorrt")
        return True
    except Exception:
        return False


def engine_shape(fw, fh, imgsz, stride=32):
    """Input (h, w) of a TensorRT engine for this camera: the long side is imgsz and the short side
    is rounded up to the stride - the same letterbox PyTorch uses, so nothing is lost."""
    if fw >= fh:
        return int(math.ceil(imgsz * fh / fw / stride) * stride), imgsz
    return imgsz, int(math.ceil(imgsz * fw / fh / stride) * stride)


def engine_path(weights, shape):
    return HERE / f"{Path(weights).stem}_{shape[0]}x{shape[1]}.engine"


def file_sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def engine_is_stale(eng, weights):
    """True if the engine was built from different weights with the same file name (for example
    the best.pt of an older training run). Engines from before this check have no record: trusted."""
    rec = eng.with_name(eng.name + ".json")
    if not rec.exists() or not Path(weights).exists():
        return False
    try:
        return json.loads(rec.read_text(encoding="utf-8")).get("sha1") != file_sha1(weights)
    except (ValueError, OSError):
        return True


def build_engine(weights, shape, path):
    """One-time TensorRT FP16 build for this GPU (several minutes). It keeps the same detection head
    as the PyTorch model (one-to-many + NMS: on COCO it scored higher than YOLO26's NMS-free head),
    so detections match PyTorch to within 0.01 confidence."""
    from ultralytics import YOLO
    print(f"[HUD] building a TensorRT engine for this GPU at {shape[1]}x{shape[0]} "
          f"(one time, about 10 minutes)...")
    out = Path(YOLO(weights).export(format="engine", imgsz=list(shape), device=0,
                                    workspace=4, verbose=False, **fp16_args()))
    out.replace(path)
    out.with_suffix(".onnx").unlink(missing_ok=True)       # intermediate file
    path.with_name(path.name + ".json").write_text(json.dumps(   # which weights this engine was built from
        {"weights": str(Path(weights).resolve()), "sha1": file_sha1(weights)}), encoding="utf-8")
    print(f"[HUD] engine saved: {path.name}")


def make_dpi_aware():
    """Without this Windows display scaling blurs the window: the HUD must map 1:1 to pixels."""
    if os.name != "nt":
        return
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def screen_size():
    """Native pixel size of the main screen (needs DPI awareness on Windows), or None."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        u = ctypes.windll.user32
        w, h = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
        return (w, h) if w > 0 and h > 0 else None
    except Exception:
        return None


def set_fullscreen(on, disp_w, disp_h):
    cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                          cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)
    if not on:
        cv2.resizeWindow(WINDOW, int(disp_w * 0.75), int(disp_h * 0.75))


class Display:
    """
    Owns the HUD window on its own thread. Putting a Full-HD frame on screen costs 10-15 ms;
    here it overlaps with drawing the next frame instead of adding to it. Always shows the
    newest frame. Keys come back through key(); every window call stays on this one thread.
    """

    def __init__(self, disp_w, disp_h, fullscreen):
        self.size, self.fullscreen = (disp_w, disp_h), fullscreen
        self.frames, self.keys = queue.Queue(maxsize=1), queue.Queue()
        self.toggle = threading.Event()
        self.closed = threading.Event()
        self.stop = threading.Event()
        ready = threading.Event()
        self.thread = threading.Thread(target=self._run, args=(ready,), daemon=True)
        self.thread.start()
        ready.wait(5.0)

    def _run(self, ready):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        set_fullscreen(self.fullscreen, *self.size)
        ready.set()
        shown = False
        while not self.stop.is_set():
            try:
                img = self.frames.get(timeout=0.01)
            except queue.Empty:
                img = None
            if self.toggle.is_set():
                self.toggle.clear()
                self.fullscreen = not self.fullscreen
                set_fullscreen(self.fullscreen, *self.size)
            if img is not None:
                cv2.imshow(WINDOW, img)
                shown = True
            k = cv2.waitKey(1) & 0xFF
            if k != 255:
                self.keys.put(k)
            if shown and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                self.closed.set()                       # the window was closed with the mouse
                break
        cv2.destroyAllWindows()

    def show(self, img):
        try:
            self.frames.get_nowait()                    # drop a frame not yet on screen
        except queue.Empty:
            pass
        try:
            self.frames.put_nowait(img)
        except queue.Full:
            pass

    def key(self):
        if self.closed.is_set():
            return 27
        try:
            return self.keys.get_nowait()
        except queue.Empty:
            return -1

    def toggle_fullscreen(self):
        self.toggle.set()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2.0)


def wait_for_phone(source, loader, display, disp_w, disp_h):
    """Pairing screen until the phone streams and the model is loaded. Returns the first frame."""
    screen = PairingScreen(disp_w, disp_h, source.url)
    announced = False
    while True:
        if loader.done() and loader.exception() is not None:
            raise loader.exception()
        phone_ok, ai_ok = source.connected(), loader.done()
        if phone_ok and not announced:
            print("[HUD] phone connected")
            announced = True
        if phone_ok and ai_ok:
            ok, f = source.read(0.5)
            if ok:
                return f
        display.show(screen.frame(phone_ok, ai_ok, time.time()))
        time.sleep(0.06)
        key = display.key()
        if key in (ord("q"), 27):
            return None
        if key == ord("f"):
            display.toggle_fullscreen()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Helmet-style HUD on a live camera.")
    ap.add_argument("--source", default="0",
                    help="webcam index, 'phone' (phone camera via its browser), video file, image or URL")
    ap.add_argument("--model", default="auto",
                    help="YOLO weights; 'auto' = yolo26l on a GPU, yolo26s on CPU")
    ap.add_argument("--engine", choices=("auto", "build", "off"), default="auto",
                    help="TensorRT on an NVIDIA GPU (~3x faster AI): auto = use a built engine if there "
                         "is one, build = build it once (about 10 min) and use it, off = PyTorch")
    ap.add_argument("--imgsz", type=int, default=0,
                    help="inference size; 0 = auto (960 on GPU, 640 on CPU)")
    ap.add_argument("--conf", type=float, default=0.45,
                    help="average confidence a track needs before it is shown")
    ap.add_argument("--display", default="auto",
                    help="HUD render resolution, e.g. 1920x1080; 'auto' = native screen resolution")
    ap.add_argument("--camera-res", default="1920x1080",
                    help="requested camera resolution (the camera's best match is used)")
    ap.add_argument("--hfov", type=float, default=70.0,
                    help="camera horizontal field of view in degrees (for ranging)")
    ap.add_argument("--focal", type=float, default=0.0,
                    help="calibrated focal length in pixels (overrides --hfov)")
    ap.add_argument("--proximity", type=float, default=1.0,
                    help="proximity warning distance in metres")
    ap.add_argument("--depth", action="store_true", help="use Depth Anything metric depth")
    ap.add_argument("--depth-every", type=int, default=3)
    ap.add_argument("--windowed", action="store_true", help="start in a window, not fullscreen")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--save", default="", help="record the HUD to this video file")
    ap.add_argument("--duration", type=float, default=0.0,
                    help="stop automatically after this many seconds (0 = run until Q)")
    ap.add_argument("--list-cameras", action="store_true", help="list camera indexes and exit")
    ap.add_argument("--phone-res", default="1280x720",
                    help="frame size the phone sends (the AI works at 960 px, so 1280x720 is plenty)")
    ap.add_argument("--phone-mbps", type=float, default=5.0,
                    help="phone camera video bitrate in Mbit/s (H.264)")
    ap.add_argument("--phone-port", type=int, default=8443)
    ap.add_argument("--phone-view-width", type=int, default=0,
                    help="width of the HUD video sent to the phone in HUD view (0 = full resolution)")
    ap.add_argument("--collect", nargs="?", const=str(HERE / "data" / "collect"), default="",
                    help="save raw frames the AI finds hard, with its labels, for training "
                         "(default folder data/collect). C or the phone's MARK button saves a frame you choose")
    ap.add_argument("--collect-gap", type=float, default=1.0,
                    help="at least this many seconds between automatically saved frames")
    ap.add_argument("--collect-max", type=int, default=3000, help="stop collecting after this many frames")
    args = ap.parse_args()

    if args.list_cameras:
        list_cameras()
        return

    from ultralytics import YOLO

    # Ultralytics switches OpenCV to a single thread on import (a training-time safeguard).
    # The Full-HD compositing needs a few cores: ~2x frame rate.
    cv2.setNumThreads(8)

    device, gpu, device_label = hardware()
    weights = args.model if args.model != "auto" else ("yolo26l.pt" if gpu else "yolo26s.pt")
    imgsz = args.imgsz or (960 if gpu else 640)
    make_dpi_aware()
    if args.display == "auto":
        disp_w, disp_h = screen_size() or (1920, 1080)
    else:
        disp_w, disp_h = parse_size(args.display)

    # ---- source
    phone = args.source.lower() == "phone"           # phone camera through its own browser
    stream = "://" in args.source                       # phone IP-camera app or other network camera
    live = args.source.isdigit() or stream or phone
    fullscreen = not args.windowed
    if phone:
        from phonecam import PhoneCamera
        pw, ph = parse_size(args.phone_res)
        source = PhoneCamera(pw, ph, port=args.phone_port, view_width=args.phone_view_width,
                             mbps=args.phone_mbps)
        print(f"[HUD] phone camera: on the phone open  {source.url}")
        print("      (or scan the QR code in the HUD window; phone and laptop on the same Wi-Fi)")
        fw, fh = pw, ph
        src_fps = 30.0
    else:
        if live:
            if stream:
                source = LiveCamera(open_stream(args.source))   # newest frame always: lag never builds up
            else:
                cw, ch = parse_size(args.camera_res)
                source = LiveCamera(open_camera(int(args.source), cw, ch))
            src_fps = 30.0
        else:
            source = FileSource(args.source)
            src_fps = source.fps() or 30.0
        ok, frame = source.read()
        if not ok:
            raise SystemExit("Could not read a frame from the source")
        if live and is_blank(frame):
            t_end = time.time() + 2.0                   # give the camera a moment to start
            while time.time() < t_end and is_blank(frame):
                ok, nxt = source.read()
                if not ok:
                    break
                frame = nxt
            if is_blank(frame):
                print(f"[HUD] WARNING: source {args.source} is sending black frames.")
                print(NO_PICTURE_HELP)
        fh, fw = frame.shape[:2]
    focal = args.focal or focal_from_hfov(fw, args.hfov)

    # ---- TensorRT: the same model compiled for this GPU, ~3x faster than PyTorch
    shape = engine_shape(fw, fh, imgsz)
    eng = engine_path(weights, shape)
    use_engine = False
    if gpu and args.engine != "off" and weights.endswith(".pt"):
        if eng.exists() and engine_is_stale(eng, weights):
            if args.engine == "build" and tensorrt_available():
                print(f"[HUD] {eng.name} was built from other weights: rebuilding it for {weights}")
                eng.unlink()
            else:
                print(f"[HUD] {eng.name} was built from other weights than {weights}: using PyTorch. "
                      f"Run with --engine build to rebuild it.")
        if eng.exists() and not engine_is_stale(eng, weights):
            use_engine = True
        elif tensorrt_available():
            if args.engine == "build":
                use_engine = True                       # built in load_models, before first use
            else:
                print("[HUD] tip: run once with  --engine build  for ~3x faster AI (TensorRT, ~10 min build)")
        elif args.engine == "build":
            print("[HUD] TensorRT is not installed (pip install tensorrt-cu13): using PyTorch")
    model_label = f"{eng.name} (TensorRT FP16 {shape[1]}x{shape[0]})" if use_engine else f"{weights} @ {imgsz}"
    print(f"[HUD] source {fw}x{fh} | display {disp_w}x{disp_h} | model {model_label} | "
          f"{device_label} | focal {focal:.0f} px")

    # ---- models
    def load_models():
        if use_engine:
            if not eng.exists():
                build_engine(weights, shape, eng)
            model = YOLO(str(eng), task="detect")
            run_kw = dict(imgsz=shape, device=device)  # precision is baked into the engine
        else:
            model = YOLO(weights)
            run_kw = dict(imgsz=imgsz, device=device, **(fp16_args() if gpu else {}))
        track_kw = dict(persist=True, conf=0.15, tracker=str(HERE / "hud_tracker.yaml"), verbose=False,
                        **run_kw)
        model.track(np.zeros((fh, fw, 3), np.uint8), **track_kw)   # warm-up (CUDA kernels, tracker)
        depth_model = MetricDepth() if args.depth else None
        return model, track_kw, depth_model

    display = None
    if phone:
        # load the AI while the pairing screen waits for the phone
        display = Display(disp_w, disp_h, fullscreen)
        loader_pool = ThreadPoolExecutor(max_workers=1)
        loader = loader_pool.submit(load_models)
        try:
            frame = wait_for_phone(source, loader, display, disp_w, disp_h)
        except BaseException:
            source.release()
            display.close()
            raise
        finally:
            loader_pool.shutdown(wait=True)
        if frame is None:
            source.release()
            display.close()
            return
        model, track_kw, depth_model = loader.result()
    else:
        model, track_kw, depth_model = load_models()
    detector = Detector(model, track_kw, depth_model, args.depth_every)

    tracks = TrackManager(model.names, focal, conf_show=args.conf)
    info = dict(model=Path(weights).stem.upper() + (" TRT" if use_engine else ""), device=device_label,
                ranging="DEPTH AI + OPTICAL" if depth_model else "OPTICAL ESTIMATE",
                collect=bool(args.collect))
    hud = HUDRenderer(disp_w, disp_h, fw, fh, info)

    if display is None:                                 # the phone path opened it for pairing
        display = Display(disp_w, disp_h, fullscreen)

    collector = None
    if args.collect:
        from collect import Collector
        collector = Collector(args.collect, model.names, model_label=model_label,
                              source_label="phone" if phone else args.source,
                              min_gap=args.collect_gap, max_frames=args.collect_max)
        print(f"[HUD] collecting training frames into {collector.session.path}  (C = mark this frame)")
        if phone:
            source.collect = 0                          # shows the MARK button on the phone

    recorder = Recorder(args.save, (disp_w, disp_h), 30.0 if live else (src_fps or 30.0),
                        realtime=live) if args.save else None
    show_depth, filter_priority = True, False
    stats = dict(fps=0.0, infer_ms=0.0)
    last = time.perf_counter()
    frame_i = 0

    # Two-stage pipeline: the worker thread runs detection on frame N while this thread
    # renders frame N-1 with its own detections (boxes stay aligned with their frame).
    pool = ThreadPoolExecutor(max_workers=1)
    t_start = time.time()
    pending = pool.submit(detector, frame, t_start)
    try:
        while True:
            ok, nxt = source.read()
            next_job = pool.submit(detector, nxt, time.time()) if ok else None

            frame, now, dets, depth_map, ms = pending.result()
            stats["infer_ms"] = ms if frame_i == 0 else 0.9 * stats["infer_ms"] + 0.1 * ms

            if args.calibrate:
                for tid, c, cf, (x1, y1, x2, y2) in dets:
                    if model.names[c] == "person" and y1 > 3 and y2 < fh - 3:
                        print(f"focal for a 1.70 m person standing at 2 m = "
                              f"{(y2 - y1) * 2.0 / REAL_SIZE_M['person'][0]:.0f} px")

            visible = tracks.update(now, dets, fw, fh, depth_map)
            if collector:
                marks = source.take_marks() if phone else 0
                saved = collector.step(frame, now, dets, tracks, manual=marks > 0)
                if marks and saved:
                    hud.toast(f"MARKED FOR TRAINING  ·  {collector.saved}")
                stats["collect"] = collector.status()
                if phone:
                    source.collect = collector.saved
            primary = tracks.primary(visible)
            alerts = alerts_for(visible, args.proximity)

            out = hud.render(frame, visible, primary, alerts, stats, now,
                             filter_priority=filter_priority,
                             depth_map=depth_map if show_depth else None,
                             recording=bool(args.save))

            t = time.perf_counter()
            dt, last = t - last, t
            if dt > 0:
                stats["fps"] = 1 / dt if frame_i < 2 else 0.9 * stats["fps"] + 0.1 / dt

            if recorder:
                recorder.write(out, now)
            if phone:
                source.hud_fps, source.det_ms = stats["fps"], stats["infer_ms"]
                if source.viewer_active():
                    source.publish_hud(out)             # HUD view on the phone screen
                link_ok = source.connected()
                stats["link"] = (f"PHONE  ·  {source.codec}  ·  {source.rx_fps:.0f} FPS" if link_ok
                                 else "PHONE  ·  NO SIGNAL", link_ok)
                if not link_ok:
                    hud.toast("PHONE LINK LOST  ·  CHECK THE PHONE", 1.0)

            display.show(out)                           # shown by the display thread
            key = display.key()
            frame_i += 1
            if next_job is None:
                break
            pending = next_job
            if args.duration and time.time() - t_start >= args.duration:
                break
            if key in (ord("q"), 27):
                break
            if key == ord("f"):
                display.toggle_fullscreen()
            elif key == ord("o"):
                filter_priority = not filter_priority
                hud.toast("PRIORITY ONLY" if filter_priority else "ALL OBJECTS")
            elif key == ord("d"):
                show_depth = not show_depth
                if depth_model is None:
                    hud.toast("DEPTH OFF  ·  RUN WITH --depth")
            elif key == ord("h"):
                hud.show_hints()
            elif key == ord("c"):
                if collector is None:
                    hud.toast("RUN WITH --collect TO MARK FRAMES")
                elif collector.step(frame, now, dets, tracks, manual=True):
                    hud.toast(f"MARKED FOR TRAINING  ·  {collector.saved}")
            elif key == ord("s"):
                name = f"hud_{time.strftime('%Y%m%d_%H%M%S')}.png"
                cv2.imwrite(name, out)
                hud.toast("SNAPSHOT SAVED")
                print(f"[HUD] saved {name}")
    finally:
        elapsed = time.time() - t_start
        if frame_i:
            print(f"[HUD] {frame_i} frames in {elapsed:.1f} s = {frame_i / elapsed:.1f} FPS average, "
                  f"detection {stats['infer_ms']:.0f} ms")
        if phone:
            print(f"[HUD] phone: {source.frames_in} camera frames received ({source.codec}), "
                  f"{source.hud_sent} HUD frames sent to the phone ({source.hud_codec})")
        pool.shutdown(wait=True, cancel_futures=True)
        source.release()
        if recorder:
            recorder.close()
            print(f"[HUD] recording saved to {args.save}")
        if collector:
            collector.close()
            if collector.saved:
                print(f"[HUD] collected {collector.saved} frames into {collector.session.path}"
                      + (f" ({collector.dropped} dropped: disk too slow)" if collector.dropped else ""))
                print("      next:  python dataset.py prelabel   then   python review.py")
        display.close()


if __name__ == "__main__":
    main()
