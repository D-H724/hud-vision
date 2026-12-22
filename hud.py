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

Keys: Q/Esc quit, F fullscreen, O filter (all / priority only), S snapshot,
      D depth view, H show key help
"""
import argparse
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

    def read(self):
        if self.image is not None:
            time.sleep(1 / 30)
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
  This camera opens but sends only black frames. For a phone webcam (DroidCam) that means
  the PC client is not connected to the phone:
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


def wait_for_phone(source, loader, disp_w, disp_h, fullscreen):
    """Pairing screen until the phone streams and the model is loaded. Returns (frame, fullscreen)."""
    screen = PairingScreen(disp_w, disp_h, source.url)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    set_fullscreen(fullscreen, disp_w, disp_h)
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
                return f, fullscreen
        cv2.imshow(WINDOW, screen.frame(phone_ok, ai_ok, time.time()))
        key = cv2.waitKey(60) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            return None, fullscreen
        if key == ord("f"):
            fullscreen = not fullscreen
            set_fullscreen(fullscreen, disp_w, disp_h)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Helmet-style HUD on a live camera.")
    ap.add_argument("--source", default="0",
                    help="webcam index, 'phone' (phone camera via its browser), video file, image or URL")
    ap.add_argument("--model", default="auto",
                    help="YOLO weights; 'auto' = yolo26l on a GPU, yolo26s on CPU")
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
                    help="frame size the phone sends (1280x720 is smooth; 1920x1080 needs strong Wi-Fi)")
    ap.add_argument("--phone-port", type=int, default=8443)
    ap.add_argument("--phone-view-width", type=int, default=1280,
                    help="width of the HUD picture sent back to the phone in HUD view")
    args = ap.parse_args()

    if args.list_cameras:
        list_cameras()
        return

    from ultralytics import YOLO

    # Ultralytics switches OpenCV to a single thread on import (a training-time safeguard).
    # The Full-HD compositing needs a few cores: ~2x frame rate.
    cv2.setNumThreads(4)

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
        source = PhoneCamera(pw, ph, port=args.phone_port, view_width=args.phone_view_width)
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
    print(f"[HUD] source {fw}x{fh} | display {disp_w}x{disp_h} | model {weights} @ {imgsz} | "
          f"{device_label} | focal {focal:.0f} px")

    # ---- models
    def load_models():
        model = YOLO(weights)
        from ultralytics.cfg import DEFAULT_CFG_DICT
        # FP16 on the GPU: newer Ultralytics names it `quantize`, older releases `half`
        precision = ({"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}) if gpu else {}
        track_kw = dict(persist=True, imgsz=imgsz, conf=0.15, device=device, **precision,
                        tracker=str(HERE / "hud_tracker.yaml"), verbose=False)
        model.track(np.zeros((fh, fw, 3), np.uint8), **track_kw)   # warm-up (CUDA kernels, tracker)
        depth_model = MetricDepth() if args.depth else None
        return model, track_kw, depth_model

    if phone:
        # load the AI while the pairing screen waits for the phone
        loader_pool = ThreadPoolExecutor(max_workers=1)
        loader = loader_pool.submit(load_models)
        try:
            frame, fullscreen = wait_for_phone(source, loader, disp_w, disp_h, fullscreen)
        except BaseException:
            source.release()
            raise
        finally:
            loader_pool.shutdown(wait=True)
        if frame is None:
            source.release()
            cv2.destroyAllWindows()
            return
        model, track_kw, depth_model = loader.result()
    else:
        model, track_kw, depth_model = load_models()
    detector = Detector(model, track_kw, depth_model, args.depth_every)

    tracks = TrackManager(model.names, focal, conf_show=args.conf)
    info = dict(model=Path(weights).stem.upper(), device=device_label,
                ranging="DEPTH AI + OPTICAL" if depth_model else "OPTICAL ESTIMATE")
    hud = HUDRenderer(disp_w, disp_h, fw, fh, info)

    if not phone:                                       # the phone path opened it for pairing
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        set_fullscreen(fullscreen, disp_w, disp_h)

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
                source.hud_fps = stats["fps"]
                if source.viewer_active():
                    source.publish_hud(out)             # HUD view on the phone screen
                if not source.connected():
                    hud.toast("PHONE LINK LOST  ·  CHECK THE PHONE", 1.0)

            cv2.imshow(WINDOW, out)
            key = cv2.waitKey(1) & 0xFF
            frame_i += 1
            if next_job is None:
                break
            pending = next_job
            if args.duration and time.time() - t_start >= args.duration:
                break
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("f"):
                fullscreen = not fullscreen
                set_fullscreen(fullscreen, disp_w, disp_h)
            elif key == ord("o"):
                filter_priority = not filter_priority
                hud.toast("PRIORITY ONLY" if filter_priority else "ALL OBJECTS")
            elif key == ord("d"):
                show_depth = not show_depth
                if depth_model is None:
                    hud.toast("DEPTH OFF  ·  RUN WITH --depth")
            elif key == ord("h"):
                hud.show_hints()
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
            print(f"[HUD] phone: {source.frames_in} camera frames received, "
                  f"{source.hud_sent} HUD frames sent to the phone")
        pool.shutdown(wait=True, cancel_futures=True)
        source.release()
        if recorder:
            recorder.close()
            print(f"[HUD] recording saved to {args.save}")
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
