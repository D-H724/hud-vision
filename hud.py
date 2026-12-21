"""
HUD Vision Overlay - starter
Webcam -> YOLO26 detection + tracking -> distance -> threat score -> Iron Man-style HUD.

Run:
    python hud.py                      # webcam 0, pinhole distance
    python hud.py --depth              # add Depth Anything V2 metric depth
    python hud.py --source clip.mp4    # video file instead of webcam
    python hud.py --calibrate          # print focal length when you stand 2 m away

Keys: q quit, d toggle depth thumbnail, s save screenshot
"""
import argparse
import math
import time
from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------------------------------------------------------- config
CYAN = (255, 220, 0)      # BGR
AMBER = (0, 180, 255)
RED = (60, 60, 255)
GREEN = (120, 255, 120)
WHITE = (240, 240, 240)
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Typical real-world heights in metres, used by the pinhole distance formula.
REAL_HEIGHT_M = {
    "person": 1.70, "chair": 0.90, "car": 1.50, "truck": 3.0, "bus": 3.2,
    "bicycle": 1.05, "motorcycle": 1.10, "dog": 0.55, "cat": 0.30,
    "bottle": 0.25, "cup": 0.10, "laptop": 0.25, "tv": 0.55, "cell phone": 0.15,
    "couch": 0.85, "potted plant": 0.50, "backpack": 0.45, "book": 0.24,
}
# How much each class matters for the threat score (0..1).
CLASS_WEIGHT = {"person": 1.0, "car": 0.8, "truck": 0.8, "bus": 0.8,
                "motorcycle": 0.8, "bicycle": 0.6, "dog": 0.6, "cat": 0.4}
DEFAULT_WEIGHT = 0.3


# ---------------------------------------------------------------- distance
def pinhole_distance(label, box_h_px, focal_px):
    real = REAL_HEIGHT_M.get(label)
    if real is None or box_h_px < 4:
        return None
    return focal_px * real / box_h_px


class MetricDepth:
    """Depth Anything V2 metric depth (metres per pixel), via Hugging Face transformers."""

    def __init__(self, model_id="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()

    def __call__(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.proc(images=rgb, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            pred = self.model(**inputs).predicted_depth  # (1, h, w) in metres
        pred = self.torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=frame_bgr.shape[:2], mode="bilinear", align_corners=False)
        return pred.squeeze().cpu().numpy()


def box_depth(depth_map, x1, y1, x2, y2):
    """Median depth of the central 50% of the box (ignores background at edges)."""
    w, h = x2 - x1, y2 - y1
    cx1, cy1 = int(x1 + w * 0.25), int(y1 + h * 0.25)
    cx2, cy2 = int(x2 - w * 0.25), int(y2 - h * 0.25)
    patch = depth_map[max(cy1, 0):max(cy2, cy1 + 1), max(cx1, 0):max(cx2, cx1 + 1)]
    return float(np.median(patch)) if patch.size else None


# ---------------------------------------------------------------- tracking state
class TargetMemory:
    """Remembers distance history per track ID to estimate closing speed."""

    def __init__(self, maxlen=12):
        self.hist = defaultdict(lambda: deque(maxlen=maxlen))   # id -> (t, dist)
        self.trail = defaultdict(lambda: deque(maxlen=20))      # id -> (x, y)
        self.speed = {}                                         # id -> smoothed m/s (+ = closing)

    def update(self, tid, t, dist, centre):
        self.trail[tid].append(centre)
        if dist is None:
            return self.speed.get(tid, 0.0)
        h = self.hist[tid]
        h.append((t, dist))
        if len(h) >= 4:
            ts = np.array([p[0] for p in h])
            ds = np.array([p[1] for p in h])
            slope = np.polyfit(ts - ts[0], ds, 1)[0]            # m/s, negative = approaching
            raw = -slope
            prev = self.speed.get(tid, raw)
            self.speed[tid] = 0.3 * raw + 0.7 * prev            # EMA smoothing
        return self.speed.get(tid, 0.0)


def threat_score(label, dist, closing):
    w = CLASS_WEIGHT.get(label, DEFAULT_WEIGHT)
    prox = 0.0 if dist is None else float(np.clip((6.0 - dist) / 5.5, 0, 1))
    close = float(np.clip(closing / 1.5, 0, 1))
    return 50 * w + 30 * prox + 20 * close


def threat_colour(score):
    return GREEN if score < 35 else AMBER if score < 65 else RED


# ---------------------------------------------------------------- HUD drawing
def glow_text(img, text, org, scale=0.5, colour=CYAN, thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, colour, thick, cv2.LINE_AA)


def brackets(img, x1, y1, x2, y2, colour, length=18, thick=2):
    L = int(min(length, (x2 - x1) / 3, (y2 - y1) / 3))
    for (x, y, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        cv2.line(img, (x, y), (x + dx * L, y), colour, thick, cv2.LINE_AA)
        cv2.line(img, (x, y), (x, y + dy * L), colour, thick, cv2.LINE_AA)


def lock_reticle(img, cx, cy, r, colour, t):
    """Rotating lock-on ring around the top-priority target."""
    ang = (t * 90) % 360
    for a in range(0, 360, 90):
        cv2.ellipse(img, (cx, cy), (r, r), 0, ang + a, ang + a + 50, colour, 2, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), 3, colour, -1, cv2.LINE_AA)


def static_hud_layer(w, h):
    """Things that never change: crosshair, frame corners, compass ticks. Drawn once."""
    layer = np.zeros((h, w, 3), np.uint8)
    cx, cy = w // 2, h // 2
    cv2.circle(layer, (cx, cy), 28, CYAN, 1, cv2.LINE_AA)
    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        cv2.line(layer, (cx + dx * 34, cy + dy * 34), (cx + dx * 52, cy + dy * 52), CYAN, 1, cv2.LINE_AA)
    brackets(layer, 12, 12, w - 12, h - 12, CYAN, length=60, thick=2)
    # compass strip along the top
    for i, x in enumerate(range(w // 4, 3 * w // 4 + 1, w // 40)):
        tall = 10 if i % 5 == 0 else 5
        cv2.line(layer, (x, 30), (x, 30 + tall), CYAN, 1, cv2.LINE_AA)
    return layer


def draw_side_panel(img, ranked):
    h, w = img.shape[:2]
    x0 = w - 230
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, 60), (w - 20, 80 + 22 * max(len(ranked), 1)), (40, 20, 0), -1)
    cv2.addWeighted(overlay, 0.45, img, 0.55, 0, img)
    glow_text(img, "TARGETS", (x0 + 8, 76), 0.45, CYAN)
    for i, tg in enumerate(ranked[:6]):
        d = f"{tg['dist']:.1f}m" if tg["dist"] else "--"
        glow_text(img, f"T-{tg['id']:02d} {tg['label'][:9]:<9} {d:>6} {int(tg['score']):>3}",
                  (x0 + 8, 98 + 22 * i), 0.42, threat_colour(tg["score"]))


def draw_status(img, fps, n, depth_on):
    h, w = img.shape[:2]
    glow_text(img, time.strftime("%H:%M:%S"), (24, 34), 0.55)
    glow_text(img, f"FPS {fps:4.1f}", (24, h - 52), 0.5)
    glow_text(img, f"TRACKING {n}", (24, h - 30), 0.5)
    glow_text(img, f"RANGING {'DEPTH+OPTIC' if depth_on else 'OPTIC'}", (w - 260, h - 30), 0.5)


def proximity_alert(img, t):
    if int(t * 4) % 2 == 0:
        h, w = img.shape[:2]
        cv2.rectangle(img, (4, 4), (w - 4, h - 4), RED, 8)
        glow_text(img, "PROXIMITY WARNING", (w // 2 - 120, 70), 0.7, RED, 2)


# ---------------------------------------------------------------- main loop
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="webcam index or video/image path")
    ap.add_argument("--model", default="yolo26n.pt")
    ap.add_argument("--focal", type=float, default=950.0, help="focal length in pixels")
    ap.add_argument("--depth", action="store_true", help="use Depth Anything metric depth")
    ap.add_argument("--depth-every", type=int, default=3)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--save", default="", help="optional output video path")
    args = ap.parse_args()

    model = YOLO(args.model)
    depth_model = MetricDepth() if args.depth else None
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source {args.source}")

    memory = TargetMemory()
    depth_map, frame_i, static, writer = None, 0, None, None
    show_depth = True
    fps, last = 0.0, time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        now = time.time()
        if static is None:
            static = static_hud_layer(w, h)

        # 1. detect + track
        res = model.track(frame, persist=True, imgsz=args.imgsz, verbose=False)[0]
        # 2. depth (every N frames)
        if depth_model and frame_i % args.depth_every == 0:
            depth_map = depth_model(frame)

        hud = frame.copy()
        # dim the scene slightly so the HUD pops
        hud = cv2.addWeighted(hud, 0.85, np.zeros_like(hud), 0.15, 0)

        targets = []
        if res.boxes is not None and len(res.boxes):
            ids = res.boxes.id.int().tolist() if res.boxes.id is not None else [-1] * len(res.boxes)
            for box, cls, conf, tid in zip(res.boxes.xyxy.int().tolist(), res.boxes.cls.int().tolist(),
                                           res.boxes.conf.tolist(), ids):
                x1, y1, x2, y2 = box
                label = model.names[cls]
                dist = box_depth(depth_map, x1, y1, x2, y2) if depth_map is not None else None
                if dist is None:
                    dist = pinhole_distance(label, y2 - y1, args.focal)
                if args.calibrate and label == "person":
                    print(f"focal for 2 m = {(y2 - y1) * 2.0 / REAL_HEIGHT_M['person']:.0f} px")
                closing = memory.update(tid, now, dist, ((x1 + x2) // 2, (y1 + y2) // 2))
                targets.append(dict(id=max(tid, 0), label=label, conf=conf, box=box,
                                    dist=dist, closing=closing,
                                    score=threat_score(label, dist, closing)))

        ranked = sorted(targets, key=lambda t: t["score"], reverse=True)
        for tg in ranked:
            x1, y1, x2, y2 = tg["box"]
            col = threat_colour(tg["score"])
            brackets(hud, x1, y1, x2, y2, col)
            trail = list(memory.trail[tg["id"]])
            for a, b in zip(trail, trail[1:]):
                cv2.line(hud, a, b, col, 1, cv2.LINE_AA)
            glow_text(hud, f"T-{tg['id']:02d} {tg['label'].upper()} {tg['conf']:.0%}", (x1, max(y1 - 8, 50)), 0.5, col)
            info = f"{tg['dist']:.1f} m" if tg["dist"] else "range --"
            if tg["closing"] > 0.15:
                info += f"  closing {tg['closing']:.1f} m/s"
            glow_text(hud, info, (x1, min(y2 + 18, h - 80)), 0.45, col)

        if ranked:
            top = ranked[0]
            x1, y1, x2, y2 = top["box"]
            r = int(max(x2 - x1, y2 - y1) * 0.6)
            lock_reticle(hud, (x1 + x2) // 2, (y1 + y2) // 2, r, threat_colour(top["score"]), now)
            if top["dist"] is not None and top["dist"] < 1.0:
                proximity_alert(hud, now)

        hud = cv2.add(hud, static)
        draw_side_panel(hud, ranked)
        dt = now - last
        last = now
        fps = 0.9 * fps + 0.1 * (1 / dt if dt > 0 else 0)
        draw_status(hud, fps, len(targets), depth_map is not None)

        if show_depth and depth_map is not None:
            vis = cv2.applyColorMap(
                cv2.convertScaleAbs(np.clip(depth_map, 0, 8), alpha=255 / 8), cv2.COLORMAP_OCEAN)
            th = cv2.resize(vis, (w // 5, h // 5))
            hud[h - th.shape[0] - 70:h - 70, 20:20 + th.shape[1]] = th

        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
            writer.write(hud)

        cv2.imshow("HUD", hud)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("d"):
            show_depth = not show_depth
        if key == ord("s"):
            cv2.imwrite(f"hud_{int(now)}.png", hud)
        frame_i += 1

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
