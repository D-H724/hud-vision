"""
Perception layer: detector setup, temporal track filtering, ranging and threat assessment.

Why this exists (accuracy):
  * A raw per-frame detector flickers: a label can change between frames, and a single
    low-confidence frame can show a phantom object.
  * Each track here must be seen in several frames at a solid average confidence before it
    is shown (confirmation). Its label is a confidence-weighted vote over its history, so one
    bad frame cannot rename it. Boxes and ranges are smoothed so the overlay sits still.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

# ------------------------------------------------------------------ categories
HUMAN, VEHICLE, ANIMAL, OBJECT = "HUMAN", "VEHICLE", "ANIMAL", "OBJECT"

VEHICLES = {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"}
ANIMALS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}


def category_of(label: str) -> str:
    if label == "person":
        return HUMAN
    if label in VEHICLES:
        return VEHICLE
    if label in ANIMALS:
        return ANIMAL
    return OBJECT


# Clear display names for COCO labels that read badly in a HUD.
DISPLAY_NAME = {
    "tv": "SCREEN", "cell phone": "PHONE", "dining table": "TABLE", "potted plant": "PLANT",
    "sports ball": "BALL", "motorcycle": "MOTORBIKE", "hair drier": "HAIR DRYER",
    "wine glass": "GLASS", "baseball glove": "GLOVE", "baseball bat": "BAT",
    "tennis racket": "RACKET", "fire hydrant": "HYDRANT", "parking meter": "PARKING METER",
    "traffic light": "TRAFFIC LIGHT", "stop sign": "STOP SIGN", "teddy bear": "TEDDY BEAR",
}


def display_name(label: str) -> str:
    return DISPLAY_NAME.get(label, label.upper())


# Typical real-world size (height, width) in metres as it appears in a bounding box.
# None = that dimension depends too much on viewing angle to be used for ranging.
REAL_SIZE_M = {
    "person": (1.70, 0.50), "bicycle": (1.05, None), "car": (1.50, None),
    "motorcycle": (1.15, None), "bus": (3.20, None), "train": (4.00, None),
    "truck": (3.20, None), "boat": (1.50, None), "traffic light": (0.90, 0.35),
    "fire hydrant": (0.75, 0.35), "stop sign": (0.75, 0.75), "parking meter": (1.40, None),
    "bench": (0.85, None), "bird": (0.20, None), "cat": (0.30, None), "dog": (0.55, None),
    "horse": (1.60, None), "sheep": (0.90, None), "cow": (1.40, None),
    "elephant": (3.00, None), "bear": (1.20, None), "zebra": (1.40, None),
    "giraffe": (5.00, None), "backpack": (0.45, 0.32), "umbrella": (0.90, None),
    "handbag": (0.30, None), "suitcase": (0.65, 0.45), "sports ball": (0.22, 0.22),
    "bottle": (0.25, 0.08), "wine glass": (0.20, 0.08), "cup": (0.10, 0.09),
    "bowl": (None, 0.16), "apple": (0.08, 0.08), "orange": (0.08, 0.08),
    "chair": (0.90, None), "couch": (0.85, None), "potted plant": (0.50, None),
    "dining table": (0.75, None), "toilet": (0.75, 0.40), "tv": (0.45, 0.75),
    "laptop": (0.24, 0.34), "mouse": (None, 0.065), "keyboard": (None, 0.44),
    "cell phone": (0.15, 0.075), "microwave": (0.30, 0.50), "oven": (0.85, 0.60),
    "toaster": (0.20, 0.28), "refrigerator": (1.75, 0.75), "book": (0.23, None),
    "clock": (0.30, 0.30), "vase": (0.30, None), "teddy bear": (0.35, None),
}

# (importance weight 0..1, range in metres at which proximity starts to matter)
CATEGORY_PROFILE = {HUMAN: (1.0, 4.0), VEHICLE: (1.0, 20.0), ANIMAL: (0.8, 5.0), OBJECT: (0.25, 3.0)}
CLASS_WEIGHT_OVERRIDE = {"bicycle": 0.8, "boat": 0.6, "airplane": 0.6, "cat": 0.5, "bird": 0.3,
                         "sheep": 0.6, "dog": 0.8, "bear": 1.0, "elephant": 1.0}

LOW, CAUTION, HIGH = "LOW", "CAUTION", "HIGH"


def threat_level(score: float) -> str:
    return LOW if score < 45 else CAUTION if score < 72 else HIGH


def iou(a, b):
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def focal_from_hfov(frame_w: int, hfov_deg: float) -> float:
    return (frame_w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


# ------------------------------------------------------------------ ranging
def optical_range(label, box, frame_w, frame_h, focal_px):
    """
    Pinhole range from the apparent size of a known object.
    Returns (metres, mode, is_upper_bound) or (None, "", False).

    A side cut off by the frame edge cannot be measured, so the other dimension is used.
    If both are cut off, the visible size is smaller than the real one: the object is
    *at most* that far away, and the value is flagged as an upper bound.
    """
    size = REAL_SIZE_M.get(label)
    if size is None:
        return None, "", False
    real_h, real_w = size
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 6:
        return None, "", False
    m = 3  # px margin for "touching the edge"
    v_ok = y1 > m and y2 < frame_h - m
    h_ok = x1 > m and x2 < frame_w - m

    d_h = focal_px * real_h / bh if real_h else None
    d_w = focal_px * real_w / bw if real_w else None

    if v_ok and h_ok and d_h and d_w:
        expected = real_h / real_w
        observed = bh / bw
        # Much squatter than expected (e.g. seated / partly hidden person): height is unreliable.
        if observed < 0.6 * expected:
            return d_w, "w", False
        return d_h, "h", False
    if v_ok and d_h:
        return d_h, "h", False
    if h_ok and d_w:
        return d_w, "w", False
    # Truncated in every usable dimension -> upper bound from the biggest visible extent.
    cands = [d for d in (d_h, d_w) if d]
    if not cands:
        return None, "", False
    return min(cands), "u", True


def box_depth(depth_map, x1, y1, x2, y2):
    """Robust depth of a box: 30th percentile of its central region (foreground-biased)."""
    w, h = x2 - x1, y2 - y1
    cx1, cy1 = int(x1 + w * 0.3), int(y1 + h * 0.25)
    cx2, cy2 = int(x2 - w * 0.3), int(y2 - h * 0.25)
    H, W = depth_map.shape[:2]
    cx1, cx2 = max(cx1, 0), min(max(cx2, cx1 + 1), W)
    cy1, cy2 = max(cy1, 0), min(max(cy2, cy1 + 1), H)
    patch = depth_map[cy1:cy2, cx1:cx2]
    if patch.size == 0:
        return None
    d = float(np.percentile(patch, 30))
    return d if d > 0.05 else None


# ------------------------------------------------------------------ tracks
@dataclass
class Track:
    tid: int
    first_seen: float
    last_seen: float
    hits: int = 0
    conf: float = 0.0                       # confidence EMA of the voted label
    votes: dict = field(default_factory=dict)       # class -> decayed sum of confidence
    class_conf: dict = field(default_factory=dict)  # class -> confidence EMA for that class
    evidence: float = 0.0                   # vote strength of the current label
    label: str = ""
    category: str = OBJECT
    box: np.ndarray | None = None           # smoothed xyxy, camera pixels
    dist: float | None = None
    dist_upper: bool = False
    dist_mode: str = ""
    hist: deque = field(default_factory=lambda: deque(maxlen=24))   # (t, raw dist)
    closing: float = 0.0                    # m/s, + = approaching (filtered, internal)
    closing_display: float = 0.0            # closing speed after the noise deadband
    score: float = 0.0
    level: str = LOW
    confirmed: bool = False
    confirmed_at: float = 0.0
    alpha: float = 0.0                      # display opacity 0..1 (fade in/out)

    @property
    def name(self):
        return display_name(self.label)

    @property
    def range_text(self):
        """'2.4 m', '12 m', '< 0.6 m' (upper bound when every side is cut off) or '—'."""
        if self.dist is None:
            return "—"
        s = f"{self.dist:.1f} m" if self.dist < 10 else f"{self.dist:.0f} m"
        return "< " + s if self.dist_upper else s

    @property
    def ttc(self):
        """Seconds until contact at the current closing speed, or None."""
        if self.dist is None or self.closing_display < 0.3:
            return None
        return self.dist / self.closing_display

    @property
    def centre(self):
        x1, y1, x2, y2 = self.box
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0


class TrackManager:
    def __init__(self, names, focal_px, conf_show=0.45, min_hits=3, coast_s=0.45,
                 vote_decay=0.85, fade_in_s=0.25):
        self.names = names
        self.focal = focal_px
        self.conf_show = conf_show
        self.min_hits = min_hits
        self.coast_s = coast_s
        self.keep_s = 2.0
        self.vote_decay = vote_decay
        self.fade_in_s = fade_in_s
        self.tracks: dict[int, Track] = {}
        self.primary_id: int | None = None
        self.primary_since = 0.0

    # -------------------------------------------------------------- per frame
    def update(self, now, detections, frame_w, frame_h, depth_map=None):
        """detections: iterable of (tid, cls, conf, (x1, y1, x2, y2)) in camera pixels."""
        seen = set()
        for tid, cls, conf, box in detections:
            tr = self.tracks.get(tid)
            if tr is None:
                tr = self.tracks[tid] = Track(tid=tid, first_seen=now, last_seen=now)
            seen.add(tid)
            self._observe(tr, now, cls, conf, np.asarray(box, dtype=np.float32),
                          frame_w, frame_h, depth_map)

        # lifecycle: fade out tracks missing this frame; keep their state a while longer so a
        # track the tracker recovers (same ID) reappears instantly instead of re-confirming.
        for tid in list(self.tracks):
            tr = self.tracks[tid]
            if tid in seen:
                if tr.confirmed:
                    tr.alpha = min(1.0, (now - tr.confirmed_at) / self.fade_in_s)
                continue
            age_lost = now - tr.last_seen
            if age_lost > self.keep_s:
                del self.tracks[tid]
            elif tr.confirmed:
                tr.alpha = max(0.0, 1.0 - age_lost / self.coast_s)

        visible = self._dedupe([t for t in self.tracks.values() if t.confirmed and t.alpha > 0.02], seen)
        for t in visible:
            t.score = self._threat(t)
            t.level = threat_level(t.score)
        self._pick_primary(now, visible)
        visible.sort(key=lambda t: (t.tid != self.primary_id, -t.score, -t.conf))
        return visible

    @staticmethod
    def _dedupe(tracks, seen):
        """
        One physical object must appear once. YOLO26 removes duplicates per class only, so the
        same region can come back as two labels (e.g. the top of a head as "person" and "cat").
        Keep the live track with the strongest evidence; hide heavy overlaps of it.
        A different-label overlap needs IoU > 0.55 (a cat held by a person has a low IoU and stays).
        """
        kept = []
        for t in sorted(tracks, key=lambda t: (t.tid in seen, t.evidence), reverse=True):
            if not any(iou(t.box, k.box) > (0.70 if t.label == k.label else 0.55) for k in kept):
                kept.append(t)
        return kept

    def _observe(self, tr, now, cls, conf, box, fw, fh, depth_map):
        if tr.confirmed and now - tr.last_seen > self.coast_s:
            tr.confirmed_at = now             # it had faded out: fade it back in
        tr.hits += 1
        tr.last_seen = now

        # confidence-weighted class vote with decay: one bad frame cannot flip the label
        for k in tr.votes:
            tr.votes[k] *= self.vote_decay
        tr.votes[cls] = tr.votes.get(cls, 0.0) + conf
        prev = tr.class_conf.get(cls)
        tr.class_conf[cls] = conf if prev is None else 0.6 * prev + 0.4 * conf
        best = max(tr.votes, key=tr.votes.get)
        if tr.label and self.names[best] != tr.label:
            # new label = new assumed real size: the range jumps, which is not motion
            tr.hist.clear()
            tr.dist, tr.closing, tr.closing_display = None, 0.0, 0.0
        tr.label = self.names[best]
        tr.category = category_of(tr.label)
        tr.evidence = tr.votes[best]
        tr.conf = tr.class_conf[best]         # confidence in *this* label, not in any label

        # adaptive box smoothing: steady when still, responsive when moving
        if tr.box is None:
            tr.box = box.copy()
        else:
            size = max(float(box[2] - box[0] + box[3] - box[1]) / 2.0, 1.0)
            move = float(np.abs(box - tr.box).max()) / size
            a = float(np.clip(0.35 + 4.0 * move, 0.35, 1.0))
            tr.box = a * box + (1 - a) * tr.box

        # confirmation with hysteresis
        if not tr.confirmed:
            if tr.hits >= self.min_hits and tr.conf >= self.conf_show:
                tr.confirmed, tr.confirmed_at = True, now
        elif tr.conf < self.conf_show * 0.6:
            tr.confirmed = False
            tr.alpha = 0.0

        self._range(tr, now, box, fw, fh, depth_map)

    def _range(self, tr, now, raw_box, fw, fh, depth_map):
        d, mode, upper = None, "", False
        if depth_map is not None:
            d = box_depth(depth_map, *raw_box.astype(int))
            mode = "depth" if d is not None else ""
        if d is None:
            d, mode, upper = optical_range(tr.label, raw_box, fw, fh, self.focal)
        if d is None:
            tr.dist, tr.dist_mode, tr.dist_upper = None, "", False
            tr.hist.clear()
            tr.closing *= 0.8
        else:
            if mode != tr.dist_mode:          # a method change is a jump, not motion
                tr.hist.clear()
                tr.dist = None
            tr.dist_mode, tr.dist_upper = mode, upper
            tr.dist = d if tr.dist is None else 0.5 * d + 0.5 * tr.dist
            tr.hist.append((now, d))
            self._closing_speed(tr, now)
        # deadband that grows with range, because optical range noise grows with distance
        band = max(0.25, 0.06 * (tr.dist or 0.0))
        tr.closing_display = tr.closing if abs(tr.closing) >= band else 0.0

    @staticmethod
    def _closing_speed(tr, now):
        pts = [(t, d) for t, d in tr.hist if now - t <= 0.8]
        if len(pts) < 5 or pts[-1][0] - pts[0][0] < 0.3 or tr.dist_upper:
            tr.closing *= 0.8
            return
        ts = np.array([p[0] for p in pts]) - pts[0][0]
        ds = np.array([p[1] for p in pts])
        raw = -float(np.polyfit(ts, ds, 1)[0])            # + = approaching
        raw = float(np.clip(raw, -10, 10))
        tr.closing = 0.35 * raw + 0.65 * tr.closing

    @staticmethod
    def _threat(t):
        weight, rng = CATEGORY_PROFILE[t.category]
        weight = CLASS_WEIGHT_OVERRIDE.get(t.label, weight)
        prox = 0.0 if t.dist is None else float(np.clip((rng - t.dist) / (rng * 0.9), 0, 1))
        close = float(np.clip(t.closing_display / (3.0 if t.category == VEHICLE else 1.5), 0, 1))
        # Motion toward the wearer dominates: something standing still nearby is CAUTION at most,
        # something closing fast is HIGH. Proximity itself is handled by the proximity alert.
        return 100.0 * weight * (0.20 + 0.35 * prox + 0.45 * close)

    def _pick_primary(self, now, visible):
        """Highest-threat human/vehicle/animal, with hysteresis so the lock does not jump."""
        cands = [t for t in visible if t.category != OBJECT and t.alpha > 0.5]
        if not cands:
            self.primary_id = None
            return
        best = max(cands, key=lambda t: (t.score, t.conf))
        cur = next((t for t in cands if t.tid == self.primary_id), None)
        if cur is None or best.score > cur.score + 8:
            if best.tid != self.primary_id:
                self.primary_id, self.primary_since = best.tid, now

    def primary(self, visible):
        return next((t for t in visible if t.tid == self.primary_id), None)


# ------------------------------------------------------------------ alerts
def alerts_for(visible, proximity_m=1.0):
    """Ordered list of (level, title, detail) for things that need the wearer's attention."""
    out = []
    for t in visible:
        if t.category == OBJECT or t.dist is None:     # alerts fire as soon as a track is confirmed
            continue
        rng = t.range_text
        ttc = t.ttc
        if t.dist < proximity_m:
            out.append((HIGH, "PROXIMITY WARNING", f"{t.name}  ·  {rng}", 0, t.dist))
        elif ttc is not None and ttc < 2.5:
            out.append((HIGH, "COLLISION RISK", f"{t.name}  ·  CONTACT IN {ttc:.1f} s", 1, ttc))
        elif ttc is not None and ttc < 6.0:
            out.append((CAUTION, "APPROACHING", f"{t.name}  ·  {rng}  ·  {t.closing_display:.1f} m/s", 2, ttc))
    out.sort(key=lambda a: (a[3], a[4]))
    return [(a[0], a[1], a[2]) for a in out]


# ------------------------------------------------------------------ optional metric depth
class MetricDepth:
    """Depth Anything V2 metric depth (metres per pixel) via Hugging Face transformers."""

    def __init__(self, model_id="depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(
            model_id, dtype=self.dtype).to(self.device).eval()

    def __call__(self, frame_bgr):
        import cv2
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.proc(images=rgb, return_tensors="pt").to(self.device)
        inputs = {k: (v.to(self.dtype) if v.is_floating_point() else v) for k, v in inputs.items()}
        with self.torch.no_grad():
            pred = self.model(**inputs).predicted_depth.float()  # (1, h, w) metres
        pred = self.torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=frame_bgr.shape[:2], mode="bilinear", align_corners=False)
        return pred.squeeze().cpu().numpy()
