"""
Training data for HUD Vision: what was collected, better pre-labels, and the train/val/test split.

    python dataset.py stats                 # what has been collected, reviewed and labelled
    python dataset.py import D:/photos      # add your own photos / videos as a new session
    python dataset.py prelabel              # re-label unreviewed frames with a stronger "teacher" AI
    python dataset.py build                 # split reviewed frames -> data/dataset/hud_data.yaml

Typical loop:  python hud.py --source phone --collect   ->  python dataset.py prelabel
               ->  python review.py  ->  python dataset.py build  ->  python train.py

Layout (all under data/, which git ignores):
    data/collect/classes.txt                 class names, one per line (line number = class id)
    data/collect/<session>/images/*.jpg      raw camera frames (no HUD drawn on them)
    data/collect/<session>/labels/*.txt      YOLO labels: "class cx cy w h", normalised 0..1
    data/collect/<session>/meta.jsonl        why each frame was saved, the live model's detections
    data/collect/<session>/teacher.jsonl     the teacher model's detections (dataset.py prelabel)
    data/collect/<session>/review.json       review status per image: done | skip | wip
    data/dataset/                            train.txt, val.txt, test.txt, hud_data.yaml, split.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
COLLECT = DATA / "collect"
DATASET = DATA / "dataset"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}

# review order: the frames the live model got most wrong come first
REASON_PRIORITY = {"manual": 0, "flip": 1, "conflict": 2, "overlap": 3, "rejected": 4,
                   "uncertain": 5, "import": 6, "baseline": 7}


# ------------------------------------------------------------------ small file helpers
def atomic_write(path: Path, text: str):
    """Write via a temporary file, so a crash never leaves a half-written label or status file."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def read_jsonl(path: Path):
    """Lines of a JSON-lines file; a partly written last line (crash mid-write) is skipped."""
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def imread(path):
    """cv2.imread that also works for paths with non-ASCII characters on Windows."""
    data = np.fromfile(str(path), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite_jpg(path, img, quality=95):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise OSError(f"could not encode {path}")
    Path(path).write_bytes(buf.tobytes())


# ------------------------------------------------------------------ classes
def read_classes(root: Path = COLLECT) -> list[str]:
    p = Path(root) / "classes.txt"
    if not p.exists():
        return []
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_classes(names: list[str], root: Path = COLLECT):
    Path(root).mkdir(parents=True, exist_ok=True)
    atomic_write(Path(root) / "classes.txt", "\n".join(names) + "\n")


def ensure_classes(model_names, root: Path = COLLECT) -> tuple[list[str], dict[int, int]]:
    """
    The class list shared by every session. Starts as the model's classes; a model or a reviewer
    that knows a new class appends it, so existing ids never change.
    Returns (names, {model class id -> shared class id}).
    """
    names = read_classes(root)
    model_names = dict(enumerate(model_names)) if isinstance(model_names, (list, tuple)) else dict(model_names)
    changed = not names
    id_map = {}
    for mid in sorted(model_names):
        n = model_names[mid]
        if n not in names:
            names.append(n)
            changed = True
        id_map[mid] = names.index(n)
    if changed:
        write_classes(names, root)
    return names, id_map


# ------------------------------------------------------------------ labels
def read_labels(path: Path) -> tuple[np.ndarray, list[str]]:
    """YOLO label file -> (rows (n, 5) float32: cls cx cy w h, problems). Missing file = no boxes."""
    rows, problems = [], []
    path = Path(path)
    if not path.exists():
        return np.zeros((0, 5), np.float32), problems
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            problems.append(f"line {i}: expected 5 numbers, found {len(parts)}")
            continue
        try:
            c, vals = float(parts[0]), [float(v) for v in parts[1:]]
        except ValueError:
            problems.append(f"line {i}: not a number")
            continue
        if c != int(c) or c < 0:
            problems.append(f"line {i}: bad class id {parts[0]}")
            continue
        rows.append([int(c), *vals])
    return (np.array(rows, np.float32) if rows else np.zeros((0, 5), np.float32)), problems


def write_labels(path: Path, rows):
    lines = [f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f}" for r in rows]
    atomic_write(path, "\n".join(lines) + ("\n" if lines else ""))


def xyxy_to_yolo(box, w, h):
    """Pixel box -> normalised (cx, cy, bw, bh), clipped to the image."""
    x1, y1, x2, y2 = (float(v) for v in box)
    x1, x2 = sorted((min(max(x1, 0.0), w), min(max(x2, 0.0), w)))
    y1, y2 = sorted((min(max(y1, 0.0), h), min(max(y2, 0.0), h)))
    return (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h


def yolo_to_xyxy(row, w, h):
    cx, cy, bw, bh = (float(v) for v in row[-4:])
    return np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h], np.float32)


def clean_rows(rows, nc):
    """Validate label rows for training: class in range, box inside the image (tiny overshoot is
    clipped) and not degenerate. Returns (good rows, problems)."""
    good, problems = [], []
    for r in rows:
        c, cx, cy, bw, bh = (float(v) for v in r)
        if not 0 <= c < nc:
            problems.append(f"class id {int(c)} is not in classes.txt ({nc} classes)")
            continue
        x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
        if min(x1, y1) < -0.02 or max(x2, y2) > 1.02 or bw <= 0 or bh <= 0:
            problems.append(f"box outside the image ({cx:.3f} {cy:.3f} {bw:.3f} {bh:.3f})")
            continue
        x1, y1, x2, y2 = max(x1, 0.0), max(y1, 0.0), min(x2, 1.0), min(y2, 1.0)
        if x2 - x1 < 1e-3 or y2 - y1 < 1e-3:
            problems.append("box with no size")
            continue
        good.append([int(c), (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
    return good, problems


# ------------------------------------------------------------------ boxes
def iou(a, b):
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def iou_matrix(a, b):
    """Pairwise IoU of (n, 4) and (m, 4) xyxy arrays -> (n, m)."""
    a, b = np.asarray(a, np.float32).reshape(-1, 4), np.asarray(b, np.float32).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def fuse_boxes(passes, iou_thr=0.55):
    """
    Weighted box fusion of several detection passes over the same image (test-time augmentation).
    passes: list of (n, 6) arrays [x1, y1, x2, y2, conf, cls]. Boxes of one class that overlap are
    averaged, weighted by confidence. A box found by only some passes loses confidence in
    proportion, so one-off false detections fall below the threshold.
    """
    n_pass = max(len(passes), 1)
    rows = [r for p in passes for r in np.asarray(p, np.float32).reshape(-1, 6)]
    rows.sort(key=lambda r: -r[4])
    clusters = []                                   # [fused row, members]
    for r in rows:
        best, best_iou = None, iou_thr
        for cl in clusters:
            if cl[0][5] == r[5]:
                v = iou(cl[0][:4], r[:4])
                if v > best_iou:
                    best, best_iou = cl, v
        if best is None:
            clusters.append([r.copy(), [r]])
        else:
            best[1].append(r)
            m = np.array(best[1])
            w = m[:, 4:5]
            best[0][:4] = (m[:, :4] * w).sum(0) / w.sum()
            best[0][4] = m[:, 4].mean()
    out = []
    for fused, members in clusters:
        fused = fused.copy()
        fused[4] = float(np.mean([m[4] for m in members])) * min(len(members), n_pass) / n_pass
        out.append(fused)
    return np.array(out, np.float32).reshape(-1, 6)


def dedupe_cross_class(rows, thr=0.7):
    """One physical object = one box: drop a weaker box that heavily overlaps a stronger box of
    another class (the same idea as the HUD's de-duplication)."""
    rows = sorted(rows, key=lambda r: -r[4])
    kept = []
    for r in rows:
        if not any(iou(r[:4], k[:4]) > thr for k in kept):
            kept.append(r)
    return kept


# ------------------------------------------------------------------ frame quality
def thumbnail(frame):
    """Tiny grey version used to recognise near-identical frames."""
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (32, 18),
                      interpolation=cv2.INTER_AREA).astype(np.float32)


def sharpness(frame):
    """Variance of the Laplacian at 640 px wide: low = motion blur or out of focus."""
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (640, max(1, int(h * 640 / w))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var())


def is_blank(frame):
    gray = cv2.cvtColor(cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray < 6)) > 0.93


class NoveltyFilter:
    """Remembers recently kept frames and rejects one that looks the same (same scene, no movement)."""

    def __init__(self, keep=80):
        self.thumbs = []
        self.keep = keep

    def difference(self, thumb):
        if not self.thumbs:
            return 255.0
        return float(min(np.abs(t - thumb).mean() for t in self.thumbs))

    def add(self, thumb):
        self.thumbs.append(thumb)
        if len(self.thumbs) > self.keep:
            self.thumbs.pop(0)


# ------------------------------------------------------------------ sessions
class Session:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.images_dir = self.path / "images"
        self.labels_dir = self.path / "labels"

    @property
    def name(self):
        return self.path.name

    def images(self) -> list[Path]:
        if not self.images_dir.is_dir():
            return []
        return sorted(p for p in self.images_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)

    def label_path(self, image: Path) -> Path:
        return self.labels_dir / (Path(image).stem + ".txt")

    def meta(self) -> dict:
        return {Path(m["image"]).stem: m for m in read_jsonl(self.path / "meta.jsonl") if "image" in m}

    def teacher(self) -> dict:
        return {Path(m["image"]).stem: m for m in read_jsonl(self.path / "teacher.jsonl") if "image" in m}

    def review(self) -> dict:
        p = self.path / "review.json"
        if not p.exists():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except ValueError:
            return {}

    def save_review(self, review: dict):
        atomic_write(self.path / "review.json", json.dumps(review, indent=0, sort_keys=True))


def find_sessions(root: Path = COLLECT, only=None) -> list[Session]:
    root = Path(root)
    if not root.is_dir():
        return []
    out = [Session(p) for p in sorted(root.iterdir()) if (p / "images").is_dir()]
    if only:
        want = set(only)
        out = [s for s in out if s.name in want]
    return out


def frame_time(meta: dict, image: Path) -> float:
    t = meta.get("t") if meta else None
    return float(t) if t is not None else Path(image).stat().st_mtime


def priority(meta: dict) -> int:
    reasons = [r.split(":")[0] for r in (meta or {}).get("reasons", [])]
    return min((REASON_PRIORITY.get(r, 8) for r in reasons), default=8)


# ------------------------------------------------------------------ stats
def cmd_stats(args):
    root = Path(args.root)
    sessions = find_sessions(root)
    names = read_classes(root)
    if not sessions:
        print(f"No sessions in {root}. Collect frames first:  python hud.py --source phone --collect")
        return
    tot = Counter()
    boxes = Counter()
    reasons = Counter()
    print(f"{'session':<28}{'images':>8}{'done':>7}{'skip':>7}{'to do':>7}  why frames were saved")
    for s in sessions:
        imgs, review, meta = s.images(), s.review(), s.meta()
        st = Counter(review.get(p.stem, {}).get("status", "todo") for p in imgs)
        why = Counter()
        for p in imgs:
            for r in meta.get(p.stem, {}).get("reasons", []):
                why[r.split(":")[0]] += 1
            if review.get(p.stem, {}).get("status") == "done":
                rows, _ = read_labels(s.label_path(p))
                for r in rows:
                    boxes[int(r[0])] += 1
        reasons.update(why)
        todo = len(imgs) - st["done"] - st["skip"]
        tot.update(images=len(imgs), done=st["done"], skip=st["skip"], todo=todo)
        top = ", ".join(f"{k} {v}" for k, v in why.most_common(4))
        print(f"{s.name:<28}{len(imgs):>8}{st['done']:>7}{st['skip']:>7}{todo:>7}  {top}")
    print(f"{'TOTAL':<28}{tot['images']:>8}{tot['done']:>7}{tot['skip']:>7}{tot['todo']:>7}")
    if boxes:
        print("\nLabelled boxes in reviewed images (most common first):")
        for c, n in boxes.most_common():
            name = names[c] if c < len(names) else f"#{c}"
            flag = "   <- needs more examples (aim for 100+)" if n < 30 else ""
            print(f"  {name:<20}{n:>6}{flag}")
    print()
    if tot["todo"]:
        print(f"Next: review the {tot['todo']} remaining images:  python review.py")
    if tot["done"] < 300:
        print(f"Reviewed images: {tot['done']}. Aim for 500+ (fine-tuning works from about 300).")
    elif tot["done"]:
        print("Ready to build the dataset:  python dataset.py build")


# ------------------------------------------------------------------ import
def new_session(root: Path, prefix: str) -> Session:
    base = time.strftime(f"{prefix}_%Y%m%d_%H%M%S")
    path, i = Path(root) / base, 1
    while path.exists():
        path = Path(root) / f"{base}_{i}"
        i += 1
    (path / "images").mkdir(parents=True)
    (path / "labels").mkdir()
    return Session(path)


def cmd_import(args):
    """Copy photos and sample videos into a new session (raw frames, labels come from prelabel)."""
    src = Path(args.path)
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file())
    pics = [p for p in files if p.suffix.lower() in IMAGE_EXT]
    vids = [p for p in files if p.suffix.lower() in VIDEO_EXT]
    other = [p for p in files if p.suffix.lower() in {".heic", ".heif"}]
    if not pics and not vids:
        raise SystemExit(f"No images or videos found in {src}"
                         + (" (HEIC photos: set the phone camera to 'Most compatible' / JPEG)" if other else ""))
    session = new_session(Path(args.root), "import")
    novelty = NoveltyFilter()
    meta_f = (session.path / "meta.jsonl").open("a", encoding="utf-8")
    n = 0

    def keep(img, t, origin):
        nonlocal n
        if img is None or is_blank(img):
            return
        h, w = img.shape[:2]
        if max(h, w) > args.max_side:                  # the AI trains at 960 px: no need for 4K
            s = args.max_side / max(h, w)
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        th = thumbnail(img)
        if novelty.difference(th) < 3.0:
            return
        novelty.add(th)
        n += 1
        name = f"{n:06d}.jpg"
        imwrite_jpg(session.images_dir / name, img)
        meta_f.write(json.dumps({"image": name, "t": t, "reasons": ["import"], "origin": origin,
                                 "w": img.shape[1], "h": img.shape[0]}) + "\n")

    for p in pics:
        keep(imread(p), p.stat().st_mtime, p.name)
    for p in vids:
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps * args.every)))
        i, t0 = 0, p.stat().st_mtime
        sharp_hist = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            if i % step == 0:
                s = sharpness(f)
                sharp_hist.append(s)
                med = float(np.median(sharp_hist[-50:]))
                if len(sharp_hist) < 5 or s >= 0.4 * med:  # skip motion-blurred frames
                    keep(f, t0 + i / fps, f"{p.name}@{i / fps:.1f}s")
            i += 1
        cap.release()
    meta_f.close()
    print(f"Imported {n} images into {session.path}")
    if other:
        print(f"Skipped {len(other)} HEIC photos (convert them to JPEG first).")
    print("Next: python dataset.py prelabel   (pre-labels them), then  python review.py")


# ------------------------------------------------------------------ prelabel (teacher)
def fp16_kw(gpu):
    """FP16 inference on the GPU: newer Ultralytics calls it `quantize=16`, older ones `half`."""
    if not gpu:
        return {}
    from ultralytics.cfg import DEFAULT_CFG_DICT
    return {"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True}


def teacher_sizes(img, cap):
    """Inference sizes for the teacher: the image's own resolution and 1.25x of it (never above
    1.25x the cap). Measured on COCO photos against their official labels: this left 8% fewer boxes
    to fix than the live HUD model, while running the teacher at 2x the image size made it worse
    than the live model (upscaling invents detail the model was not trained on)."""
    native = max(img.shape[:2])
    s0 = min(native, cap)
    return sorted({int(math.ceil(s0 / 32) * 32), int(math.ceil(s0 * 1.25 / 32) * 32)})


def teacher_passes(model, img, cap, device, fp16):
    """Detections from four views of the image: two scales, each also mirrored."""
    h, w = img.shape[:2]
    passes = []
    for size in teacher_sizes(img, cap):
        for flip in (False, True):
            src = np.ascontiguousarray(img[:, ::-1]) if flip else img
            r = model.predict(src, imgsz=size, conf=0.10, iou=0.6, max_det=300, device=device,
                              verbose=False, **fp16)[0]
            b = r.boxes
            if b is None or not len(b):
                passes.append(np.zeros((0, 6), np.float32))
                continue
            xyxy = b.xyxy.cpu().numpy()
            if flip:
                xyxy = np.stack([w - xyxy[:, 2], xyxy[:, 1], w - xyxy[:, 0], xyxy[:, 3]], 1)
            passes.append(np.concatenate([xyxy, b.conf.cpu().numpy()[:, None],
                                          b.cls.cpu().numpy()[:, None]], 1).astype(np.float32))
    return passes


def cmd_prelabel(args):
    """Re-label frames nobody has reviewed yet with a bigger model at a higher resolution plus
    test-time augmentation. Better starting labels = less fixing in review.py."""
    root = Path(args.root)
    sessions = find_sessions(root, args.sessions)
    todo = []
    for s in sessions:
        review, done = s.review(), s.teacher()
        for p in s.images():
            if p.stem in review:                       # touched in review.py: never overwrite
                continue
            if p.stem in done and not args.redo:
                continue
            todo.append((s, p))
    if not todo:
        print("Nothing to pre-label (every frame is reviewed or already pre-labelled; --redo to repeat).")
        return
    import torch
    from ultralytics import YOLO
    gpu = torch.cuda.is_available()
    device, fp16 = (0, fp16_kw(True)) if gpu else ("cpu", {})
    print(f"[prelabel] teacher {args.model} at each image's resolution (max {args.imgsz} px) + 1.25x, mirrored, fused "
          f"on {'GPU' if gpu else 'CPU (slow)'}: {len(todo)} images")
    model = YOLO(args.model)
    names, id_map = ensure_classes(model.names, root)
    tag = f"{Path(args.model).stem}@native+1.25x+flip"
    files = {}
    t0, last = time.time(), 0.0
    try:
        for i, (s, p) in enumerate(todo, 1):
            img = imread(p)
            if img is None:
                continue
            h, w = img.shape[:2]
            fused = fuse_boxes(teacher_passes(model, img, args.imgsz, device, fp16))
            fused = [r for r in fused if r[4] >= args.conf]
            fused = dedupe_cross_class(fused, 0.7)
            rows, dets = [], []
            for x1, y1, x2, y2, cf, c in fused:
                cx, cy, bw, bh = xyxy_to_yolo((x1, y1, x2, y2), w, h)
                if bw * w < 4 or bh * h < 4:
                    continue
                cid = id_map[int(c)]
                rows.append([cid, cx, cy, bw, bh])
                dets.append([cid, round(float(cf), 3), round(cx, 5), round(cy, 5), round(bw, 5), round(bh, 5)])
            s.labels_dir.mkdir(exist_ok=True)
            write_labels(s.label_path(p), rows)
            f = files.get(s.name)
            if f is None:
                f = files[s.name] = (s.path / "teacher.jsonl").open("a", encoding="utf-8")
            f.write(json.dumps({"image": p.name, "model": tag, "dets": dets}) + "\n")
            f.flush()
            if time.time() - last > 2 or i == len(todo):
                last = time.time()
                rate = i / max(last - t0, 1e-6)
                print(f"\r[prelabel] {i}/{len(todo)}  {rate:.1f} img/s  "
                      f"ETA {(len(todo) - i) / max(rate, 1e-6):.0f} s   ", end="", flush=True)
    finally:
        for f in files.values():
            f.close()
    print("\n[prelabel] done. Next: python review.py   (fix the mistakes, press Space to accept)")


# ------------------------------------------------------------------ build
def group_frames(items, gap_s=20.0, max_len_s=45.0):
    """
    Split frames into short scenes. Frames a second apart show nearly the same thing; if one went to
    training and its neighbour to the test set, the test would just measure memory. So whole scenes
    go to one split. items: list of (key, time) -> list of lists of keys.
    """
    groups, cur, start, prev = [], [], None, None
    for key, t in sorted(items, key=lambda x: x[1]):
        if cur and (t - prev > gap_s or t - start > max_len_s):
            groups.append(cur)
            cur = []
        if not cur:
            start = t
        cur.append(key)
        prev = t
    if cur:
        groups.append(cur)
    return groups


def assign_groups(groups, fractions: dict, seed=0):
    """Greedy split of whole groups so every split gets close to its share of frames.
    fractions: {"train": .7, "val": .15, "test": .15} -> {split: [keys]}."""
    rng = random.Random(seed)
    order = list(range(len(groups)))
    rng.shuffle(order)
    total = sum(len(g) for g in groups)
    out = {k: [] for k in fractions}
    small = {k: v for k, v in fractions.items() if k != "train" and v > 0}
    for gi in order:
        g = groups[gi]
        # fill the small splits first (largest relative deficit), the rest goes to train
        need = {k: fractions[k] * total - len(out[k]) for k in small}
        k = max(need, key=lambda k: need[k] / max(fractions[k], 1e-9), default=None)
        if k is not None and need[k] > len(g) / 2:
            out[k].extend(g)
        else:
            out["train"].extend(g)
    return out


def load_replay(path: Path, names: list[str]):
    """Image paths of an existing YOLO dataset (e.g. COCO) to mix in, so the model keeps what it
    already knows. path: a folder with images/ + labels/, or a dataset .yaml."""
    path = Path(path)
    if path.suffix.lower() in {".yaml", ".yml"}:
        import yaml
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        base = Path(cfg.get("path") or path.parent)
        if not base.is_absolute():
            base = path.parent / base
        rnames = cfg.get("names")
        rnames = [rnames[k] for k in sorted(rnames)] if isinstance(rnames, dict) else list(rnames or [])
        if rnames and rnames != names[:len(rnames)]:
            raise SystemExit(f"--replay {path}: its classes do not match data/collect/classes.txt "
                             f"in the same order, so its labels would mean the wrong things.")
        tr = cfg.get("train")
        path = base / (tr[0] if isinstance(tr, list) else tr)
    if path.is_file():
        imgs = [Path(ln.strip()) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        imgs = sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_EXT and "images" in p.parts)
    out = []
    for p in imgs:
        parts = list(p.parts)
        if "images" not in parts:
            continue
        i = len(parts) - 1 - parts[::-1].index("images")
        lab = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
        if lab.exists():
            out.append(p)
    if not out:
        raise SystemExit(f"--replay {path}: no images with labels found (expected images/ and labels/ folders)")
    return out


def cmd_build(args):
    root, out_dir = Path(args.root), Path(args.out)
    names = read_classes(root)
    if not names:
        raise SystemExit(f"No {root / 'classes.txt'}: collect or import frames first.")
    sessions = find_sessions(root, args.sessions)
    test_sessions = set(args.test_sessions or [])
    unknown = test_sessions - {s.name for s in sessions}
    if unknown:
        raise SystemExit(f"--test-sessions: no such session(s): {', '.join(sorted(unknown))}")

    items, problems, skipped, unreviewed = {}, [], 0, 0
    for s in sessions:
        review, meta = s.review(), s.meta()
        for p in s.images():
            st = review.get(p.stem, {}).get("status")
            if st == "skip":
                skipped += 1
                continue
            if st != "done" and not args.include_unreviewed:
                unreviewed += 1
                continue
            lab = s.label_path(p)
            rows, bad = read_labels(lab)
            good, bad2 = clean_rows(rows, len(names))
            for b in bad + bad2:
                problems.append(f"{s.name}/{lab.name}: {b}")
            if len(good) != len(rows):
                write_labels(lab, good)                 # training must see exactly what is valid
            items[str(p)] = dict(session=s.name, t=frame_time(meta.get(p.stem), p), rows=good)
    if not items:
        raise SystemExit("No reviewed images yet. Review them first:  python review.py"
                         + (f"   ({unreviewed} waiting)" if unreviewed else ""))

    fr = {"train": 1 - args.val - (0 if test_sessions else args.test), "val": args.val,
          "test": 0 if test_sessions else args.test}
    pool = defaultdict(list)
    for k, it in items.items():
        pool[it["session"]].append((k, it["t"]))
    split = {"train": [], "val": [], "test": []}
    groups = []
    for sname, lst in pool.items():
        if sname in test_sessions:
            split["test"].extend(k for k, _ in lst)
        else:
            groups.extend(group_frames(lst, args.scene_gap, args.scene_len))
    if len(groups) < 4 and len(items) >= 10:
        print("[build] WARNING: very few separate scenes; the split falls back to single frames, so "
              "validation scores will look better than reality. Collect in more places / at more times.")
        groups = [[k] for g in groups for k in g]
    for k, v in assign_groups(groups, fr, args.seed).items():
        split[k].extend(v)
    if not split["val"] and split["train"]:
        split["val"].append(split["train"].pop())

    replay = []
    if args.replay:
        pool_r = load_replay(Path(args.replay), names)
        n = min(len(pool_r), max(1, int(round(args.replay_frac * len(split["train"])))))
        replay = random.Random(args.seed).sample(pool_r, n)

    out_dir.mkdir(parents=True, exist_ok=True)
    for k in ("train", "val", "test"):
        lst = sorted(split[k]) + ([str(p) for p in replay] if k == "train" else [])
        atomic_write(out_dir / f"{k}.txt", "\n".join(Path(x).as_posix() for x in lst) + ("\n" if lst else ""))
    yaml_lines = [f"# HUD Vision dataset, built by dataset.py on {time.strftime('%Y-%m-%d %H:%M')}",
                  f"path: {out_dir.resolve().as_posix()}", "train: train.txt", "val: val.txt"]
    if split["test"]:
        yaml_lines.append("test: test.txt")
    yaml_lines.append("names:")
    yaml_lines += [f"  {i}: {json.dumps(n)}" for i, n in enumerate(names)]
    atomic_write(out_dir / "hud_data.yaml", "\n".join(yaml_lines) + "\n")

    counts = {k: Counter() for k in split}
    for k, lst in split.items():
        for key in lst:
            for r in items[key]["rows"]:
                counts[k][int(r[0])] += 1
    summary = dict(built=time.strftime("%Y-%m-%d %H:%M:%S"), names=names,
                   images={k: len(v) for k, v in split.items()}, replay=len(replay),
                   boxes={k: {names[c]: n for c, n in v.most_common()} for k, v in counts.items()},
                   test_sessions=sorted(test_sessions), problems=problems[:200])
    atomic_write(out_dir / "split.json", json.dumps(summary, indent=1))

    print(f"[build] {len(items)} reviewed images"
          + (f" ({skipped} skipped as bad)" if skipped else "")
          + (f", {unreviewed} not reviewed yet (left out)" if unreviewed else ""))
    print(f"        train {len(split['train'])}" + (f" + {len(replay)} replay" if replay else "")
          + f"   val {len(split['val'])}   test {len(split['test'])}"
          + (f"  (held-out sessions: {', '.join(sorted(test_sessions))})" if test_sessions else ""))
    print(f"\n{'class':<20}{'train':>8}{'val':>8}{'test':>8}")
    for c, n in counts["train"].most_common():
        print(f"{names[c]:<20}{n:>8}{counts['val'][c]:>8}{counts['test'][c]:>8}")
    if problems:
        print(f"\n[build] fixed or removed {len(problems)} bad label lines (see {out_dir / 'split.json'}):")
        for p in problems[:5]:
            print("   ", p)
    from_model = 80
    if len(names) > from_model:
        print(f"\n[build] NOTE: {len(names) - from_model} new class(es) beyond COCO's 80: "
              f"{', '.join(names[from_model:])}.")
        print("        The model's class layer will be retrained. Mix in COCO images (--replay) so it does not")
        print("        forget the classes your own frames rarely show.")
    if not split["test"]:
        print("\n[build] No test split: train.py will compare models on the validation split instead.")
    print(f"\n[build] wrote {out_dir / 'hud_data.yaml'}\nNext: python train.py")


# ------------------------------------------------------------------ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="HUD Vision training data tools.")
    ap.add_argument("--root", default=str(COLLECT), help="collected sessions folder (default data/collect)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("stats", help="what has been collected and reviewed")

    p = sub.add_parser("import", help="add your own photos or videos as a new session")
    p.add_argument("path", help="a folder (searched recursively), an image or a video")
    p.add_argument("--every", type=float, default=1.0, help="video: seconds between sampled frames")
    p.add_argument("--max-side", type=int, default=1920, help="downscale larger images to this long side")

    p = sub.add_parser("prelabel", help="re-label unreviewed frames with a stronger teacher model")
    p.add_argument("--model", default=str(HERE / "yolo26x.pt"),
                   help="teacher weights (default yolo26x.pt, the most accurate; downloaded on first use)")
    p.add_argument("--imgsz", type=int, default=1280,
                   help="largest teacher inference size; smaller images run at their own size")
    p.add_argument("--conf", type=float, default=0.30, help="keep fused boxes at least this confident")
    p.add_argument("--sessions", nargs="*", help="only these session folder names")
    p.add_argument("--redo", action="store_true", help="pre-label again frames the teacher already did")

    p = sub.add_parser("build", help="train/val/test split -> data/dataset/hud_data.yaml")
    p.add_argument("--out", default=str(DATASET))
    p.add_argument("--val", type=float, default=0.15, help="share of scenes for validation")
    p.add_argument("--test", type=float, default=0.15, help="share of scenes for the test set")
    p.add_argument("--test-sessions", nargs="*",
                   help="use these whole sessions as the test set (best: recorded on another day / place)")
    p.add_argument("--sessions", nargs="*", help="only these sessions")
    p.add_argument("--include-unreviewed", action="store_true",
                   help="also use frames nobody reviewed (their labels are the AI's guesses: not recommended)")
    p.add_argument("--replay", help="mix in an existing YOLO dataset (folder or .yaml), e.g. COCO")
    p.add_argument("--replay-frac", type=float, default=0.5,
                   help="replay images as a share of your own training images")
    p.add_argument("--scene-gap", type=float, default=20.0, help="seconds without frames that start a new scene")
    p.add_argument("--scene-len", type=float, default=45.0, help="longest scene in seconds")
    p.add_argument("--seed", type=int, default=0)

    args = ap.parse_args(argv)
    {"stats": cmd_stats, "import": cmd_import, "prelabel": cmd_prelabel, "build": cmd_build}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
