"""
Compare detection models on your own held-out frames: which one makes fewer mistakes in the HUD?

    python evaluate.py                                      # yolo26l.pt vs the newest model in models/
    python evaluate.py --models yolo26l.pt models/hud-20261224-0130.pt
    python evaluate.py --split val                          # if the dataset has no test split

Reports, for each model:
  * mAP50-95 / mAP50 - the standard accuracy scores (COCO method), over the classes in the test set.
    One label per box, as the HUD shows it. (Ultralytics' own `val` lets one box count under several
    labels, which scores about 0.005-0.02 higher; the ranking of models is the same.)
  * what the HUD wearer would see at the HUD's confidence threshold: correct objects, WRONG LABELS
    (right place, wrong name), FALSE ALARMS (nothing there) and MISSED objects
  * the most common wrong labels ("chair seen as couch") and the best --conf for that model
  * a 95% confidence interval for the mAP difference (bootstrap over test images): with a small
    test set, a small difference can be luck. The verdict only says "switch" when it is not.
The first model is the reference that the others are compared with.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from dataset import DATASET, IMAGE_EXT, fp16_kw, iou_matrix, read_labels, yolo_to_xyxy

HERE = Path(__file__).resolve().parent
IOUV = np.linspace(0.5, 0.95, 10)
R101 = np.linspace(0, 1, 101)
HUD_CONF = 0.45                 # hud.py --conf default
THRESHOLDS = np.round(np.arange(0.25, 0.81, 0.05), 2)   # the range the HUD's track confirmation is tuned for


# ------------------------------------------------------------------ dataset
def load_split(yaml_path: Path, split: str):
    import yaml
    cfg = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    names = cfg["names"]
    names = [names[k] for k in sorted(names)] if isinstance(names, dict) else list(names)
    spec = cfg.get(split)
    if not spec:
        return names, []
    base = Path(cfg.get("path") or Path(yaml_path).parent)
    if not base.is_absolute():
        base = Path(yaml_path).parent / base
    images = []
    for s in (spec if isinstance(spec, list) else [spec]):
        p = Path(s) if Path(s).is_absolute() else base / s
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                ln = ln.strip()
                if ln:
                    q = Path(ln)
                    images.append(q if q.is_absolute() else p.parent / q)
        elif p.is_dir():
            images += sorted(q for q in p.rglob("*") if q.suffix.lower() in IMAGE_EXT)
    return names, images


def label_path(img: Path) -> Path:
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    return Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")


# ------------------------------------------------------------------ inference
def predict(weights, images, names, imgsz, batch=8):
    """Detections of one model on every image, mapped to the dataset's class ids by name."""
    import torch
    from ultralytics import YOLO
    gpu = torch.cuda.is_available()
    model = YOLO(weights)
    m2d = {int(k): names.index(v) for k, v in model.names.items() if v in names}
    dev = 0 if gpu else "cpu"
    for _ in range(3):                                  # warm-up: CUDA kernels, so the timing is fair
        model.predict(str(images[0]), imgsz=imgsz, device=dev, verbose=False, **fp16_kw(gpu))
    recs, ms = [], []
    stream = model.predict(source=[str(p) for p in images], stream=True, imgsz=imgsz, conf=0.005,
                           iou=0.7, max_det=300, device=dev, batch=batch, verbose=False,
                           **fp16_kw(gpu))
    for img, r in zip(images, stream):
        h, w = r.orig_shape
        b = r.boxes
        if b is not None and len(b):
            cls = b.cls.int().cpu().numpy()
            keep = np.array([c in m2d for c in cls], bool)
            boxes = b.xyxy.cpu().numpy()[keep]
            conf = b.conf.cpu().numpy()[keep]
            cls = np.array([m2d[c] for c in cls[keep]], np.int64)
        else:
            boxes, conf, cls = np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
        rows, _ = read_labels(label_path(img))
        gt_cls = rows[:, 0].astype(np.int64)
        gt_box = np.array([yolo_to_xyxy(r, w, h) for r in rows], np.float32).reshape(-1, 4)
        recs.append(dict(boxes=boxes, conf=conf, cls=cls, gt_cls=gt_cls, gt_box=gt_box))
        ms.append(r.speed.get("inference", 0.0))
    known = set(m2d.values())
    del model
    if gpu:
        torch.cuda.empty_cache()
    return recs, float(np.median(ms)) if ms else 0.0, known


# ------------------------------------------------------------------ mAP (COCO method)
def match_tp(rec):
    """(n_pred, 10) bool: true positive at each IoU threshold. Greedy by confidence, each
    ground-truth box matched once, same class only (the COCO rule)."""
    n, m = len(rec["conf"]), len(rec["gt_cls"])
    tp = np.zeros((n, len(IOUV)), bool)
    if not n or not m:
        return tp
    ious = iou_matrix(rec["boxes"], rec["gt_box"]) * (rec["cls"][:, None] == rec["gt_cls"][None, :])
    order = np.argsort(-rec["conf"], kind="stable")
    cand = order[ious[order].max(1) >= IOUV[0]]       # only boxes that can match at all
    for t, thr in enumerate(IOUV):
        taken = np.zeros(m, bool)
        for i in cand:
            row = np.where(taken, -1.0, ious[i])
            j = int(row.argmax())
            if row[j] >= thr:
                taken[j] = True
                tp[i, t] = True
    return tp


class APData:
    """Pre-sorted per-class detections, so mAP of any re-weighting of the images (bootstrap) is a
    weighted cumulative sum: no re-sorting, no re-matching."""

    def __init__(self, recs, classes):
        self.classes = list(classes)
        self.n_img = len(recs)
        self.gt = np.zeros((self.n_img, len(self.classes)), np.float64)
        col = {c: k for k, c in enumerate(self.classes)}
        per = {c: ([], [], []) for c in self.classes}
        for i, r in enumerate(recs):
            for c in r["gt_cls"]:
                if c in col:
                    self.gt[i, col[c]] += 1
            tp = match_tp(r)
            for c in self.classes:
                sel = r["cls"] == c
                if sel.any():
                    per[c][0].append(r["conf"][sel])
                    per[c][1].append(tp[sel])
                    per[c][2].append(np.full(int(sel.sum()), i))
        self.per = {}
        for c, (cf, tp, im) in per.items():
            if cf:
                cf, tp, im = np.concatenate(cf), np.concatenate(tp), np.concatenate(im)
                o = np.argsort(-cf, kind="stable")
                self.per[c] = (tp[o].astype(np.float64), im[o])

    def ap(self, weights=None):
        """(n_classes, 10) AP; NaN for a class without ground truth under these weights."""
        w = np.ones(self.n_img) if weights is None else weights
        n_gt = w @ self.gt
        out = np.full((len(self.classes), len(IOUV)), np.nan)
        for k, c in enumerate(self.classes):
            if n_gt[k] <= 0:
                continue
            if c not in self.per:
                out[k] = 0.0
                continue
            tp, im = self.per[c]
            pw = w[im][:, None]
            tpc = np.cumsum(tp * pw, 0)
            fpc = np.cumsum((1 - tp) * pw, 0)
            recall = tpc / n_gt[k]
            precision = tpc / np.maximum(tpc + fpc, 1e-12)
            env = np.maximum.accumulate(precision[::-1], 0)[::-1]
            for t in range(len(IOUV)):
                idx = np.searchsorted(recall[:, t], R101, side="left")
                ok = idx < len(recall)
                vals = np.zeros(len(R101))
                vals[ok] = env[idx[ok], t]
                out[k, t] = vals.mean()
        return out


def summarise_ap(ap):
    valid = ~np.isnan(ap[:, 0])
    if not valid.any():
        return 0.0, 0.0
    return float(np.mean(ap[valid])), float(np.mean(ap[valid, 0]))


# ------------------------------------------------------------------ what the HUD wearer sees
def hud_dedupe(boxes, conf, cls):
    """The HUD shows one box per object: a weaker box that overlaps a stronger one is hidden
    (IoU > 0.70 same label, > 0.55 different label), as in vision.TrackManager._dedupe."""
    order = np.argsort(-conf, kind="stable")
    keep = []
    ious = iou_matrix(boxes, boxes)
    for i in order:
        if all(ious[i, k] <= (0.70 if cls[i] == cls[k] else 0.55) for k in keep):
            keep.append(i)
    return np.array(keep, np.int64)


def hud_errors(recs, thr, names):
    """Counts at one confidence threshold, matching at IoU 0.5."""
    tot = Counter()
    conf_pairs = Counter()
    for r in recs:
        sel = np.flatnonzero(r["conf"] >= thr)
        b, cf, c = r["boxes"][sel], r["conf"][sel], r["cls"][sel]
        if len(sel):
            k = hud_dedupe(b, cf, c)
            b, cf, c = b[k], cf[k], c[k]
        gb, gc = r["gt_box"], r["gt_cls"]
        ious = iou_matrix(b, gb)
        taken = np.zeros(len(gc), bool)
        wrong_on = np.zeros(len(gc), bool)
        unmatched = []
        for i in np.argsort(-cf, kind="stable"):
            row = np.where(taken | (gc != c[i]), -1.0, ious[i]) if len(gc) else np.zeros(0)
            if len(row) and row.max() >= 0.5:
                taken[int(row.argmax())] = True
                tot["correct"] += 1
            else:
                unmatched.append(i)
        for i in unmatched:
            row = np.where(taken | (gc == c[i]), -1.0, ious[i]) if len(gc) else np.zeros(0)
            if len(row) and row.max() >= 0.5:
                j = int(row.argmax())
                wrong_on[j] = True
                tot["wrong"] += 1
                conf_pairs[(names[gc[j]], names[c[i]])] += 1
            else:
                tot["false"] += 1
        tot["missed"] += int((~taken & ~wrong_on).sum())
        tot["objects"] += len(gc)
    tp = tot["correct"]
    fp = tot["wrong"] + tot["false"]
    fn = tot["objects"] - tp
    tot["f1"] = 2 * tp / max(2 * tp + fp + fn, 1)
    tot["errors"] = tot["wrong"] + tot["false"] + tot["missed"]
    return tot, conf_pairs


def best_threshold(recs, names):
    best = None
    for t in THRESHOLDS:
        e, _ = hud_errors(recs, float(t), names)
        if best is None or e["f1"] > best[1]["f1"] + 1e-9:
            best = (float(t), e)
    return best


# ------------------------------------------------------------------ report
def evaluate(models, yaml_path, split, imgsz, n_boot, seed=0, out_dir=None):
    names, images = load_split(yaml_path, split)
    if not images:
        raise SystemExit(f"The {split} split of {yaml_path} has no images.")
    images = [p for p in images if p.exists()]
    print(f"[eval] {split} split: {len(images)} images  ·  models: {', '.join(Path(m).name for m in models)}")
    results = []
    for m in models:
        t0 = time.time()
        recs, ms, known = predict(m, images, names, imgsz)
        results.append(dict(model=m, recs=recs, ms=ms, known=known))
        print(f"[eval] {Path(m).name}: inference done in {time.time() - t0:.0f} s")

    gt_classes = sorted({int(c) for r in results[0]["recs"] for c in r["gt_cls"]})
    n_obj = sum(len(r["gt_cls"]) for r in results[0]["recs"])
    common = [c for c in gt_classes if all(c in r["known"] for r in results)]
    rng = np.random.default_rng(seed)
    boots = [np.bincount(rng.integers(0, len(images), len(images)), minlength=len(images)).astype(np.float64)
             for _ in range(n_boot)] if n_boot and len(images) >= 10 else []

    for r in results:
        r["apdata"] = APData(r["recs"], gt_classes)
        r["ap"] = r["apdata"].ap()
        r["map"], r["map50"] = summarise_ap(r["ap"])
        if common != gt_classes:
            idx = [gt_classes.index(c) for c in common]
            r["map_common"] = summarise_ap(r["ap"][idx])[0]
        r["boot"] = np.array([summarise_ap(r["apdata"].ap(w))[0] for w in boots]) if boots else None
        r["at_hud"], r["pairs"] = hud_errors(r["recs"], HUD_CONF, names)
        r["best_t"], r["at_best"] = best_threshold(r["recs"], names)

    ref = results[0]
    lines = []
    P = lines.append
    P(f"HUD VISION  ·  MODEL COMPARISON  ·  {split} split  ·  {len(images)} images  ·  {n_obj} objects  "
      f"·  {len(gt_classes)} classes  ·  imgsz {imgsz}")
    P("")
    colw = 24
    head = f"{'':<34}" + "".join(f"{Path(r['model']).name[:colw - 2]:>{colw}}" for r in results)
    P(head)

    def row(label, fn, fmt="{:.3f}", delta=False):
        cells = []
        for r in results:
            v = fn(r)
            s = fmt.format(v)
            if delta and r is not ref:
                d = v - fn(ref)
                s += f" ({d:+.3f})" if "3f" in fmt else f" ({d:+.0f})"
            cells.append(f"{s:>{colw}}")
        P(f"{label:<34}" + "".join(cells))

    row("mAP50-95 (main score, higher=better)", lambda r: r["map"], delta=True)
    row("mAP50", lambda r: r["map50"], delta=True)
    if common != gt_classes:
        row(f"mAP50-95, the {len(common)} classes all know", lambda r: r["map_common"], delta=True)
    per100 = 100.0 / len(images)
    P("")
    P(f"In the HUD at --conf {HUD_CONF} (per 100 frames, lower is better except correct):")
    row("  correct objects", lambda r: r["at_hud"]["correct"] * per100, "{:.1f}")
    row("  wrong labels", lambda r: r["at_hud"]["wrong"] * per100, "{:.1f}")
    row("  false alarms (nothing there)", lambda r: r["at_hud"]["false"] * per100, "{:.1f}")
    row("  missed objects", lambda r: r["at_hud"]["missed"] * per100, "{:.1f}")
    row("  all mistakes", lambda r: r["at_hud"]["errors"] * per100, "{:.1f}")
    P("")
    row("best --conf for this model", lambda r: r["best_t"], "{:.2f}")
    row("  all mistakes at that --conf", lambda r: r["at_best"]["errors"] * per100, "{:.1f}")
    row("speed, PyTorch ms / image (batch 8)", lambda r: r["ms"], "{:.1f}")
    P("  (the HUD runs a TensorRT engine of the same model: about 3x faster, same results)")

    verdicts = []
    for r in results[1:]:
        d = r["map"] - ref["map"]
        name = Path(r["model"]).name
        ci = None
        if r["boot"] is not None and ref["boot"] is not None:
            diffs = r["boot"] - ref["boot"]
            ci = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)))
        P("")
        P(f"{name} vs {Path(ref['model']).name}:")
        P(f"  mAP50-95 change {d:+.3f}" + (f"   95% interval {ci[0]:+.3f} .. {ci[1]:+.3f}" if ci else
                                          "   (too few images for an interval)"))
        ap_d = r["ap"].mean(1) - ref["ap"].mean(1)
        n_gt = r["apdata"].gt.sum(0)
        order = [k for k in np.argsort(-np.abs(np.nan_to_num(ap_d))) if not np.isnan(ap_d[k])][:8]
        if order:
            P("  biggest changes by class (AP50-95):")
            for k in order:
                P(f"    {names[gt_classes[k]]:<18}{ref['ap'][k].mean():.3f} -> {r['ap'][k].mean():.3f}"
                  f"  ({ap_d[k]:+.3f}, {int(n_gt[k])} objects)")
        errs_ref, errs_new = ref["at_best"]["errors"], r["at_best"]["errors"]
        if ci and ci[0] > 0 and errs_new <= errs_ref * 1.02:
            v = f"BETTER: switch to {name} (use --conf {r['best_t']:.2f})"
        elif ci and ci[1] < 0:
            v = f"WORSE: keep {Path(ref['model']).name}"
        elif not ci and d > 0.02 and errs_new < errs_ref:
            v = f"PROBABLY BETTER: {name} (collect more test frames to be sure)"
        elif d > 0 and errs_new < errs_ref:
            v = (f"SLIGHTLY BETTER, NOT PROVEN: the difference is within luck on {len(images)} images. "
                 f"Collect more test frames, or train on more data")
        else:
            v = f"NO CLEAR IMPROVEMENT: keep {Path(ref['model']).name}"
        verdicts.append(dict(model=r["model"], verdict=v, delta_map=d, ci=ci))
        P(f"  VERDICT: {v}")

    for r in results:
        if r["pairs"]:
            P("")
            P(f"Most common wrong labels, {Path(r['model']).name} at --conf {HUD_CONF} (real -> shown):")
            for (a, b), n in r["pairs"].most_common(6):
                P(f"    {a} -> {b}: {n}")
    text = "\n".join(lines)
    print("\n" + text + "\n")

    out_dir = Path(out_dir) if out_dir else HERE / "runs" / "eval" / time.strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    js = dict(split=split, images=len(images), objects=n_obj, imgsz=imgsz, verdicts=verdicts, models=[
        dict(model=r["model"], map=r["map"], map50=r["map50"], ms=r["ms"], best_conf=r["best_t"],
             at_hud={k: v for k, v in r["at_hud"].items()}, at_best={k: v for k, v in r["at_best"].items()},
             per_class={names[c]: float(np.nanmean(r["ap"][k])) for k, c in enumerate(gt_classes)},
             wrong_labels=[[a, b, n] for (a, b), n in r["pairs"].most_common(20)])
        for r in results])
    (out_dir / "report.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    print(f"[eval] report saved to {out_dir}")
    return js


def newest_model():
    models = sorted((HERE / "models").glob("*.pt"), key=lambda p: p.stat().st_mtime)
    return str(models[-1]) if models else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compare detection models on your own test frames.")
    ap.add_argument("--models", nargs="+", help="weights to compare; the first is the reference "
                                                "(default: yolo26l.pt and the newest models/*.pt)")
    ap.add_argument("--data", default=str(DATASET / "hud_data.yaml"))
    ap.add_argument("--split", default="test", help="test (default) or val")
    ap.add_argument("--imgsz", type=int, default=960, help="the HUD's inference size on a GPU")
    ap.add_argument("--bootstrap", type=int, default=300, help="resamples for the confidence interval (0 = off)")
    ap.add_argument("--out", help="report folder (default runs/eval/<time>)")
    args = ap.parse_args(argv)

    models = args.models
    if not models:
        new = newest_model()
        if not new:
            raise SystemExit("No trained model in models/ yet: train one (python train.py) or pass --models.")
        models = [str(HERE / "yolo26l.pt"), new]
    for m in models:
        if not m.endswith(".pt"):
            raise SystemExit(f"{m}: compare the .pt weights (a TensorRT engine gives the same results).")
        if not Path(m).exists() and Path(m).name != Path(m).as_posix():
            raise SystemExit(f"{m} not found")
    if not Path(args.data).exists():
        raise SystemExit(f"{args.data} not found. Build the dataset first:  python dataset.py build")
    split = args.split
    names, imgs = load_split(Path(args.data), split)
    if not imgs and split == "test":
        print("[eval] the dataset has no test split: using the validation split "
              "(it also chose the best training epoch, so scores are slightly optimistic)")
        split = "val"
    evaluate(models, Path(args.data), split, args.imgsz, args.bootstrap, out_dir=args.out)


if __name__ == "__main__":
    sys.exit(main())
