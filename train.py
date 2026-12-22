"""
Fine-tune the HUD's detector on your own reviewed frames, then compare it with the current model.

    python train.py                       # yolo26l.pt + data/dataset/hud_data.yaml, settings for this GPU
    python train.py --epochs 80           # longer
    python train.py --model yolo26x.pt    # bigger model (slower in the HUD, more accurate)
    python train.py --resume              # continue an interrupted training run

What it does:
  1. checks the dataset (python dataset.py build) and the GPU
  2. fine-tunes from the current weights, keeping what the model already knows (low learning rate,
     backbone frozen for small datasets, augmentation suited to a head-worn camera)
  3. copies the best epoch to models/hud-<date>-<time>.pt (a unique name, never overwritten)
  4. runs evaluate.py: the new model against the current one on the held-out test frames
  5. prints the command that puts the new model in the HUD (TensorRT engine included)

Training uses the GPU fully: close games / other GPU apps, keep the laptop on mains power.
Rough time on an RTX 4050 Laptop: ~1-2 minutes per epoch per 1000 images at 960 px with yolo26l.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs" / "train"
MODELS = HERE / "models"


def count_lines(p: Path):
    return sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()) if p.exists() else 0


def dataset_info(yaml_path: Path):
    import yaml
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    base = Path(cfg.get("path") or yaml_path.parent)
    names = cfg["names"]
    nc = len(names)
    n = {k: count_lines(base / cfg[k]) if cfg.get(k) else 0 for k in ("train", "val", "test")}
    return nc, n


def newest_last():
    runs = sorted(RUNS.glob("*/weights/last.pt"), key=lambda p: p.stat().st_mtime)
    return runs[-1] if runs else None


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fine-tune the HUD detector on your reviewed frames.")
    ap.add_argument("--data", default=str(HERE / "data" / "dataset" / "hud_data.yaml"))
    ap.add_argument("--model", default=str(HERE / "yolo26l.pt"), help="starting weights (the HUD's current model)")
    ap.add_argument("--epochs", type=int, default=0, help="0 = auto from the dataset size")
    ap.add_argument("--imgsz", type=int, default=960, help="train at the size the HUD runs at")
    ap.add_argument("--batch", type=float, default=-1,
                    help="-1 = largest that fits (~60%% of GPU memory); a number = that batch size")
    ap.add_argument("--freeze", default="auto",
                    help="layers to freeze: auto = backbone (10) for under 500 images, else 0")
    ap.add_argument("--patience", type=int, default=20, help="stop early after this many epochs without improvement")
    ap.add_argument("--workers", type=int, default=min(6, max(2, (os.cpu_count() or 4) // 4)))
    ap.add_argument("--cache", choices=("off", "ram", "disk"), default="off",
                    help="cache decoded images: faster epochs, more RAM / disk")
    ap.add_argument("--name", default="", help="run name (default hud-<date>-<time>)")
    ap.add_argument("--resume", action="store_true", help="continue the last interrupted run")
    ap.add_argument("--no-eval", action="store_true", help="skip the comparison after training")
    args = ap.parse_args(argv)

    import torch
    from ultralytics import YOLO

    gpu = torch.cuda.is_available()
    if not gpu:
        print("[train] WARNING: no NVIDIA GPU found: training on the CPU takes days. Check the CUDA PyTorch install.")
    else:
        p = torch.cuda.get_device_properties(0)
        print(f"[train] GPU {p.name}, {p.total_memory / 2**30:.1f} GB")

    if args.resume:
        last = newest_last()
        if last is None:
            raise SystemExit("Nothing to resume: no runs/train/*/weights/last.pt")
        print(f"[train] resuming {last.parent.parent.name}")
        model = YOLO(str(last))
        model.train(resume=True)
        run_dir = last.parent.parent
        base_model = args.model
    else:
        data = Path(args.data)
        if not data.exists():
            raise SystemExit(f"{data} not found. Build the dataset first:  python dataset.py build")
        nc, n = dataset_info(data)
        if n["train"] < 20:
            raise SystemExit(f"Only {n['train']} training images: review more frames first (python review.py).")
        if n["train"] < 200:
            print(f"[train] NOTE: {n['train']} training images is few: expect a small gain at best. "
                  f"500+ reviewed frames make a clear difference.")
        epochs = args.epochs or (100 if n["train"] < 300 else 60 if n["train"] < 1500 else 40)
        freeze = (10 if n["train"] < 500 else 0) if args.freeze == "auto" else int(args.freeze)
        name = args.name or time.strftime("hud-%Y%m%d-%H%M")
        batch = int(args.batch) if args.batch >= 1 or args.batch == -1 else args.batch
        print(f"[train] {Path(args.model).name} -> {name}: {n['train']} train / {n['val']} val / {n['test']} test "
              f"images, {nc} classes, {epochs} epochs at {args.imgsz} px, freeze {freeze}")
        model = YOLO(args.model)
        base_nc = len(model.names)
        if nc != base_nc:
            print(f"[train] the dataset has {nc} classes, the model {base_nc}: its class layer is retrained.")
        model.train(
            data=str(data), epochs=epochs, imgsz=args.imgsz, batch=batch, device=0 if gpu else "cpu",
            workers=args.workers, cache=False if args.cache == "off" else args.cache,
            project=str(RUNS), name=name, exist_ok=False,
            patience=args.patience, freeze=freeze or None, seed=0, deterministic=False,
            cos_lr=True, close_mosaic=10, amp=gpu, plots=True, verbose=True,
            # augmentation for a head-worn camera: small head tilts, changing light, near and far
            degrees=3.0, hsv_v=0.5, scale=0.5, translate=0.1, fliplr=0.5, mosaic=1.0, mixup=0.05,
        )
        run_dir = Path(model.trainer.save_dir)
        base_model = args.model

    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"Training finished without {best}")
    MODELS.mkdir(exist_ok=True)
    final = MODELS / f"{run_dir.name}.pt"
    i = 1
    while final.exists():
        final = MODELS / f"{run_dir.name}-{i}.pt"
        i += 1
    shutil.copy2(best, final)
    print(f"\n[train] best epoch saved as {final}")
    print(f"        training curves and examples: {run_dir}")

    verdict = None
    if not args.no_eval:
        print("\n[train] comparing it with the current model on the held-out frames...")
        out = run_dir / "comparison"
        sys.stdout.flush()                              # keep this output in order with the child's
        r = subprocess.run([sys.executable, str(HERE / "evaluate.py"), "--models", str(base_model), str(final),
                            "--data", args.data, "--out", str(out)], cwd=str(HERE))
        rep = out / "report.json"
        if r.returncode == 0 and rep.exists():
            import json
            v = json.loads(rep.read_text(encoding="utf-8"))["verdicts"]
            verdict = v[0]["verdict"] if v else None
    rel = os.path.relpath(final, HERE)
    print("\n" + "=" * 78)
    if verdict:
        print(f"RESULT: {verdict}")
    print("To use the new model in the HUD (builds its TensorRT engine once, ~10 min):")
    print(f"    python hud.py --source phone --model {rel} --engine build")
    print("=" * 78)


if __name__ == "__main__":
    main()
