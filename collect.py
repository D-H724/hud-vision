"""
Collect mode: saves raw camera frames (no HUD drawn on them) for training, while the HUD runs.

It does not save every frame. Most frames teach the model nothing new, so it saves the ones it is
likely to get wrong (active learning):

    manual      you pressed C (or MARK on the phone): "this frame is wrong"
    flip        a tracked object changed its label (e.g. chair -> couch)
    conflict    the detector disagrees with a confirmed object's label this frame
    overlap     two different labels on the same object (e.g. person + cat on one head)
    rejected    an object seen many frames in a row but never confident enough to show
    uncertain   a detection in the grey zone (confidence 0.25-0.55)
    baseline    an ordinary frame every few seconds, so normal scenes are represented too

Every saved frame also gets the AI's detections as a YOLO label file (pre-labels): in review.py
you only fix its mistakes. Saving runs on its own thread, so the HUD frame rate is unaffected.
Blurred frames and frames that look like one already saved are skipped (except manual marks).
"""
from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

import numpy as np

from dataset import (NoveltyFilter, ensure_classes, imwrite_jpg, iou, is_blank, new_session,
                     sharpness, thumbnail, write_labels, xyxy_to_yolo)

# a frame that looks this similar (mean grey difference of a 32x18 thumbnail, 0-255) to one
# already saved is skipped: per reason, because a label flip on a still scene is still worth one
NOVELTY_MIN = {"manual": 0.0, "flip": 2.0, "conflict": 2.0, "overlap": 4.0, "rejected": 4.0,
               "uncertain": 5.0, "baseline": 8.0}


class Collector:
    def __init__(self, root, model_names, model_label="", source_label="", min_gap=1.0,
                 baseline_every=10.0, max_frames=3000, uncertain=(0.25, 0.55), prelabel_conf=0.25):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.classes, self.id_map = ensure_classes(model_names, self.root)
        self.model_names = dict(model_names) if not isinstance(model_names, (list, tuple)) \
            else dict(enumerate(model_names))
        self.session = new_session(self.root, "session")
        self.model_label, self.source_label = model_label, source_label
        self.min_gap, self.baseline_every, self.max_frames = min_gap, baseline_every, max_frames
        self.lo, self.hi = uncertain
        self.prelabel_conf = prelabel_conf

        self.saved = self.dropped = 0
        self.last_save = self.last_baseline = self.last_manual = 0.0
        self.novelty = NoveltyFilter()
        self.sharp = []                     # recent sharpness samples, for a relative blur test
        self.frame_i = 0
        self.prev_label = {}                # track id -> label last frame
        self.prev_thumb = None
        self.settle_until = 0.0             # after a scene cut / whip pan: tracks re-associate
        self.reported_rejected = set()
        self.full = False

        self.q = queue.Queue(maxsize=8)
        self.meta = (self.session.path / "meta.jsonl").open("a", encoding="utf-8")
        self.thread = threading.Thread(target=self._writer, daemon=True)
        self.thread.start()

    # -------------------------------------------------------------- triggers
    def _reasons(self, dets, tracks, fw, fh, settled=True):
        """settled=False right after a scene cut or a whip pan: the tracker can hand an old track id
        to a different object there, which looks like a label conflict / flip but is not the
        model's mistake. Those two reasons are ignored until tracking settles."""
        names, out = self.model_names, []
        min_area = 0.002 * fw * fh                  # tiny boxes are noise, not teachable mistakes
        for tid, c, cf, box in dets:
            x1, y1, x2, y2 = box
            big = (x2 - x1) * (y2 - y1) >= min_area
            if self.lo <= cf < self.hi and big:
                out.append(f"uncertain:{names[c]} {cf:.2f}")
            tr = tracks.tracks.get(tid)
            # a very confident different label is a track id switch rather than a confusion
            if (settled and tr is not None and tr.confirmed and tr.label and names[c] != tr.label
                    and 0.3 <= cf < 0.8 and big):
                out.append(f"conflict:{tr.label} seen as {names[c]} {cf:.2f}")
        for i in range(len(dets)):
            for j in range(i + 1, len(dets)):
                a, b = dets[i], dets[j]
                if a[1] != b[1] and min(a[2], b[2]) >= 0.25 and iou(a[3], b[3]) > 0.6:
                    out.append(f"overlap:{names[a[1]]} / {names[b[1]]}")
        live = set()
        for tid, tr in tracks.tracks.items():
            live.add(tid)
            prev = self.prev_label.get(tid)
            if settled and prev and tr.label and prev != tr.label:
                out.append(f"flip:{prev} -> {tr.label}")
            self.prev_label[tid] = tr.label
            if not tr.confirmed and tr.hits >= 8 and tid not in self.reported_rejected:
                self.reported_rejected.add(tid)
                out.append(f"rejected:{tr.label} {tr.conf:.2f}")
        for tid in list(self.prev_label):
            if tid not in live:
                del self.prev_label[tid]
        self.reported_rejected &= live
        return out

    def step(self, frame, now, dets, tracks, manual=False):
        """Call once per HUD frame, after tracks.update(). Returns the saved reasons, or None."""
        self.frame_i += 1
        if self.full or frame is None:
            return None
        if self.frame_i == 1:
            self.last_baseline = now                           # first routine sample once tracks exist
        fh, fw = frame.shape[:2]
        th = thumbnail(frame)                                  # ~0.3 ms
        if self.prev_thumb is not None and float(np.abs(th - self.prev_thumb).mean()) > 20.0:
            self.settle_until = now + 0.5                      # scene cut or whip pan
        self.prev_thumb = th
        reasons = self._reasons(dets, tracks, fw, fh, settled=now >= self.settle_until)
        if self.frame_i % 15 == 0:                             # cheap blur reference (~0.3 ms)
            self._sample_sharpness(frame)
        if manual:
            if now - self.last_manual < 0.25:                  # debounce a double press
                return None
            self.last_manual = now
            reasons = ["manual"] + reasons
        elif reasons:
            if now - self.last_save < self.min_gap:
                return None
        elif now - self.last_baseline >= self.baseline_every and now - self.last_save >= self.min_gap:
            reasons = ["baseline"]
        else:
            return None

        kind = min((r.split(":")[0] for r in reasons), key=lambda k: NOVELTY_MIN.get(k, 5.0))
        if kind != "manual":
            if is_blank(frame):
                return None
            if self.novelty.difference(th) < NOVELTY_MIN.get(kind, 5.0):
                return None
            s = self._sample_sharpness(frame)
            if len(self.sharp) >= 8 and s < 0.35 * float(np.median(self.sharp)):
                return None                                    # motion blur from a head turn
        if kind == "baseline":
            self.last_baseline = now
        self.novelty.add(th)
        self.last_save = now
        self._save(frame, now, dets, tracks, reasons)
        return reasons

    def _sample_sharpness(self, frame):
        s = sharpness(frame)
        self.sharp.append(s)
        if len(self.sharp) > 60:
            self.sharp.pop(0)
        return s

    # -------------------------------------------------------------- saving
    def _prelabels(self, dets, tracks, fw, fh):
        """The AI's boxes as YOLO rows. When this frame's detection is weak, the confirmed track's
        voted label (many frames of evidence) is the better guess; a strong detection wins."""
        cand = []
        for tid, c, cf, box in dets:
            if cf < self.prelabel_conf:
                continue
            tr = tracks.tracks.get(tid)
            label = self.model_names[c]
            if tr is not None and tr.confirmed and tr.label and cf < 0.5 and tr.conf > cf:
                label = tr.label
            cid = self.classes.index(label) if label in self.classes else self.id_map[c]
            cand.append((float(cf), cid, [float(v) for v in box]))
        cand.sort(key=lambda x: -x[0])
        kept = []
        for cf, cid, box in cand:                              # one object, one box
            if not any(iou(box, k[2]) > 0.7 for k in kept):
                kept.append((cf, cid, box))
        rows, meta = [], []
        for cf, cid, box in kept:
            cx, cy, bw, bh = xyxy_to_yolo(box, fw, fh)
            if bw * fw < 4 or bh * fh < 4:
                continue
            rows.append([cid, cx, cy, bw, bh])
            meta.append([cid, round(cf, 3), round(cx, 5), round(cy, 5), round(bw, 5), round(bh, 5)])
        return rows, meta

    def _save(self, frame, now, dets, tracks, reasons):
        fh, fw = frame.shape[:2]
        rows, det_meta = self._prelabels(dets, tracks, fw, fh)
        self.saved += 1
        name = f"{self.saved:06d}.jpg"
        meta = {"image": name, "t": round(now, 3), "reasons": reasons, "dets": det_meta,
                "w": fw, "h": fh, "model": self.model_label, "source": self.source_label}
        try:
            self.q.put_nowait((name, frame.copy(), rows, meta))
        except queue.Full:                                     # disk too slow: never stall the HUD
            self.saved -= 1
            self.dropped += 1
            return
        if self.saved >= self.max_frames:
            self.full = True

    def _writer(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            name, frame, rows, meta = item
            try:
                imwrite_jpg(self.session.images_dir / name, frame, 95)
                write_labels(self.session.label_path(Path(name)), rows)
                self.meta.write(json.dumps(meta) + "\n")
                self.meta.flush()
            except OSError as e:
                print(f"[collect] could not save {name}: {e}")

    def status(self):
        if self.full:
            return f"COLLECT  ·  FULL  ·  {self.saved} FRAMES", False
        return f"COLLECT  ·  {self.saved} FRAMES", True

    def close(self):
        self.q.put(None)
        self.thread.join(timeout=10.0)
        self.meta.close()
        if self.saved == 0:                                    # nothing saved: leave no empty folder
            try:
                for d in (self.session.images_dir, self.session.labels_dir):
                    d.rmdir()
                (self.session.path / "meta.jsonl").unlink(missing_ok=True)
                self.session.path.rmdir()
            except OSError:
                pass
