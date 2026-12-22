"""
Tests for the training-data tools: collect mode, labels, dataset split, review editor, evaluation.
No camera, no GPU and no model download needed.
Run:  python -m pytest tests      or      python tests/test_training.py
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import dataset as ds  # noqa: E402
from collect import Collector  # noqa: E402
from evaluate import IOUV, APData, hud_errors, match_tp  # noqa: E402
from review import Editor, build_queue  # noqa: E402
from vision import TrackManager, focal_from_hfov  # noqa: E402

NAMES = {0: "person", 15: "cat", 16: "dog", 56: "chair", 57: "couch"}
FW, FH = 1280, 720


class TempDir:
    def __enter__(self):
        self.path = Path(tempfile.mkdtemp(prefix="hudtest_"))
        return self.path

    def __exit__(self, *exc):
        shutil.rmtree(self.path, ignore_errors=True)


def scene(seed):
    """A sharp, textured frame (random blocks): each seed looks like a different scene."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (18, 32, 3), dtype=np.uint8)
    img = np.kron(small, np.ones((40, 40, 1), np.uint8))
    return np.ascontiguousarray(img)


# ------------------------------------------------------------------ labels and classes
def test_yolo_box_round_trip():
    box = (100.0, 50.0, 400.0, 350.0)
    row = ds.xyxy_to_yolo(box, FW, FH)
    back = ds.yolo_to_xyxy((0, *row), FW, FH)
    assert np.allclose(back, box, atol=1e-3)


def test_box_outside_image_is_clipped_on_conversion():
    cx, cy, w, h = ds.xyxy_to_yolo((-50, -10, 200, 100), FW, FH)
    assert abs((cx - w / 2)) < 1e-9 and abs(cy - h / 2) < 1e-9


def test_read_labels_reports_bad_lines():
    with TempDir() as d:
        p = d / "a.txt"
        p.write_text("0 0.5 0.5 0.2 0.2\n1 0.5 0.5\nx 0.1 0.1 0.1 0.1\n2.5 0.5 0.5 0.1 0.1\n\n")
        rows, problems = ds.read_labels(p)
        assert rows.shape == (1, 5) and len(problems) == 3


def test_clean_rows_clips_small_overshoot_and_drops_bad_boxes():
    good, problems = ds.clean_rows([[0, 0.5, 0.5, 1.01, 0.4],      # overshoots by 0.005: clipped
                                    [3, 0.5, 0.5, 0.2, 0.2],       # class 3 of 2
                                    [1, 0.5, 0.5, 0.0, 0.2],       # no width
                                    [1, 1.4, 0.5, 0.2, 0.2]], nc=2)  # outside
    assert len(good) == 1 and len(problems) == 3
    c, cx, cy, w, h = good[0]
    assert cx - w / 2 >= 0 and cx + w / 2 <= 1


def test_shared_classes_keep_their_ids_and_new_ones_append():
    with TempDir() as d:
        names, m = ds.ensure_classes({0: "person", 1: "car"}, d)
        assert names == ["person", "car"] and m == {0: 0, 1: 1}
        names, m = ds.ensure_classes({0: "car", 1: "door"}, d)      # other model, other order
        assert names == ["person", "car", "door"] and m == {0: 1, 1: 2}
        assert ds.read_classes(d) == ["person", "car", "door"]


# ------------------------------------------------------------------ split
def test_scenes_never_straddle_splits():
    items = []
    t = 0.0
    for g in range(40):                                  # 40 scenes of 10 frames, a minute apart
        for i in range(10):
            items.append((f"g{g}_{i}", t + i * 1.5))
        t += 60.0
    groups = ds.group_frames(items, gap_s=20, max_len_s=45)
    assert len(groups) == 40
    split = ds.assign_groups(groups, {"train": 0.7, "val": 0.15, "test": 0.15}, seed=1)
    where = {k: s for s, keys in split.items() for k in keys}
    for g in range(40):
        assert len({where[f"g{g}_{i}"] for i in range(10)}) == 1
    n = {k: len(v) for k, v in split.items()}
    assert sum(n.values()) == 400
    assert 40 <= n["val"] <= 80 and 40 <= n["test"] <= 80


def test_fusion_weakens_boxes_found_by_one_pass_only():
    a = np.array([[100, 100, 200, 200, 0.9, 0]], np.float32)
    b = np.array([[104, 98, 204, 202, 0.8, 0]], np.float32)
    ghost = np.array([[500, 500, 560, 560, 0.6, 3]], np.float32)
    fused = ds.fuse_boxes([a, np.concatenate([b, ghost]), a])
    assert len(fused) == 2
    real = fused[fused[:, 5] == 0][0]
    lone = fused[fused[:, 5] == 3][0]
    assert real[4] > 0.8 and abs(lone[4] - 0.2) < 1e-6   # 0.6 found by 1 of 3 passes
    assert 100 < real[0] < 104


# ------------------------------------------------------------------ collect mode
def make_collector(root, **kw):
    return Collector(root, NAMES, model_label="test", source_label="unit", min_gap=1.0,
                     baseline_every=1e9, **kw)


def chair_then_couch(col, tm, frame, t0, frame2=None):
    """A chair that the detector starts calling a couch (conf 0.6): the track's label flips.
    frame2: show this frame from the first "couch" on (a scene cut)."""
    box = np.array([300, 200, 700, 600], np.float32)
    saved = []
    t = t0
    for cls, cf, n in ((56, 0.9, 8), (57, 0.6, 12)):
        for _ in range(n):
            dets = [(1, cls, cf, box)]
            tm.update(t, dets, FW, FH)
            r = col.step(frame2 if (frame2 is not None and cls == 57) else frame, t, dets, tm)
            if r:
                saved.append(r)
            t += 1 / 30
    return saved, t


def test_collector_saves_the_moment_the_detector_disagrees():
    with TempDir() as d:
        col = make_collector(d)
        tm = TrackManager(NAMES, focal_from_hfov(FW, 70))
        saved, _ = chair_then_couch(col, tm, scene(1), 100.0)
        col.close()
        # the first "couch" on a confirmed chair is saved; the flip a few frames later is the
        # same scene within a second, so it is not saved twice
        assert len(saved) == 1 and saved[0][0] == "conflict:chair seen as couch 0.60"
        imgs = col.session.images()
        assert len(imgs) == 1
        rows, problems = ds.read_labels(col.session.label_path(imgs[0]))
        assert not problems and rows.shape == (1, 5)
        assert ds.read_classes(d)[int(rows[0, 0])] == "couch"       # a solid detection wins the pre-label
        meta = list(col.session.meta().values())[0]
        assert meta["w"] == FW and meta["dets"][0][1] == 0.6


def test_collector_ignores_label_changes_at_a_scene_cut():
    with TempDir() as d:
        col = make_collector(d)
        tm = TrackManager(NAMES, focal_from_hfov(FW, 70))
        saved, _ = chair_then_couch(col, tm, scene(1), 100.0, frame2=scene(2))
        col.close()
        assert saved == []                         # the tracker re-used an id across the cut


def test_weak_detection_takes_the_tracks_voted_label_for_the_prelabel():
    with TempDir() as d:
        col = make_collector(d)
        tm = TrackManager(NAMES, focal_from_hfov(FW, 70))
        box = np.array([300, 200, 700, 600], np.float32)
        t = 0.0
        for _ in range(8):
            tm.update(t, [(1, 56, 0.9, box)], FW, FH)
            col.step(scene(1), t, [(1, 56, 0.9, box)], tm)
            t += 1 / 30
        dets = [(1, 57, 0.4, box)]                 # one weak "couch" frame on a solid chair
        tm.update(t, dets, FW, FH)
        assert col.step(scene(1), t + 5, dets, tm, manual=True)
        col.close()
        rows, _ = ds.read_labels(col.session.label_path(col.session.images()[0]))
        assert ds.read_classes(d)[int(rows[0, 0])] == "chair"


def test_collector_saves_a_label_flip():
    with TempDir() as d:
        col = make_collector(d)
        tm = TrackManager(NAMES, focal_from_hfov(FW, 70))
        box = np.array([300, 200, 700, 600], np.float32)
        t, saved = 50.0, []
        for cls, n in ((15, 4), (16, 8)):          # too weak to confirm (conf 0.2): cat -> dog
            for _ in range(n):
                dets = [(2, cls, 0.2, box)]
                tm.update(t, dets, FW, FH)
                r = col.step(scene(7), t, dets, tm)
                if r:
                    saved.append(r)
                t += 1 / 30
        col.close()
        assert len(saved) == 1 and saved[0][0] == "flip:cat -> dog"


def test_collector_skips_the_same_scene_but_keeps_manual_marks():
    with TempDir() as d:
        col = make_collector(d)
        tm = TrackManager(NAMES, focal_from_hfov(FW, 70))
        frame = scene(2)
        box = np.array([100, 100, 400, 500], np.float32)
        t, n_saved = 10.0, 0
        for i in range(120):                       # 4 s of an uncertain dog on a still scene
            dets = [(5, 16, 0.35, box)]
            tm.update(t, dets, FW, FH)
            if col.step(frame, t, dets, tm):
                n_saved += 1
            t += 1 / 30
        assert n_saved == 1                         # the first one only: nothing new afterwards
        assert col.step(frame, t, [(5, 16, 0.35, box)], tm, manual=True)
        assert not col.step(frame, t + 0.1, [], tm, manual=True)   # double press within 0.25 s
        assert col.step(scene(3), t + 2.0, [(5, 16, 0.35, box)], tm)  # new scene: saved
        col.close()
        assert len(col.session.images()) == 3
        reasons = [m["reasons"][0] for m in col.session.meta().values()]
        assert reasons.count("manual") == 1


def test_collector_rejects_motion_blur():
    with TempDir() as d:
        col = make_collector(d)
        tm = TrackManager(NAMES, focal_from_hfov(FW, 70))
        for i in range(10):                         # sharpness reference from normal frames
            col._sample_sharpness(scene(100 + i))
        import cv2
        blurred = cv2.GaussianBlur(scene(4), (0, 0), 25)
        box = np.array([100, 100, 400, 500], np.float32)
        assert not col.step(blurred, 5.0, [(1, 16, 0.4, box)], tm)
        assert col.step(scene(5), 7.0, [(1, 16, 0.4, box)], tm)
        col.close()


def test_collector_leaves_no_empty_session():
    with TempDir() as d:
        col = make_collector(d)
        col.close()
        assert not col.session.path.exists()
        assert (d / "classes.txt").exists()


def test_collector_stops_at_the_limit():
    with TempDir() as d:
        col = make_collector(d, max_frames=2)
        tm = TrackManager(NAMES, focal_from_hfov(FW, 70))
        box = np.array([100, 100, 400, 500], np.float32)
        n = sum(bool(col.step(scene(10 + i), 10.0 + 2 * i, [(1, 16, 0.4, box)], tm)) for i in range(5))
        col.close()
        assert n == 2 and col.full and col.status()[1] is False


# ------------------------------------------------------------------ dataset build
def fake_session(root, name, n, t0, status="done", reasons=("uncertain:dog 0.40",)):
    s = ds.new_session(root, "s")
    s.path.rename(root / name)
    s = ds.Session(root / name)
    review = {}
    with (s.path / "meta.jsonl").open("w") as f:
        for i in range(n):
            img = f"{i:06d}.jpg"
            ds.imwrite_jpg(s.images_dir / img, scene(hash((name, i)) % 1000)[:48, :64])
            ds.write_labels(s.label_path(Path(img)), [[i % 2, 0.5, 0.5, 0.3, 0.3]])
            f.write(json.dumps({"image": img, "t": t0 + i * 30.0, "reasons": list(reasons)}) + "\n")
            if status:
                review[Path(img).stem] = {"status": status}
    s.save_review(review)
    return s


def test_build_writes_lists_and_holds_out_whole_sessions():
    with TempDir() as d:
        root, out = d / "collect", d / "dataset"
        root.mkdir()
        ds.write_classes(["person", "dog"], root)
        fake_session(root, "session_a", 30, 0.0)
        fake_session(root, "session_b", 10, 1e6)
        fake_session(root, "session_c", 5, 2e6, status=None)          # never reviewed: left out
        ds.main(["--root", str(root), "build", "--out", str(out), "--test-sessions", "session_b"])
        lists = {k: (out / f"{k}.txt").read_text().split() for k in ("train", "val", "test")}
        assert len(lists["test"]) == 10 and all("session_b" in p for p in lists["test"])
        assert len(lists["train"]) + len(lists["val"]) == 30
        assert not any("session_c" in p for v in lists.values() for p in v)
        y = (out / "hud_data.yaml").read_text()
        assert "test: test.txt" in y and '1: "dog"' in y
        for p in lists["train"]:                      # Ultralytics finds labels by images -> labels
            assert Path(p.replace("/images/", "/labels/")).with_suffix(".txt").exists()


def test_review_queue_puts_your_marks_first():
    with TempDir() as d:
        fake_session(d, "session_a", 3, 0.0, status=None)
        fake_session(d, "session_b", 2, 10.0, status=None, reasons=("manual",))
        q = build_queue(d)
        assert [it["session"].name for it in q][:2] == ["session_b", "session_b"]
        assert len(q) == 5


# ------------------------------------------------------------------ review editor
def test_editor_draw_select_resize_move_delete_undo():
    ed = Editor([], 1280, 720)
    ed.press(100, 100, tol=5, new_class=3)
    ed.move(300, 260)
    assert ed.release() == "new" and ed.boxes[0][:5] == [3, 100, 100, 300, 260]
    ed.press(300, 260, tol=5, new_class=0)           # bottom-right corner of the selected box
    ed.move(350, 300)
    assert ed.release() == "edit" and ed.boxes[0][3:5] == [350, 300]
    ed.press(200, 200, tol=5, new_class=0)           # inside: move by (+10, +20)
    ed.move(210, 220)
    ed.release()
    assert ed.boxes[0][1:5] == [110, 120, 360, 320]
    ed.set_class(1)
    assert ed.boxes[0][0] == 1
    ed.delete()
    assert ed.boxes == []
    ed.undo()
    ed.undo()
    assert ed.boxes[0][0] == 3                       # back before the class change
    rows = ed.rows()
    assert len(rows) == 1 and rows[0][0] == 3


def test_editor_click_without_drag_changes_nothing():
    ed = Editor([[0, 10, 10, 100, 100, 0.4]], 640, 480)
    ed.press(50, 50, tol=4, new_class=1)
    assert ed.release() == "select" and not ed.dirty and ed.boxes[0][5] == 0.4
    ed.press(400, 400, tol=4, new_class=1)          # tiny drag on empty space: no box
    ed.move(401, 401)
    assert ed.release() is None and len(ed.boxes) == 1


def test_editor_picks_the_smallest_box_under_the_cursor():
    ed = Editor([[0, 0, 0, 600, 400, None], [1, 100, 100, 200, 200, None]], 640, 480)
    assert ed.box_at(150, 150) == 1 and ed.box_at(400, 300) == 0


# ------------------------------------------------------------------ TensorRT engine of a retrained model
def test_engine_built_from_other_weights_is_detected():
    import hud
    with TempDir() as d:
        w = d / "best.pt"
        w.write_bytes(b"weights of training run 1")
        eng = d / "best_544x960.engine"
        eng.write_bytes(b"engine")
        assert not hud.engine_is_stale(eng, w)                  # no record: an older engine, trusted
        eng.with_name(eng.name + ".json").write_text(json.dumps({"sha1": hud.file_sha1(w)}))
        assert not hud.engine_is_stale(eng, w)
        w.write_bytes(b"weights of training run 2")             # same file name, new training
        assert hud.engine_is_stale(eng, w)


# ------------------------------------------------------------------ evaluation
def rec(boxes, conf, cls, gt_box, gt_cls):
    return dict(boxes=np.array(boxes, np.float32).reshape(-1, 4), conf=np.array(conf, np.float32),
                cls=np.array(cls, np.int64), gt_box=np.array(gt_box, np.float32).reshape(-1, 4),
                gt_cls=np.array(gt_cls, np.int64))


def test_perfect_predictions_score_one():
    r = rec([[0, 0, 10, 10], [20, 20, 40, 40]], [0.9, 0.8], [0, 1], [[0, 0, 10, 10], [20, 20, 40, 40]], [0, 1])
    ap = APData([r], [0, 1]).ap()
    assert np.allclose(ap, 1.0)


def test_map_matches_ultralytics_on_random_data():
    from ultralytics.utils.metrics import ap_per_class
    rng = np.random.default_rng(0)
    recs = []
    for _ in range(40):
        n_gt = rng.integers(0, 6)
        gt = rng.uniform(0, 300, (n_gt, 2))
        gt_box = np.concatenate([gt, gt + rng.uniform(20, 120, (n_gt, 2))], 1)
        gt_cls = rng.integers(0, 3, n_gt)
        pb = gt_box + rng.normal(0, 8, gt_box.shape)               # noisy hits
        extra = rng.uniform(0, 300, (rng.integers(0, 5), 2))
        pb = np.concatenate([pb, np.concatenate([extra, extra + 50], 1)])
        pc = np.concatenate([np.where(rng.random(n_gt) < 0.85, gt_cls, (gt_cls + 1) % 3),
                             rng.integers(0, 3, len(extra))])
        recs.append(rec(pb, rng.random(len(pb)), pc, gt_box, gt_cls))
    mine = APData(recs, [0, 1, 2]).ap()
    tp = np.concatenate([match_tp(r) for r in recs])
    conf = np.concatenate([r["conf"] for r in recs])
    pcls = np.concatenate([r["cls"] for r in recs])
    tcls = np.concatenate([r["gt_cls"] for r in recs])
    theirs = ap_per_class(tp, conf, pcls, tcls)[5]
    assert mine.shape == theirs.shape == (3, len(IOUV))
    assert np.allclose(mine, theirs, atol=1e-9), (mine.mean(), theirs.mean())


def test_bootstrap_weights_of_one_equal_the_plain_score():
    r1 = rec([[0, 0, 10, 10]], [0.9], [0], [[0, 0, 10, 10]], [0])
    r2 = rec([[50, 50, 60, 60]], [0.7], [0], [[0, 0, 10, 10]], [0])
    d = APData([r1, r2], [0])
    assert np.allclose(d.ap(), d.ap(np.ones(2)))
    assert np.allclose(d.ap(np.array([2.0, 0.0])), 1.0)          # only the perfect image, twice


def test_hud_errors_name_each_kind_of_mistake():
    names = ["person", "chair", "couch", "dog", "cat"]
    r = rec(boxes=[[0, 0, 100, 100],        # chair on the chair: correct
                   [5, 5, 100, 100],        # duplicate chair: hidden by the HUD de-duplication
                   [200, 0, 300, 100],      # couch on a person: wrong label
                   [400, 400, 450, 450]],   # dog where nothing is: false alarm
            conf=[0.9, 0.6, 0.8, 0.7], cls=[1, 1, 2, 3],
            gt_box=[[0, 0, 100, 100], [200, 0, 300, 100], [600, 600, 700, 700]],   # + a missed cat
            gt_cls=[1, 0, 4])
    e, pairs = hud_errors([r], 0.45, names)
    assert (e["correct"], e["wrong"], e["false"], e["missed"]) == (1, 1, 1, 1)
    assert pairs[("person", "couch")] == 1
    e2, _ = hud_errors([r], 0.85, names)        # strict threshold: only the chair is shown
    assert (e2["correct"], e2["wrong"], e2["false"], e2["missed"]) == (1, 0, 0, 2)


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS  {name}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL  {name}  {e}")
    sys.exit(1 if failed else 0)
