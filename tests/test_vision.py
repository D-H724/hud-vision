"""
Behaviour tests for the perception layer (no camera, no model needed).
Run:  python -m pytest tests      or      python tests/test_vision.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision import (CAUTION, HIGH, LOW, TrackManager, alerts_for, focal_from_hfov,  # noqa: E402
                    optical_range, threat_level)

NAMES = {0: "person", 15: "cat", 16: "dog", 56: "chair", 2: "car"}
FW, FH = 1280, 720
FOCAL = focal_from_hfov(FW, 70)
DT = 1 / 30


def run(frames, tm=None, t0=100.0):
    """frames: list of detection lists; returns (TrackManager, visible after the last frame)."""
    tm = tm or TrackManager(NAMES, FOCAL)
    vis = []
    for i, dets in enumerate(frames):
        vis = tm.update(t0 + i * DT, dets, FW, FH)
    return tm, vis


PERSON_BOX = (500, 150, 700, 650)          # fully visible standing person


def test_single_frame_phantom_is_not_shown():
    _, vis = run([[(1, 0, 0.9, PERSON_BOX)]])
    assert vis == []


def test_confirmed_after_consistent_detections():
    _, vis = run([[(1, 0, 0.8, PERSON_BOX)]] * 4)
    assert len(vis) == 1 and vis[0].label == "person"


def test_low_confidence_track_never_shown():
    _, vis = run([[(1, 0, 0.30, PERSON_BOX)]] * 30)
    assert vis == []


def test_one_wrong_frame_does_not_flip_the_label():
    frames = [[(1, 0, 0.8, PERSON_BOX)]] * 10 + [[(1, 15, 0.7, PERSON_BOX)]] + [[(1, 0, 0.8, PERSON_BOX)]]
    _, vis = run(frames)
    assert vis[0].label == "person"


def test_label_switches_on_sustained_evidence():
    frames = [[(1, 0, 0.6, PERSON_BOX)]] * 5 + [[(1, 56, 0.9, PERSON_BOX)]] * 15
    _, vis = run(frames)
    assert vis[0].label == "chair"


def test_same_region_two_labels_shows_one_object():
    # the top of a head reported both as "person" and as "cat" on (almost) the same box
    head_p, head_c = (730, 620, 1080, 719), (726, 622, 1078, 720)
    frames = [[(1, 0, 0.75, head_p), (2, 15, 0.55, head_c)]] * 10
    _, vis = run(frames)
    assert [t.label for t in vis] == ["person"]


def test_cat_held_by_person_is_kept():
    cat = (560, 380, 640, 450)             # small box inside the person box -> low IoU
    frames = [[(1, 0, 0.85, PERSON_BOX), (2, 15, 0.8, cat)]] * 6
    _, vis = run(frames)
    assert sorted(t.label for t in vis) == ["cat", "person"]


def test_lost_track_fades_then_disappears():
    tm, vis = run([[(1, 0, 0.8, PERSON_BOX)]] * 15)
    assert vis and vis[0].alpha == 1.0
    t = 100 + 14 * DT
    vis = tm.update(t + 0.2, [], FW, FH)
    assert vis and 0 < vis[0].alpha < 1          # coasting, fading
    vis = tm.update(t + 0.6, [], FW, FH)
    assert vis == []                             # hidden after the coast window
    tm.update(t + 3.0, [], FW, FH)
    assert 1 not in tm.tracks                    # state dropped after keep window


def test_recovered_track_reappears_without_reconfirming():
    tm, _ = run([[(1, 0, 0.8, PERSON_BOX)]] * 15)
    t = 100 + 14 * DT
    assert tm.update(t + 0.8, [], FW, FH) == []  # gone for 0.8 s: hidden
    tm.update(t + 0.8 + DT, [(1, 0, 0.8, PERSON_BOX)], FW, FH)
    vis = tm.update(t + 0.8 + 2 * DT, [(1, 0, 0.8, PERSON_BOX)], FW, FH)
    assert len(vis) == 1 and tm.tracks[1].hits > 15   # same ID: no re-confirmation needed


def test_optical_range_person_full_height():
    d, mode, upper = optical_range("person", (500, 150, 700, 650), FW, FH, FOCAL)
    assert mode == "h" and not upper
    assert abs(d - FOCAL * 1.70 / 500) < 1e-6


def test_optical_range_uses_width_when_cut_at_bottom():
    # seated at a desk: body cut off by the bottom edge -> width is the only usable size
    d, mode, upper = optical_range("person", (400, 200, 800, 720), FW, FH, FOCAL)
    assert mode == "w" and not upper
    assert abs(d - FOCAL * 0.50 / 400) < 1e-6


def test_optical_range_fully_truncated_is_an_upper_bound():
    d, mode, upper = optical_range("person", (0, 0, 1280, 720), FW, FH, FOCAL)
    assert upper and mode == "u"


def test_unknown_size_class_has_no_range():
    assert optical_range("tie", (10, 10, 50, 90), FW, FH, FOCAL)[0] is None


def test_approaching_person_raises_closing_speed_and_alert():
    tm = TrackManager(NAMES, FOCAL)
    vis = []
    # person walks from ~4 m to ~1.5 m at ~2 m/s: box height grows accordingly
    for i in range(45):
        t = 100 + i * DT
        dist = 4.0 - 2.0 * (i * DT)
        h, w = FOCAL * 1.70 / dist, FOCAL * 0.50 / dist
        cx, cy = 3000, 3000
        box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
        vis = tm.update(t, [(1, 0, 0.85, box)], 6000, 6000)   # huge frame: never truncated
    tr = vis[0]
    assert 1.4 < tr.closing_display < 2.6, tr.closing_display
    assert tr.ttc is not None and tr.ttc < 2.5
    assert tr.level == HIGH
    alerts = alerts_for(vis)
    assert alerts and alerts[0][0] == HIGH


def test_stationary_person_nearby_is_not_high():
    _, vis = run([[(1, 0, 0.85, PERSON_BOX)]] * 40)
    t = vis[0]
    assert abs(t.closing_display) < 1e-9
    assert t.level in (LOW, CAUTION)


def test_proximity_alert_inside_one_metre():
    # very close person: cut off top and bottom, so width gives the range (0.8 m)
    bw = FOCAL * 0.50 / 0.8
    _, vis = run([[(1, 0, 0.9, (300, 0, 300 + bw, FH))]] * 6)
    assert abs(vis[0].dist - 0.8) < 0.01 and vis[0].dist_mode == "w"
    alerts = alerts_for(vis, proximity_m=1.0)
    assert alerts[0][:2] == (HIGH, "PROXIMITY WARNING")


def test_label_change_does_not_fake_an_approach():
    # same box, label flips person -> chair: assumed size changes, range jumps 1.7/0.9 x
    frames = [[(1, 0, 0.6, PERSON_BOX)]] * 20 + [[(1, 56, 0.95, PERSON_BOX)]] * 12
    _, vis = run(frames)
    assert vis[0].label == "chair"
    assert vis[0].closing_display == 0.0


def test_upper_bound_range_is_marked_in_alerts():
    _, vis = run([[(1, 0, 0.9, (0, 0, FW, FH))]] * 6)
    assert vis[0].dist_upper and vis[0].range_text.startswith("< ")
    alerts = alerts_for(vis, proximity_m=1.0)
    assert "< " in alerts[0][2]


def test_threat_level_bands():
    assert threat_level(10) == LOW and threat_level(50) == CAUTION and threat_level(80) == HIGH


def test_primary_lock_has_hysteresis():
    a, b = (100, 150, 300, 650), (800, 150, 1000, 650)
    tm, vis = run([[(1, 0, 0.9, a), (2, 0, 0.88, b)]] * 15)
    first = tm.primary_id
    assert first is not None
    other = 2 if first == 1 else 1
    # make the other one marginally closer (more threatening): the lock must not jump
    boxes = {first: (a if first == 1 else b), other: (800, 140, 1000, 660) if other == 2 else (100, 140, 300, 660)}
    tm, vis = run([[(1, 0, 0.9, boxes[1]), (2, 0, 0.9, boxes[2])]] * 10, tm=tm, t0=100 + 15 * DT)
    assert tm.primary_id == first
    # a clearly bigger threat (much closer) does take the lock
    near = (700, 0, 1100, 719) if other == 2 else (50, 0, 450, 719)
    boxes[other] = near
    tm, vis = run([[(1, 0, 0.9, boxes[1]), (2, 0, 0.9, boxes[2])]] * 10, tm=tm, t0=100 + 25 * DT)
    assert tm.primary_id == other


def test_objects_never_become_primary():
    tm, vis = run([[(1, 56, 0.9, (100, 300, 300, 600))]] * 6)
    assert vis and tm.primary_id is None and tm.primary(vis) is None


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
