"""
Review and correct training labels: a fast built-in labelling tool (no other app needed).

    python review.py                      # frames nobody has reviewed yet, hardest first
    python review.py --all                # every frame, in recording order (to re-check)
    python review.py --session session_20261223_141500

Every frame opens with the AI's boxes already drawn (pre-labels). Fix what is wrong, then press
Space: the frame is marked as reviewed and the next one opens. Labels are saved as you go.

Rules for good training data:
  * Box EVERY object of a known class in the frame, not only the one that was wrong: an object
    left without a box teaches the AI that it is background.
  * Boxes tight around the visible part of the object.
  * Press B for frames that are useless (very blurred, camera covered): they are left out.

Mouse:  drag on empty space = new box      click = select       drag a corner / edge = resize
        drag inside the selected box = move   right-click = delete   wheel = zoom   Shift+drag = pan
Keys:   Space/Enter  accept frame, next      C or Tab  change class (type to search; new names allowed)
        1-9  recent class                    X/Delete  delete box        Ctrl+Z / U  undo
        Left/Right  previous / next frame    B  skip (bad frame)         R  restore the AI's boxes
        H  hide boxes                        Z  reset zoom              F  fullscreen     Q/Esc  save + quit
"""
from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from dataset import (COLLECT, find_sessions, frame_time, imread, iou, priority,
                     read_classes, read_labels, write_classes, write_labels, xyxy_to_yolo, yolo_to_xyxy)
from render import AMBER, CYAN, DIM_TXT, GREEN, ICE, MUTED, PANEL, WHITE, Fonts, TextLayer

WINDOW = "HUD Vision - training review"
K_LEFT, K_UP, K_RIGHT, K_DOWN = 2424832, 2490368, 2555904, 2621440
K_DELETE, K_HOME, K_END = 3014656, 2359296, 2293760
# distinct, bright box colours (BGR) that stay readable over video
PALETTE = [(255, 212, 70), (0, 178, 255), (120, 255, 170), (255, 120, 220), (90, 230, 255),
           (255, 160, 90), (160, 140, 255), (60, 255, 255), (255, 255, 120), (130, 200, 255),
           (200, 255, 90), (255, 90, 150)]
REASON_TEXT = {"manual": "MARKED BY YOU", "flip": "LABEL FLIPPED", "conflict": "LABEL CONFLICT",
               "overlap": "TWO LABELS, ONE OBJECT", "rejected": "SEEN BUT NOT CONFIDENT",
               "uncertain": "LOW CONFIDENCE", "baseline": "ROUTINE SAMPLE", "import": "IMPORTED"}


def class_colour(c):
    return PALETTE[int(c) % len(PALETTE)]


# ------------------------------------------------------------------ editing model (no UI)
class Editor:
    """Boxes of one image in pixel coordinates: [cls, x1, y1, x2, y2, conf or None]."""

    HANDLES = ("nw", "ne", "sw", "se", "n", "s", "w", "e")

    def __init__(self, boxes, w, h):
        self.w, self.h = w, h
        self.boxes = [list(b) for b in boxes]
        self.sel = None
        self.undo_stack = []
        self.dirty = False
        self.drag = None

    # -------------------------------------------------------------- history
    def snapshot(self):
        self.undo_stack.append(([list(b) for b in self.boxes], self.sel))
        if len(self.undo_stack) > 100:
            self.undo_stack.pop(0)

    def undo(self):
        if not self.undo_stack:
            return False
        self.boxes, self.sel = self.undo_stack.pop()
        self.dirty = True
        return True

    # -------------------------------------------------------------- queries
    def box_at(self, x, y):
        """Index of the smallest box containing the point (the one you most likely mean), or None."""
        best, area = None, None
        for i, (c, x1, y1, x2, y2, _) in enumerate(self.boxes):
            if x1 <= x <= x2 and y1 <= y <= y2:
                a = (x2 - x1) * (y2 - y1)
                if area is None or a < area:
                    best, area = i, a
        return best

    def handle_at(self, x, y, tol):
        """Resize handle of the selected box under the point (tol in image pixels), or None."""
        if self.sel is None:
            return None
        _, x1, y1, x2, y2, _ = self.boxes[self.sel]
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        pts = {"nw": (x1, y1), "ne": (x2, y1), "sw": (x1, y2), "se": (x2, y2),
               "n": (mx, y1), "s": (mx, y2), "w": (x1, my), "e": (x2, my)}
        for name in self.HANDLES:
            px, py = pts[name]
            if abs(x - px) <= tol and abs(y - py) <= tol:
                return name
        # anywhere along an edge also grabs it
        if y1 - tol <= y <= y2 + tol:
            if abs(x - x1) <= tol / 2:
                return "w"
            if abs(x - x2) <= tol / 2:
                return "e"
        if x1 - tol <= x <= x2 + tol:
            if abs(y - y1) <= tol / 2:
                return "n"
            if abs(y - y2) <= tol / 2:
                return "s"
        return None

    # -------------------------------------------------------------- edits
    def _clip(self, x, y):
        return min(max(x, 0.0), float(self.w)), min(max(y, 0.0), float(self.h))

    def press(self, x, y, tol, new_class):
        """Mouse down at an image point: start resizing, moving or drawing."""
        x, y = self._clip(x, y)
        h = self.handle_at(x, y, tol)
        if h is not None:
            self.drag = dict(mode=h, start=(x, y), orig=list(self.boxes[self.sel]), saved=False)
            return
        i = self.box_at(x, y)
        if i is not None:
            self.sel = i
            self.drag = dict(mode="move", start=(x, y), orig=list(self.boxes[i]), saved=False)
            return
        self.sel = None
        self.drag = dict(mode="new", start=(x, y), cur=(x, y), cls=new_class)

    def move(self, x, y):
        d = self.drag
        if d is None:
            return False
        x, y = self._clip(x, y)
        if d["mode"] == "new":
            d["cur"] = (x, y)
            return True
        if not d["saved"]:
            if abs(x - d["start"][0]) + abs(y - d["start"][1]) < 1.5:
                return False                            # a click, not a drag
            self.snapshot()
            d["saved"] = True
        c, x1, y1, x2, y2, _ = d["orig"]
        dx, dy = x - d["start"][0], y - d["start"][1]
        if d["mode"] == "move":
            dx = min(max(dx, -x1), self.w - x2)
            dy = min(max(dy, -y1), self.h - y2)
            x1, x2, y1, y2 = x1 + dx, x2 + dx, y1 + dy, y2 + dy
        else:
            m = d["mode"]
            if "w" in m:
                x1 = x
            if "e" in m:
                x2 = x
            if "n" in m:
                y1 = y
            if "s" in m:
                y2 = y
        self.boxes[self.sel] = [c, x1, y1, x2, y2, None]   # edited: the AI's confidence no longer applies
        self.dirty = True
        return True

    def release(self, min_size=4.0):
        """Mouse up. Returns 'new', 'edit', 'select' or None."""
        d, self.drag = self.drag, None
        if d is None:
            return None
        if d["mode"] == "new":
            (x0, y0), (x1, y1) = d["start"], d["cur"]
            if abs(x1 - x0) < min_size or abs(y1 - y0) < min_size:
                return None
            self.snapshot()
            self.boxes.append([d["cls"], min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1), None])
            self.sel = len(self.boxes) - 1
            self.dirty = True
            return "new"
        if d["saved"]:
            c, x1, y1, x2, y2, cf = self.boxes[self.sel]
            x1, x2 = sorted((x1, x2))
            y1, y2 = sorted((y1, y2))
            if x2 - x1 < 2 or y2 - y1 < 2:             # resized to nothing: put it back
                self.boxes[self.sel] = d["orig"]
                return None
            self.boxes[self.sel] = [c, x1, y1, x2, y2, cf]
            return "edit"
        return "select"

    def delete(self, i=None):
        i = self.sel if i is None else i
        if i is None or not 0 <= i < len(self.boxes):
            return False
        self.snapshot()
        del self.boxes[i]
        self.sel = None
        self.dirty = True
        return True

    def set_class(self, c):
        if self.sel is None:
            return False
        if self.boxes[self.sel][0] != c:
            self.snapshot()
            self.boxes[self.sel][0] = c
            self.boxes[self.sel][5] = None
            self.dirty = True
        return True

    def replace(self, boxes):
        self.snapshot()
        self.boxes = [list(b) for b in boxes]
        self.sel = None
        self.dirty = True

    def rows(self):
        """YOLO rows for saving."""
        out = []
        for c, x1, y1, x2, y2, _ in self.boxes:
            cx, cy, bw, bh = xyxy_to_yolo((x1, y1, x2, y2), self.w, self.h)
            if bw > 0 and bh > 0:
                out.append([int(c), cx, cy, bw, bh])
        return out


# ------------------------------------------------------------------ queue of images
def build_queue(root, sessions=None, include_reviewed=False):
    items = []
    for s in find_sessions(root, sessions):
        review, meta = s.review(), s.meta()
        for p in s.images():
            st = review.get(p.stem, {}).get("status")
            if st in ("done", "skip") and not include_reviewed:
                continue
            m = meta.get(p.stem, {})
            items.append(dict(session=s, image=p, meta=m, t=frame_time(m, p), pri=priority(m)))
    if include_reviewed:
        items.sort(key=lambda it: (it["session"].name, it["image"].name))
    else:
        items.sort(key=lambda it: (it["pri"], it["session"].name, it["image"].name))
    return items


# ------------------------------------------------------------------ the review window
class Reviewer:
    def __init__(self, root, items, canvas_w, canvas_h):
        self.root = Path(root)
        self.items = items
        self.classes = read_classes(self.root)
        if not self.classes:
            raise SystemExit(f"No {self.root / 'classes.txt'}: collect or import frames first.")
        self.W, self.H = canvas_w, canvas_h
        self.k = canvas_h / 1080.0
        self.panel_w = self.S(470)
        self.fonts = Fonts(self.k)
        self.text = TextLayer(self.fonts, self.k)
        self.reviews = {}                               # session name -> review dict (cached)
        self.teachers = {}                              # session name -> teacher pre-labels (cached)
        self.idx = -1
        self.editor = None
        self.img = None
        self.zoom, self.center = 1.0, (0.0, 0.0)
        self.mouse = (0, 0)
        self.panning = None
        self.hide = False
        self.picker = None                              # dict(text, sel) while choosing a class
        self.toast_text, self.toast_until = "", 0.0
        self.recent = self._initial_recent()
        self.new_class = self.recent[0] if self.recent else 0
        self.redraw = True
        self.quit = False
        self.done_count = 0

    def S(self, v):
        return int(round(v * self.k))

    def teacher_of(self, session):
        t = self.teachers.get(session.name)
        if t is None:
            t = self.teachers[session.name] = session.teacher()
        return t

    def _initial_recent(self):
        """The classes these frames contain most often, so 1-9 are the useful ones from the start."""
        cnt = Counter()
        for it in self.items[:400]:
            t = self.teacher_of(it["session"]).get(it["image"].stem)
            for c, *_ in ((t or it["meta"]).get("dets") or []):
                if 0 <= int(c) < len(self.classes):
                    cnt[int(c)] += 1
        rec = [c for c, _ in cnt.most_common(9)]
        if "person" in self.classes and self.classes.index("person") not in rec:
            rec = [self.classes.index("person")] + rec[:8]
        return rec or [0]

    def use_class(self, c):
        if c in self.recent:
            self.recent.remove(c)
        self.recent.insert(0, c)
        del self.recent[9:]

    # -------------------------------------------------------------- loading and saving
    def review_of(self, session):
        r = self.reviews.get(session.name)
        if r is None:
            r = self.reviews[session.name] = session.review()
        return r

    def status(self, it=None):
        it = it or self.items[self.idx]
        return self.review_of(it["session"]).get(it["image"].stem, {}).get("status", "todo")

    def set_status(self, status):
        it = self.items[self.idx]
        r = self.review_of(it["session"])
        r[it["image"].stem] = {"status": status, "t": round(time.time())}
        it["session"].save_review(r)

    def _ai_boxes(self, it, w, h):
        """The AI's boxes for this frame (teacher pre-labels if present, else the live model's)."""
        t = self.teacher_of(it["session"]).get(it["image"].stem)
        dets = (t or it["meta"]).get("dets") or []
        out = []
        for c, cf, cx, cy, bw, bh in dets:
            b = yolo_to_xyxy((cx, cy, bw, bh), w, h)
            out.append([int(c), *b.tolist(), float(cf)])
        return out

    def load(self, i):
        if not self.items:
            return
        i = max(0, min(i, len(self.items) - 1))
        self.save()
        self.idx = i
        it = self.items[i]
        img = imread(it["image"])
        if img is None:
            img = np.zeros((720, 1280, 3), np.uint8)
            self.toast("COULD NOT READ THIS IMAGE")
        self.img = img
        h, w = img.shape[:2]
        rows, problems = read_labels(it["session"].label_path(it["image"]))
        ai = self._ai_boxes(it, w, h)
        boxes = []
        for r in rows:
            b = yolo_to_xyxy(r, w, h)
            cf = None
            for a in ai:                               # unchanged AI box: show its confidence
                if a[0] == int(r[0]) and iou(a[1:5], b) > 0.9:
                    cf = a[5]
                    break
            boxes.append([int(r[0]), *b.tolist(), cf])
        if problems:
            self.toast(f"{len(problems)} BAD LABEL LINES IGNORED")
        self.editor = Editor(boxes, w, h)
        self.zoom, self.center = 1.0, (w / 2, h / 2)
        self.redraw = True

    def save(self):
        if self.editor is None or not self.editor.dirty:
            return
        it = self.items[self.idx]
        it["session"].labels_dir.mkdir(exist_ok=True)
        write_labels(it["session"].label_path(it["image"]), self.editor.rows())
        self.editor.dirty = False
        if self.status() == "todo":
            self.set_status("wip")                      # touched: prelabel must not overwrite it

    def toast(self, text, seconds=1.4):
        self.toast_text, self.toast_until = text, time.time() + seconds
        self.redraw = True

    # -------------------------------------------------------------- view transform
    def area(self):
        return self.W - self.panel_w, self.H

    def view(self):
        aw, ah = self.area()
        h, w = self.img.shape[:2]
        s = min(aw / w, ah / h) * self.zoom
        cx, cy = self.center
        # keep the image on screen when zoomed in
        cx = min(max(cx, aw / (2 * s)), w - aw / (2 * s)) if w * s > aw else w / 2
        cy = min(max(cy, ah / (2 * s)), h - ah / (2 * s)) if h * s > ah else h / 2
        self.center = (cx, cy)
        return s, aw / 2 - cx * s, ah / 2 - cy * s

    def to_img(self, x, y):
        s, ox, oy = self.view()
        return (x - ox) / s, (y - oy) / s

    def to_canvas(self, x, y):
        s, ox, oy = self.view()
        return int(round(x * s + ox)), int(round(y * s + oy))

    def zoom_at(self, x, y, factor):
        ix, iy = self.to_img(x, y)
        new = min(max(self.zoom * factor, 1.0), 16.0)
        if new == self.zoom:
            return
        self.zoom = new
        aw, ah = self.area()
        h, w = self.img.shape[:2]
        s = min(aw / w, ah / h) * self.zoom
        self.center = (ix - (x - aw / 2) / s, iy - (y - ah / 2) / s)   # keep the point under the cursor
        self.redraw = True

    # -------------------------------------------------------------- input
    def on_mouse(self, event, x, y, flags, *_):
        if self.editor is None:
            return
        self.mouse = (x, y)
        aw, _ = self.area()
        in_img = x < aw
        ix, iy = self.to_img(x, y)
        s = self.view()[0]
        tol = self.S(9) / s
        if self.picker is not None:
            return
        if event == cv2.EVENT_MOUSEWHEEL and in_img:
            self.zoom_at(x, y, 1.25 if flags > 0 else 0.8)     # wheel direction = sign of flags
        elif event in (cv2.EVENT_MBUTTONDOWN,) or (event == cv2.EVENT_LBUTTONDOWN and
                                                    flags & cv2.EVENT_FLAG_SHIFTKEY and in_img):
            self.panning = (x, y, self.center)
        elif event == cv2.EVENT_LBUTTONDOWN and in_img:
            self.editor.press(ix, iy, tol, self.new_class)
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.panning is not None:
                x0, y0, (cx, cy) = self.panning
                self.center = (cx - (x - x0) / s, cy - (y - y0) / s)
            elif self.editor.drag is not None:
                self.editor.move(ix, iy)
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_MBUTTONUP):
            if self.panning is not None:
                self.panning = None
            else:
                r = self.editor.release(min_size=self.S(6) / s)
                if r == "new":
                    self.use_class(self.new_class)
        elif event == cv2.EVENT_RBUTTONDOWN and in_img:
            i = self.editor.box_at(ix, iy)
            if i is not None:
                name = self.classes[self.editor.boxes[i][0]]
                self.editor.delete(i)
                self.toast(f"DELETED  ·  {name.upper()}")
        self.redraw = True

    def picker_matches(self):
        q = self.picker["text"].strip().lower()
        if not q:
            order = self.recent + [c for c in range(len(self.classes)) if c not in self.recent]
            return [(c, self.classes[c]) for c in order]
        starts = [(c, n) for c, n in enumerate(self.classes) if n.lower().startswith(q)]
        inside = [(c, n) for c, n in enumerate(self.classes) if q in n.lower() and not n.lower().startswith(q)]
        out = starts + inside
        if not any(n.lower() == q for _, n in out):
            out.append((-1, self.picker["text"].strip()))   # create a new class with this name
        return out

    def choose_class(self, c, name):
        if c == -1:
            name = " ".join(name.lower().split())
            if not name:
                return
            self.classes.append(name)
            write_classes(self.classes, self.root)
            c = len(self.classes) - 1
            self.toast(f"NEW CLASS  ·  {name.upper()}", 2.2)
        if self.editor.sel is not None:
            self.editor.set_class(c)
        else:
            self.new_class = c
        self.use_class(c)

    def on_key(self, k):
        """Handle one key (cv2.waitKeyEx code). Returns False to quit."""
        if k == -1:
            return True
        self.redraw = True
        ch = k & 0xFF if k < 256 else None
        if self.picker is not None:                     # typing a class name
            matches = self.picker_matches()
            if k == 27:
                self.picker = None
            elif k in (13, 10):
                if matches:
                    c, name = matches[min(self.picker["sel"], len(matches) - 1)]
                    self.choose_class(c, name)
                self.picker = None
            elif k in (K_UP, K_DOWN):
                self.picker["sel"] = (self.picker["sel"] + (1 if k == K_DOWN else -1)) % max(len(matches), 1)
            elif k == 8:
                self.picker["text"] = self.picker["text"][:-1]
                self.picker["sel"] = 0
            elif ch is not None and 32 <= ch < 127:
                self.picker["text"] += chr(ch)
                self.picker["sel"] = 0
            return True

        ed = self.editor
        if ch in (ord("q"), 27):
            self.save()
            return False
        if ch in (32, 13):                              # accept and move on
            self.save()
            self.set_status("done")
            self.done_count += 1
            self.next_frame(+1, accepted=True)
        elif ch == ord("b"):
            self.save()
            self.set_status("skip")
            self.toast("SKIPPED  ·  LEFT OUT OF TRAINING")
            self.next_frame(+1)
        elif k in (K_RIGHT,) or ch == ord("d"):
            self.next_frame(+1)
        elif k in (K_LEFT,) or ch == ord("a"):
            self.next_frame(-1)
        elif k == K_HOME:
            self.load(0)
        elif k == K_END:
            self.load(len(self.items) - 1)
        elif ch in (ord("c"), 9):
            self.picker = dict(text="", sel=0)
        elif ch is not None and ord("1") <= ch <= ord("9"):
            n = ch - ord("1")
            if n < len(self.recent):
                self.choose_class(self.recent[n], self.classes[self.recent[n]])
        elif ch == ord("x") or k == K_DELETE or ch == 8:
            if ed.sel is not None:
                name = self.classes[ed.boxes[ed.sel][0]]
                ed.delete()
                self.toast(f"DELETED  ·  {name.upper()}")
        elif ch in (ord("u"), 26):
            if not ed.undo():
                self.toast("NOTHING TO UNDO")
        elif ch == ord("r"):
            h, w = self.img.shape[:2]
            ed.replace(self._ai_boxes(self.items[self.idx], w, h))
            self.toast("AI BOXES RESTORED")
        elif ch == ord("h"):
            self.hide = not self.hide
        elif ch == ord("z"):
            self.zoom = 1.0
        elif ch == ord("f"):
            full = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN,
                                  cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)
        elif k in (K_UP, K_DOWN) and ed.boxes:          # cycle the selection through the boxes
            n = len(ed.boxes)
            ed.sel = 0 if ed.sel is None else (ed.sel + (1 if k == K_DOWN else -1)) % n
        return True

    def next_frame(self, step, accepted=False):
        j = self.idx + step
        if 0 <= j < len(self.items):
            self.load(j)
        elif accepted and j >= len(self.items):
            self.save()
            self.toast("ALL FRAMES IN THIS QUEUE ARE DONE  ·  Q TO QUIT", 4.0)

    # -------------------------------------------------------------- drawing
    def _dashed_line(self, img, p0, p1, colour, dash=8):
        x0, y0 = p0
        x1, y1 = p1
        n = int(max(abs(x1 - x0), abs(y1 - y0)) // dash)
        for i in range(0, n, 2):
            a, b = i / max(n, 1), min((i + 1) / max(n, 1), 1.0)
            cv2.line(img, (int(x0 + (x1 - x0) * a), int(y0 + (y1 - y0) * a)),
                     (int(x0 + (x1 - x0) * b), int(y0 + (y1 - y0) * b)), colour, 1, cv2.LINE_AA)

    def _glass(self, img, x1, y1, x2, y2, alpha=0.78, outline=CYAN):
        x1, y1, x2, y2 = max(int(x1), 0), max(int(y1), 0), min(int(x2), self.W), min(int(y2), self.H)
        if x2 <= x1 or y2 <= y1:
            return
        roi = img[y1:y2, x1:x2]
        cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, PANEL), alpha, 0, dst=roi)
        if outline is not None:
            cv2.rectangle(img, (x1, y1), (x2 - 1, y2 - 1), tuple(int(c * 0.55) for c in outline), 1, cv2.LINE_AA)

    def render(self):
        S, W, H = self.S, self.W, self.H
        out = np.zeros((H, W, 3), np.uint8)
        out[:] = (14, 8, 3)
        if self.editor is None:
            self.text.add(W // 2, H // 2, "NOTHING TO REVIEW", 30, ICE, anchor="mm", track=3)
            self.text.add(W // 2, H // 2 + S(44), "Collect frames first:  python hud.py --source phone --collect",
                          16, MUTED, "SemiBold", "mm")
            return self.text.flush(out)
        aw, ah = self.area()
        s, ox, oy = self.view()
        if self.zoom == 1.0 and s < 1:                  # whole image, downscaled: area filter is sharpest
            h, w = self.img.shape[:2]
            tw, th = max(1, int(round(w * s))), max(1, int(round(h * s)))
            small = cv2.resize(self.img, (tw, th), interpolation=cv2.INTER_AREA)
            x0, y0 = max(0, int(round(ox))), max(0, int(round(oy)))
            th, tw = min(th, ah - y0), min(tw, aw - x0)
            out[y0:y0 + th, x0:x0 + tw] = small[:th, :tw]
        else:
            M = np.float32([[s, 0, ox], [0, s, oy]])
            out[:, :aw] = cv2.warpAffine(self.img, M, (aw, ah), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=(14, 8, 3))
        ed = self.editor
        img_area = out[:, :aw]                          # boxes and their labels stay off the panel
        mx, my = self.mouse
        hover = None
        if mx < aw and ed.drag is None:
            ix, iy = self.to_img(mx, my)
            hover = ed.box_at(ix, iy)

        if not self.hide:
            for i, (c, x1, y1, x2, y2, cf) in enumerate(ed.boxes):
                if i == ed.sel:
                    continue
                self._draw_box(img_area, i, c, x1, y1, x2, y2, cf, selected=False, hover=(i == hover))
            if ed.sel is not None and ed.sel < len(ed.boxes):
                c, x1, y1, x2, y2, cf = ed.boxes[ed.sel]
                self._draw_box(img_area, ed.sel, c, x1, y1, x2, y2, cf, selected=True, hover=False)
        d = ed.drag
        if d is not None and d["mode"] == "new":
            (x0, y0), (x1, y1) = d["start"], d["cur"]
            p0, p1 = self.to_canvas(min(x0, x1), min(y0, y1)), self.to_canvas(max(x0, x1), max(y0, y1))
            col = class_colour(d["cls"])
            cv2.rectangle(img_area, p0, p1, col, S(2), cv2.LINE_AA)
            self.text.add(p0[0], p0[1] - S(6), self.classes[d["cls"]].upper(), 15, col, "SemiBold",
                          "lb", track=1, stroke=2)
        if mx < aw and self.picker is None and self.panning is None:   # crosshair for precise boxes
            self._dashed_line(img_area, (0, my), (aw, my), (150, 130, 90))
            self._dashed_line(img_area, (mx, 0), (mx, ah), (150, 130, 90))
        self.text.flush(img_area)
        self._draw_panel(out)
        self.text.flush(out)
        if self.picker is not None:                     # overlays last: nothing draws over them
            self._draw_picker(out)
            self.text.flush(out)
        if time.time() < self.toast_until:
            tw = int(self.text.width(self.toast_text, 17, "SemiBold", 3)) + S(60)
            x1, y1 = aw // 2 - tw // 2, H - S(110)
            self._glass(out, x1, y1, x1 + tw, y1 + S(46), 0.85)
            self.text.add(aw // 2, y1 + S(23), self.toast_text, 17, ICE, "SemiBold", "mm", track=3)
            self.text.flush(out)
        return out

    def _draw_box(self, out, i, c, x1, y1, x2, y2, cf, selected, hover):
        S = self.S
        col = class_colour(c)
        p1, p2 = self.to_canvas(x1, y1), self.to_canvas(x2, y2)
        thick = S(3) if selected else S(2) if hover else max(1, S(1.6))
        if selected:
            roi_x1, roi_y1 = max(p1[0], 0), max(p1[1], 0)
            roi_x2, roi_y2 = min(p2[0], out.shape[1]), min(p2[1], out.shape[0])
            if roi_x2 > roi_x1 and roi_y2 > roi_y1:
                roi = out[roi_y1:roi_y2, roi_x1:roi_x2]
                cv2.addWeighted(roi, 0.82, np.full_like(roi, col), 0.18, 0, dst=roi)
        cv2.rectangle(out, p1, p2, col, thick, cv2.LINE_AA)
        if selected:
            mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
            r = S(5)
            for hx, hy in ((p1[0], p1[1]), (p2[0], p1[1]), (p1[0], p2[1]), (p2[0], p2[1]),
                           (mx, p1[1]), (mx, p2[1]), (p1[0], my), (p2[0], my)):
                cv2.rectangle(out, (hx - r, hy - r), (hx + r, hy + r), WHITE, -1)
                cv2.rectangle(out, (hx - r, hy - r), (hx + r, hy + r), col, 1)
        label = self.classes[c].upper() if c < len(self.classes) else f"#{c}"
        doubt = cf is not None and cf < 0.5
        tag = f"{label}  {cf:.2f}" if cf is not None else label
        y = p1[1] - S(5) if p1[1] > S(26) else p1[1] + S(20)
        self.text.add(p1[0] + S(2), y, tag, 15, AMBER if doubt else col, "SemiBold", "lb", track=1, stroke=2)
        if doubt:                                       # the AI was unsure: worth a second look
            self.text.add(p2[0] - S(4), p1[1] + S(4), "CHECK", 12, AMBER, "SemiBold", "rt", track=2, stroke=2)

    def _draw_panel(self, out):
        S, W, H = self.S, self.W, self.H
        x0 = W - self.panel_w
        self._glass(out, x0, 0, W, H, 0.92, outline=None)
        cv2.line(out, (x0, 0), (x0, H), tuple(int(c * 0.6) for c in CYAN), 1, cv2.LINE_AA)
        x, xr = x0 + S(28), W - S(28)
        it = self.items[self.idx]
        ed = self.editor
        y = S(38)
        self.text.add(x, y, "TRAINING REVIEW", 22, CYAN, "SemiBold", "la", track=4)
        y += S(40)
        self.text.add(x, y, f"FRAME {self.idx + 1} / {len(self.items)}", 15, ICE, "SemiBold", "la", track=2)
        st = self.status()
        chip = {"done": ("REVIEWED", GREEN), "skip": ("SKIPPED", AMBER), "wip": ("EDITED", CYAN),
                "todo": ("TO DO", MUTED)}[st if st in ("done", "skip", "wip") else "todo"]
        self.text.add(xr, y, chip[0], 15, chip[1], "SemiBold", "ra", track=2)
        y += S(26)
        self.text.add(x, y, f"{it['session'].name}  ·  {it['image'].name}", 12, DIM_TXT, "SemiBold", "la", track=1)
        y += S(22)
        frac = (self.idx + 1) / max(len(self.items), 1)
        cv2.rectangle(out, (x, y), (xr, y + S(4)), (60, 40, 20), -1)
        cv2.rectangle(out, (x, y), (x + int((xr - x) * frac), y + S(4)), CYAN, -1)
        y += S(30)

        reasons = it["meta"].get("reasons") or []
        if reasons:
            self.text.add(x, y, "WHY THIS FRAME WAS SAVED", 12, MUTED, "SemiBold", "la", track=2)
            y += S(22)
            for r in reasons[:3]:
                kind, _, detail = r.partition(":")
                self.text.add(x, y, REASON_TEXT.get(kind, kind.upper()), 14,
                              AMBER if kind in ("manual", "flip", "conflict", "overlap") else ICE,
                              "SemiBold", "la", track=1)
                if detail:
                    self.text.add(xr, y, detail.upper()[:30], 13, MUTED, "SemiBold", "ra", track=1)
                y += S(22)
            y += S(10)

        self.text.add(x, y, f"BOXES  ·  {len(ed.boxes)}", 12, MUTED, "SemiBold", "la", track=2)
        y += S(24)
        max_rows = 12
        start = 0 if ed.sel is None or ed.sel < max_rows else ed.sel - max_rows + 1
        for i, (c, x1, y1, x2, y2, cf) in list(enumerate(ed.boxes))[start:start + max_rows]:
            sel = i == ed.sel
            if sel:
                self._glass(out, x - S(10), y - S(4), xr + S(10), y + S(22), 0.6, outline=CYAN)
            cv2.rectangle(out, (x, y + S(4)), (x + S(10), y + S(14)), class_colour(c), -1)
            self.text.add(x + S(22), y, self.classes[c].upper() if c < len(self.classes) else f"#{c}", 15,
                          WHITE if sel else ICE, "SemiBold", "la", track=1)
            if cf is not None:
                self.text.add(xr, y, f"AI {cf:.2f}", 13, AMBER if cf < 0.5 else MUTED, "SemiBold", "ra", track=1)
            y += S(27)
        if len(ed.boxes) > max_rows:
            self.text.add(x, y, f"+ {len(ed.boxes) - max_rows} MORE  ·  UP / DOWN TO CYCLE", 12, DIM_TXT,
                          "SemiBold", "la", track=1)
            y += S(22)
        if not ed.boxes:
            self.text.add(x, y, "NO OBJECTS  ·  DRAG ON THE IMAGE TO ADD ONE", 13, DIM_TXT, "SemiBold", "la", track=1)
            y += S(22)

        y = max(y + S(18), H - S(420))
        self.text.add(x, y, "NEW BOX CLASS", 12, MUTED, "SemiBold", "la", track=2)
        self.text.add(xr, y, self.classes[self.new_class].upper(), 15, class_colour(self.new_class), "SemiBold",
                      "ra", track=1)
        y += S(28)
        self.text.add(x, y, "RECENT", 12, MUTED, "SemiBold", "la", track=2)
        y += S(22)
        for n, c in enumerate(self.recent[:9]):
            col, row = n % 3, n // 3
            cx = x + col * ((xr - x) // 3)
            self.text.add(cx, y + row * S(22), f"{n + 1}  {self.classes[c].upper()[:12]}", 13,
                          ICE if c == self.new_class else MUTED, "SemiBold", "la", track=1)
        y += S(22) * ((min(len(self.recent), 9) + 2) // 3) + S(16)

        keys = [("SPACE", "ACCEPT  ·  NEXT"), ("DRAG", "NEW BOX  ·  RESIZE  ·  MOVE"),
                ("C / TAB", "CHANGE CLASS"), ("X / RIGHT-CLICK", "DELETE BOX"),
                ("CTRL+Z", "UNDO"), ("LEFT / RIGHT", "PREVIOUS / NEXT"), ("B", "SKIP BAD FRAME"),
                ("R", "RESTORE AI BOXES"), ("WHEEL", "ZOOM  ·  SHIFT+DRAG PAN"), ("Q", "SAVE AND QUIT")]
        for kname, what in keys:
            if y > H - S(30):
                break
            self.text.add(x, y, kname, 12, CYAN, "SemiBold", "la", track=1)
            self.text.add(x + S(150), y, what, 12, MUTED, "SemiBold", "la", track=1)
            y += S(21)

    def _draw_picker(self, out):
        S = self.S
        aw, ah = self.area()
        w, h = S(560), S(520)
        x1, y1 = aw // 2 - w // 2, ah // 2 - h // 2
        self._glass(out, x1, y1, x1 + w, y1 + h, 0.94)
        x = x1 + S(26)
        target = "SELECTED BOX" if self.editor.sel is not None else "NEW BOXES"
        self.text.add(x, y1 + S(24), f"CLASS FOR {target}", 13, MUTED, "SemiBold", "la", track=2)
        q = self.picker["text"]
        caret = "_" if int(time.time() * 2) % 2 == 0 else " "
        self.text.add(x, y1 + S(52), (q or "") + caret, 24, ICE, "SemiBold", "la", track=1)
        if not q:
            self.text.add(x1 + w - S(26), y1 + S(60), "TYPE TO SEARCH", 12, DIM_TXT, "SemiBold", "ra", track=2)
        cv2.line(out, (x, y1 + S(92)), (x1 + w - S(26), y1 + S(92)), tuple(int(c * 0.6) for c in CYAN), 1)
        matches = self.picker_matches()
        sel = min(self.picker["sel"], max(len(matches) - 1, 0))
        rows = 12
        start = max(0, sel - rows + 1)
        y = y1 + S(106)
        for i, (c, name) in list(enumerate(matches))[start:start + rows]:
            if i == sel:
                self._glass(out, x - S(10), y - S(3), x1 + w - S(16), y + S(26), 0.5, outline=CYAN)
            if c == -1:
                self.text.add(x, y, f"+ NEW CLASS  \"{name.upper()}\"", 15, GREEN, "SemiBold", "la", track=1)
            else:
                cv2.rectangle(out, (x, y + S(5)), (x + S(10), y + S(15)), class_colour(c), -1)
                self.text.add(x + S(22), y, name.upper(), 15, WHITE if i == sel else ICE, "SemiBold", "la", track=1)
                if c in self.recent[:9]:
                    self.text.add(x1 + w - S(30), y, str(self.recent.index(c) + 1), 13, DIM_TXT, "SemiBold", "ra")
            y += S(30)
        self.text.add(x, y1 + h - S(30), "UP / DOWN  ·  ENTER CHOOSE  ·  ESC CANCEL", 12, MUTED, "SemiBold", "la",
                      track=2)

    # -------------------------------------------------------------- main loop
    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, self.W, self.H)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        self.load(0)
        shown, last_blink = False, 0.0
        try:
            while True:
                now = time.time()
                if self.picker is not None and now - last_blink > 0.5:   # caret blink
                    last_blink, self.redraw = now, True
                if self.toast_until and now > self.toast_until and now - self.toast_until < 0.2:
                    self.redraw = True
                if self.redraw:
                    self.redraw = False
                    cv2.imshow(WINDOW, self.render())
                    shown = True
                k = cv2.waitKeyEx(15)
                if not self.on_key(k):
                    break
                if shown and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    self.save()
                    break
        finally:
            self.save()
            cv2.destroyAllWindows()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Review and correct HUD Vision training labels.")
    ap.add_argument("--root", default=str(COLLECT), help="collected sessions folder (default data/collect)")
    ap.add_argument("--all", action="store_true", help="every frame in recording order, reviewed ones too")
    ap.add_argument("--session", nargs="*", help="only these session folder names")
    ap.add_argument("--size", default="auto", help="window size, e.g. 1600x900; auto = 92%% of the screen")
    args = ap.parse_args(argv)

    from hud import make_dpi_aware, screen_size
    make_dpi_aware()
    if args.size == "auto":
        sw, sh = screen_size() or (1920, 1080)
        W, H = int(sw * 0.92), int(sh * 0.88)
    else:
        W, H = (int(v) for v in args.size.lower().split("x"))
    root = Path(args.root)
    items = build_queue(root, args.session, include_reviewed=args.all)
    if not items:
        total = sum(len(s.images()) for s in find_sessions(root, args.session))
        if total:
            print(f"All {total} frames are reviewed. Re-check them with  python review.py --all, "
                  f"or build the dataset:  python dataset.py build")
        else:
            print("No frames yet. Collect some:  python hud.py --source phone --collect")
        return
    print(f"[review] {len(items)} frames to review. Space = accept, C = change class, Q = save and quit.")
    rv = Reviewer(root, items, W, H)
    rv.run()
    print(f"[review] accepted {rv.done_count} frames this time. Progress:  python dataset.py stats")


if __name__ == "__main__":
    main()
