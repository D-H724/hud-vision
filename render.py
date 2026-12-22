"""
Full-HD helmet HUD renderer.

Layers, composited every frame:
  1. camera image, scaled to the display, with a visor tint + vignette (precomputed mask)
  2. translucent dark glass panels (blended into the image) behind every block of text
  3. an additive "light" layer for all lines/reticles, plus a bloom glow from that layer
  4. TrueType text, drawn last so it stays sharp. Each string is rasterised once with Pillow
     into a cached coverage mask and then alpha-composited with numpy (fast at 1080p).

Everything is laid out on a 1920x1080 design grid and scaled to the actual display size.
Information cards are placed so they never cover the HUD panels or each other.
"""
from __future__ import annotations

import math
import os
import time
from collections import OrderedDict

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vision import OBJECT, LOW, CAUTION, HIGH

# ------------------------------------------------------------------ palette (BGR)
CYAN = (255, 212, 70)       # primary HUD light
ICE = (255, 242, 214)       # bright readouts
WHITE = (248, 248, 248)
MUTED = (196, 172, 128)     # secondary labels
DIM_TXT = (160, 140, 110)   # tertiary text
AMBER = (0, 178, 255)
RED = (70, 70, 255)
GREEN = (170, 255, 120)
PANEL = (34, 18, 4)         # deep navy glass
LEVEL_COLOUR = {LOW: CYAN, CAUTION: AMBER, HIGH: RED}
LEVEL_PANEL = {LOW: PANEL, CAUTION: (0, 34, 62), HIGH: (14, 10, 64)}

FONT_CANDIDATES = [
    "C:/Windows/Fonts/bahnschrift.ttf",                       # Windows 10/11 (DIN-style)
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed.ttf",
    "/usr/share/fonts/TTF/DejaVuSansCondensed.ttf",
    "/Library/Fonts/Arial Unicode.ttf",
]


def sc(colour, a):
    """Scale a BGR colour by opacity (valid on the additive light layer)."""
    return tuple(int(c * a) for c in colour)


def ease_out(k):
    k = min(max(k, 0.0), 1.0)
    return 1 - (1 - k) ** 3


def plural(n, word):
    return f"{n} {word}" if n == 1 else f"{n} {word}S"


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0


# ------------------------------------------------------------------ text
class Fonts:
    def __init__(self, scale):
        self.scale = scale
        self.path = next((p for p in FONT_CANDIDATES if os.path.exists(p)), None)
        self.cache = {}

    def get(self, size, weight="SemiBold Condensed"):
        key = (size, weight)
        f = self.cache.get(key)
        if f is None:
            px = max(9, int(round(size * self.scale)))
            if self.path:
                f = ImageFont.truetype(self.path, px)
                try:
                    f.set_variation_by_name(weight)
                except Exception:
                    pass          # font without named weights: use its default
            else:
                f = ImageFont.load_default(px)
            self.cache[key] = f
        return f


class TextLayer:
    """
    Queues text for a frame and composites it in one pass.
    Each distinct (string, size, weight, letter-spacing, outline) is rasterised once into a
    coverage mask and cached; colour and opacity are applied when compositing.
    Anchors: first letter l/m/r (horizontal), second a/t/m/s/b (ascender, cap-top, cap-middle,
    baseline, bottom).
    """

    def __init__(self, fonts, scale, max_cache=1200):
        self.fonts, self.scale = fonts, scale
        self.ops = []
        self.cache = OrderedDict()          # coverage masks
        self.ccache = OrderedDict()         # colourised (inverse-alpha, premultiplied colour) pairs
        self.max_cache = max_cache
        self.metrics = {}

    def _metrics(self, size, weight):
        key = (size, weight)
        m = self.metrics.get(key)
        if m is None:
            f = self.fonts.get(size, weight)
            asc, desc = f.getmetrics()
            cap_top = f.getbbox("H", anchor="la")[1]
            m = self.metrics[key] = (asc, desc, cap_top)
        return m

    def _sprite(self, s, size, weight, track, stroke):
        key = (s, size, weight, track, stroke)
        sp = self.cache.get(key)
        if sp is not None:
            self.cache.move_to_end(key)
            return sp
        f = self.fonts.get(size, weight)
        asc, desc, _ = self._metrics(size, weight)
        sw = int(round(stroke * self.scale))
        gap = track * self.scale
        if track:
            adv = sum(f.getlength(ch) for ch in s) + gap * max(len(s) - 1, 0)
        else:
            adv = f.getlength(s)
        pad = sw + 3
        W, H = int(math.ceil(adv)) + 2 * pad + 2, asc + desc + 2 * pad
        fill = Image.new("L", (W, H), 0)
        df = ImageDraw.Draw(fill)
        outl = Image.new("L", (W, H), 0) if sw else None
        do = ImageDraw.Draw(outl) if sw else None
        pieces = []
        if track:
            x = pad
            for ch in s:
                pieces.append((x, ch))
                x += f.getlength(ch) + gap
        else:
            pieces.append((pad, s))
        for x, txt in pieces:
            df.text((x, pad), txt, font=f, fill=255, anchor="la")
            if do is not None:
                do.text((x, pad), txt, font=f, fill=255, anchor="la", stroke_width=sw, stroke_fill=255)
        fm = np.asarray(fill, np.float32) / 255.0
        om = np.asarray(outl, np.float32) / 255.0 if outl is not None else None
        sp = (fm, om, adv, pad)
        self.cache[key] = sp
        if len(self.cache) > self.max_cache:
            self.cache.popitem(last=False)
        return sp

    def _coloured(self, key, col, alpha):
        aq = max(1, int(round(alpha * 32)))           # opacity quantised for caching
        ck = (key, col, aq)
        c = self.ccache.get(ck)
        if c is not None:
            self.ccache.move_to_end(ck)
            return c
        fm, om, adv, pad = self._sprite(*key)
        a = aq / 32.0
        f = fm * a
        inv = 1.0 - f
        if om is not None:                            # dark outline for text over video
            inv = inv * (1.0 - 0.85 * a * om)
        inv3 = np.repeat((inv * 255 + 0.5).astype(np.uint8)[..., None], 3, axis=2)
        pre = (f[..., None] * np.array(col, np.float32) + 0.5).astype(np.uint8)
        c = (inv3, pre, adv, pad)
        self.ccache[ck] = c
        if len(self.ccache) > self.max_cache:
            self.ccache.popitem(last=False)
        return c

    def width(self, s, size, weight="SemiBold Condensed", track=0):
        return self._sprite(s, size, weight, track, 0)[2]

    def add(self, x, y, s, size, colour, weight="SemiBold Condensed", anchor="la",
            track=0, stroke=0, alpha=1.0):
        if alpha > 0.02 and s:
            self.ops.append((x, y, s, size, colour, weight, anchor, track, stroke, min(alpha, 1.0)))

    def flush(self, img):
        Hh, Ww = img.shape[:2]
        for x, y, s, size, col, weight, anchor, track, stroke, alpha in self.ops:
            inv3, pre, adv, pad = self._coloured((s, size, weight, track, stroke), col, alpha)
            asc, desc, cap = self._metrics(size, weight)
            h, v = anchor[0], anchor[1]
            xl = x - (adv / 2 if h == "m" else adv if h == "r" else 0)
            ya = {"a": y, "t": y - cap, "m": y - (cap + asc) / 2, "s": y - asc,
                  "b": y - asc - desc, "d": y - asc - desc}[v]
            x0, y0 = int(round(xl)) - pad, int(round(ya)) - pad
            sh, sw = inv3.shape[:2]
            X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + sw, Ww), min(y0 + sh, Hh)
            if X1 <= X0 or Y1 <= Y0:
                continue
            sy, sx = slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)
            roi = img[Y0:Y1, X0:X1]
            img[Y0:Y1, X0:X1] = cv2.add(cv2.multiply(roi, inv3[sy, sx], scale=1 / 255.0), pre[sy, sx])
        self.ops.clear()
        return img


# ------------------------------------------------------------------ renderer
class HUDRenderer:
    def __init__(self, disp_w, disp_h, cam_w, cam_h, system_info):
        self.W, self.H = disp_w, disp_h
        self.u = disp_h / 1080.0
        # Similar aspect ratios (e.g. 16:9 camera on a 16:10 screen): fill the visor, trimming a
        # thin edge. Very different ones (portrait video): letterbox so nothing is hidden.
        cover = abs((disp_w / disp_h) / (cam_w / cam_h) - 1.0) <= 0.15
        fit = (max if cover else min)(disp_w / cam_w, disp_h / cam_h)
        if cover:
            # only the visible part of the camera image is scaled, straight to the display size
            cw, ch = min(cam_w, int(round(disp_w / fit))), min(cam_h, int(round(disp_h / fit)))
            self.crop = ((cam_w - cw) // 2, (cam_h - ch) // 2, cw, ch)
            self.fx, self.fy = disp_w / cw, disp_h / ch
            self.ox, self.oy = -self.crop[0] * self.fx, -self.crop[1] * self.fy
            self.dst = (0, 0, disp_w, disp_h)
        else:
            sw, sh = int(round(cam_w * fit)), int(round(cam_h * fit))
            self.crop = (0, 0, cam_w, cam_h)
            self.fx, self.fy = sw / cam_w, sh / cam_h
            self.ox, self.oy = (disp_w - sw) // 2, (disp_h - sh) // 2
            self.dst = (self.ox, self.oy, sw, sh)
        # full-size work buffers, reused every frame: a fresh 7 MB image costs ~2.5 ms in page faults
        self.base = np.zeros((disp_h, disp_w, 3), np.uint8)
        self.layer = np.empty_like(self.base)
        self.glow = np.empty_like(self.base)
        self.half = np.empty((disp_h // 2, disp_w // 2, 3), np.uint8)
        self.quarter = np.empty((disp_h // 4, disp_w // 4, 3), np.uint8)
        self.info = system_info
        self.fonts = Fonts(self.u)
        self.text = TextLayer(self.fonts, self.u)
        self.start = time.time()
        self.visor = self._visor_mask()
        self.static = self._static_layer()
        self.edge_red = self._edge_glow(RED)
        self.edge_amber = self._edge_glow(AMBER)
        self._mask_cache = {}
        self.lock_id, self.lock_t = None, 0.0
        self.hint_until = self.start + 8.0
        self.toast_text, self.toast_until = "", 0.0
        self.keepout = []

    def S(self, v):
        return int(round(v * self.u))

    def to_disp(self, box):
        x1, y1, x2, y2 = box
        fx, fy, ox, oy = self.fx, self.fy, self.ox, self.oy
        return int(x1 * fx + ox), int(y1 * fy + oy), int(x2 * fx + ox), int(y2 * fy + oy)

    def show_hints(self, seconds=8.0):
        self.hint_until = time.time() + seconds

    def toast(self, text, seconds=1.6):
        self.toast_text, self.toast_until = text, time.time() + seconds

    # -------------------------------------------------------------- precomputed layers
    def _visor_mask(self):
        W, H = self.W, self.H
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2) / math.sqrt(2)
        vig = 0.93 - 0.40 * np.clip(r, 0, 1) ** 2.4
        # darker visor rim at the top and bottom, where the telemetry text sits
        top = np.clip(y / (H * 0.17), 0, 1)
        bottom = np.clip((H - y) / (H * 0.10), 0, 1)
        vig = vig * (0.50 + 0.50 * top ** 1.5) * (0.65 + 0.35 * bottom ** 1.5)
        tint = np.array([1.0, 0.96, 0.90], np.float32)          # B, G, R: cool visor glass
        return np.clip(vig[..., None] * tint * 255, 0, 255).astype(np.uint8)

    def _edge_glow(self, colour):
        W, H, S = self.W, self.H, self.S
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        e = np.minimum(np.minimum(x, W - 1 - x), np.minimum(y, H - 1 - y)) / S(110)
        g = np.clip(1 - e, 0, 1) ** 2.5
        return np.clip(g[..., None] * np.array(colour, np.float32) * 0.8, 0, 255).astype(np.uint8)

    def _static_layer(self):
        W, H, S = self.W, self.H, self.S
        L = np.zeros((H, W, 3), np.uint8)
        c = sc(CYAN, 0.55)
        m, cut, arm_h, arm_v = S(28), S(26), S(250), S(140)
        for sx, sy in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
            ox = m if sx > 0 else W - 1 - m
            oy = m if sy > 0 else H - 1 - m
            pts = np.array([(ox, oy + sy * arm_v), (ox, oy + sy * cut), (ox + sx * cut, oy),
                            (ox + sx * arm_h, oy)], np.int32)
            cv2.polylines(L, [pts], False, c, S(2), cv2.LINE_AA)
            cv2.line(L, (ox + sx * arm_h, oy), (ox + sx * arm_h, oy + sy * S(8)), c, 1, cv2.LINE_AA)
            cv2.line(L, (ox, oy + sy * arm_v), (ox + sx * S(8), oy + sy * arm_v), c, 1, cv2.LINE_AA)
            cv2.line(L, (ox + sx * S(10), oy + sy * (cut + S(14))),
                     (ox + sx * S(10), oy + sy * (cut + S(54))), sc(CYAN, 0.35), S(2), cv2.LINE_AA)
        for side in (m, W - 1 - m):                     # side scale ticks
            d = 1 if side == m else -1
            for i in range(-6, 7):
                yy = H // 2 + i * S(16)
                ln = S(14) if i % 3 == 0 else S(7)
                cv2.line(L, (side, yy), (side + d * ln, yy), sc(CYAN, 0.30), 1, cv2.LINE_AA)
        cx, cy = W // 2, H // 2                         # centre reticle
        rc = sc(CYAN, 0.75)
        for a0 in (30, 120, 210, 300):
            cv2.ellipse(L, (cx, cy), (S(44), S(44)), 0, a0, a0 + 30, rc, S(2), cv2.LINE_AA)
        for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            cv2.line(L, (cx + dx * S(14), cy + dy * S(14)), (cx + dx * S(30), cy + dy * S(30)),
                     rc, S(2), cv2.LINE_AA)
        cv2.circle(L, (cx, cy), S(2), rc, -1, cv2.LINE_AA)
        return L

    # -------------------------------------------------------------- primitives
    @staticmethod
    def _chamfer_pts(x1, y1, x2, y2, c, corners):
        pts = []
        pts += [(x1, y1 + c), (x1 + c, y1)] if "tl" in corners else [(x1, y1)]
        pts += [(x2 - c, y1), (x2, y1 + c)] if "tr" in corners else [(x2, y1)]
        pts += [(x2, y2 - c), (x2 - c, y2)] if "br" in corners else [(x2, y2)]
        pts += [(x1 + c, y2), (x1, y2 - c)] if "bl" in corners else [(x1, y2)]
        return np.array(pts, np.int32)

    def panel(self, img, hud, x1, y1, x2, y2, alpha=0.62, colour=PANEL, outline=CYAN,
              outline_a=0.45, corners=("tl", "br"), cut=None, fade=1.0):
        """Translucent chamfered glass panel. Fill goes into the image, outline into the light layer."""
        cut = self.S(14) if cut is None else cut
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        X1, Y1, X2, Y2 = max(x1, 0), max(y1, 0), min(x2, self.W), min(y2, self.H)
        if X2 - X1 < 2 or Y2 - Y1 < 2 or fade <= 0.02:
            return
        a = alpha * fade
        key = (x2 - x1, y2 - y1, cut, tuple(corners))
        mask = self._mask_cache.get(key)
        if mask is None:
            mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
            cv2.fillPoly(mask, [self._chamfer_pts(0, 0, x2 - x1 - 1, y2 - y1 - 1, cut, corners)], 255)
            mask = mask.astype(bool)[..., None]
            if len(self._mask_cache) > 256:
                self._mask_cache.clear()
            self._mask_cache[key] = mask
        m = mask[Y1 - y1:Y2 - y1, X1 - x1:X2 - x1]
        roi = img[Y1:Y2, X1:X2]
        rh, rw = roi.shape[:2]
        k = min(cut + 1, rh, rw)
        corners_px = [(slice(0, k), slice(0, k)), (slice(0, k), slice(rw - k, rw)),
                      (slice(rh - k, rh), slice(0, k)), (slice(rh - k, rh), slice(rw - k, rw))]
        saved = [(ys, xs, roi[ys, xs].copy()) for ys, xs in corners_px]
        roi[:] = cv2.add(cv2.convertScaleAbs(roi, alpha=1 - a),
                         (colour[0] * a, colour[1] * a, colour[2] * a, 0))
        for ys, xs, patch in saved:                 # chamfered corners stay unfilled
            np.copyto(roi[ys, xs], patch, where=~m[ys, xs])
        if outline_a > 0:
            cv2.polylines(hud, [self._chamfer_pts(x1, y1, x2, y2, cut, corners)], True,
                          sc(outline, outline_a * fade), 1, cv2.LINE_AA)

    def brackets(self, hud, x1, y1, x2, y2, colour, length, thick):
        L = int(max(4, min(length, (x2 - x1) / 3, (y2 - y1) / 3)))
        for (x, y, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
            cv2.line(hud, (x, y), (x + dx * L, y), colour, thick, cv2.LINE_AA)
            cv2.line(hud, (x, y), (x, y + dy * L), colour, thick, cv2.LINE_AA)

    def triangle(self, hud, cx, cy, size, colour, direction="up", filled=False):
        s, k = size, int(size * 0.8)
        pts = {"up": [(cx, cy - s), (cx + s, cy + k), (cx - s, cy + k)],
               "down": [(cx, cy + s), (cx + s, cy - k), (cx - s, cy - k)],
               "left": [(cx - s, cy), (cx + k, cy - s), (cx + k, cy + s)],
               "right": [(cx + s, cy), (cx - k, cy - s), (cx - k, cy + s)]}[direction]
        pts = np.array(pts, np.int32)
        if filled:
            cv2.fillPoly(hud, [pts], colour, cv2.LINE_AA)
        else:
            cv2.polylines(hud, [pts], True, colour, self.S(2), cv2.LINE_AA)

    # -------------------------------------------------------------- layout
    def _layout(self, primary, shown, alerts, now):
        """Fixed HUD regions for this frame (also used as keep-out zones for target cards)."""
        S, W = self.S, self.W
        L = {}
        L["top_left"] = (S(40), S(36), S(400), S(150))
        L["top_right"] = (W - S(420), S(36), W - S(40), S(162))
        L["top_centre"] = (W // 2 - S(440), S(36), W // 2 + S(440), S(100))
        L["primary"] = (S(48), S(196), S(388), S(196) + (S(340) if primary is not None else S(128)))
        rows = min(len(shown), 6)
        extra = len(shown) - rows
        ch = S(50) + max(rows, 1) * S(60) + (S(30) if extra > 0 else S(8))
        L["contacts"] = (W - S(388), S(196), W - S(48), S(196) + ch)
        if alerts:
            L["alert"] = (W // 2 - S(330), S(104), W // 2 + S(330), S(188))
        if now < self.hint_until:
            hw = S(1160 if self.info.get("collect") else 900)       # the C key makes the line longer
            L["hints"] = (W - hw, self.H - S(84), W - S(60), self.H - S(40))
        return L

    def _place_card(self, box, cw, ch, placed):
        """Pick the first candidate spot next to the target that covers no panel or other card."""
        S, W, H = self.S, self.W, self.H
        x1, y1, x2, y2 = box
        g = S(10)
        bh = y2 - y1
        cands = [(x1, y1 - g - ch), (x1, y2 + g), (x2 - cw, y1 - g - ch), (x2 + g, y1),
                 (x1 - g - cw, y1), (x1 + g, y1 + g), (x2 - g - cw, y1 + g),
                 (x1 + g, y1 + bh // 4), (x1 + g, y1 + bh // 2 - ch // 2), (x2 - g - cw, y1 + bh // 4),
                 (x1 + g, y2 - g - ch)]
        best, best_cost = None, None
        for cx, cy in cands:
            cx = int(min(max(cx, S(40)), W - cw - S(40)))
            cy = int(min(max(cy, S(40)), H - ch - S(48)))
            r = (cx, cy, cx + cw, cy + ch)
            cost = sum(overlap(r, k) for k in self.keepout) + sum(overlap(r, p) for p in placed)
            if cost == 0:
                return r, 0
            if best_cost is None or cost < best_cost:
                best, best_cost = r, cost
        return best, best_cost

    # -------------------------------------------------------------- frame
    def render(self, frame, visible, primary, alerts, stats, now, filter_priority=False,
               depth_map=None, recording=False):
        W, H = self.W, self.H
        x0, y0, cw, ch = self.crop
        dx, dy, dw, dh = self.dst
        src = frame[y0:y0 + ch, x0:x0 + cw]
        if (dw, dh) == (W, H):
            cv2.resize(src, (W, H), dst=self.base, interpolation=cv2.INTER_LINEAR)
        else:                                           # letterbox: clear the bars too
            self.base.fill(0)
            self.base[dy:dy + dh, dx:dx + dw] = cv2.resize(src, (dw, dh), interpolation=cv2.INTER_LINEAR)
        out = cv2.multiply(self.base, self.visor, dst=self.base, scale=1 / 255.0)

        hud = self.layer
        np.copyto(hud, self.static)
        boot = ease_out((now - self.start) / 1.1)

        shown = [t for t in visible if not (filter_priority and t.category == OBJECT)]
        layout = self._layout(primary, shown, alerts, now)
        self.keepout = list(layout.values())

        placed = []
        # draw order: objects, then priority contacts, primary last (on top)
        for t in sorted(shown, key=lambda t: (t is primary, t.category != OBJECT)):
            if t.category == OBJECT:
                self._draw_object(hud, t)
        for t in sorted(shown, key=lambda t: (t is not primary, -t.score)):
            if t.category != OBJECT:                    # primary gets the first pick of card spots
                self._draw_contact(out, hud, t, t is primary, now, placed)
        if primary is not None:
            self._draw_lock(hud, primary, now)
        else:
            self.lock_id = None

        self._draw_scan_arcs(hud, now, active=primary is None)
        self._draw_top_left(hud, now, boot)
        self._draw_top_centre(hud, visible, filter_priority, boot)
        self._draw_top_right(hud, stats, recording, now, boot)
        self._draw_primary_panel(out, hud, primary, now, boot, layout["primary"])
        self._draw_contacts_panel(out, hud, shown, primary, boot, layout["contacts"])
        top_level = self._draw_alert(out, hud, alerts, now, layout.get("alert"))
        if depth_map is not None:
            self._draw_depth(out, hud, depth_map, boot)
        self._draw_bottom(out, hud, now)

        if boot < 1.0:                      # power-on wipe from the centre outwards
            half = int(W / 2 * boot)
            hud[:, :max(W // 2 - half, 0)] = 0
            hud[:, W // 2 + half:] = 0
            for x in (W // 2 - half, W // 2 + half):
                if 0 <= x < W:
                    cv2.line(hud, (x, 0), (x, H), sc(CYAN, 0.9 * (1 - boot)), self.S(2))

        # bloom: blur a quarter-size copy of the light layer and add it back. Two exact halvings
        # take OpenCV's fast path (~6x faster than one quarter-size INTER_AREA, same result).
        cv2.resize(hud, self.half.shape[1::-1], dst=self.half, interpolation=cv2.INTER_AREA)
        cv2.resize(self.half, self.quarter.shape[1::-1], dst=self.quarter, interpolation=cv2.INTER_AREA)
        cv2.GaussianBlur(self.quarter, (0, 0), 2.2, dst=self.quarter)
        cv2.resize(self.quarter, (W, H), dst=self.glow, interpolation=cv2.INTER_LINEAR)
        cv2.addWeighted(hud, 1.0, self.glow, 1.1, 0, dst=self.glow)     # light + its glow
        out = cv2.add(out, self.glow)       # a new image: it is handed to other threads

        if top_level == HIGH:
            pulse = 0.5 + 0.5 * math.sin(now * 2 * math.pi * 1.4)
            self._edge(out, self.edge_red, 0.18 + 0.32 * pulse)
        elif top_level == CAUTION:
            self._edge(out, self.edge_amber, 0.22)

        return self.text.flush(out)

    def _edge(self, out, glow, w):
        """Add the warning edge glow, touching only the border strips where it is non-zero."""
        E, H, W = self.S(110), self.H, self.W
        for ys, xs in [(slice(0, E), slice(0, W)), (slice(H - E, H), slice(0, W)),
                       (slice(E, H - E), slice(0, E)), (slice(E, H - E), slice(W - E, W))]:
            out[ys, xs] = cv2.addWeighted(out[ys, xs], 1.0, glow[ys, xs], w, 0)

    # -------------------------------------------------------------- targets
    def _draw_object(self, hud, t):
        """Everyday objects: quiet, compact marker so they don't compete for attention."""
        S, a = self.S, t.alpha
        x1, y1, x2, y2 = self.to_disp(t.box)
        self.brackets(hud, x1, y1, x2, y2, sc(CYAN, 0.6 * a), S(12), 1)
        label = t.name + (f"   {self._range_txt(t)}" if t.dist is not None else "")
        ty = y1 - S(7)
        if ty < S(40):
            ty = y1 + S(24)
        self.text.add(x1 + S(2), ty, label, 17, ICE, "SemiBold Condensed", "ls", track=1,
                      stroke=2, alpha=0.92 * a)

    def _draw_contact(self, out, hud, t, is_primary, now, placed):
        """People / vehicles / animals: animated brackets + an information card."""
        S, a = self.S, t.alpha
        col = LEVEL_COLOUR[t.level]
        x1, y1, x2, y2 = self.to_disp(t.box)
        intro = ease_out((now - t.confirmed_at) / 0.35)
        grow = 1 + 0.35 * (1 - intro)               # acquisition: brackets settle onto the target
        cx, cy, hw, hh = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2 * grow, (y2 - y1) / 2 * grow
        self.brackets(hud, int(cx - hw), int(cy - hh), int(cx + hw), int(cy + hh),
                      sc(col, 0.95 * a), S(30), S(2))

        if is_primary and (x2 - x1) * (y2 - y1) > 0.35 * self.W * self.H:
            return          # fills the view: the PRIMARY TARGET panel already shows its details

        # --- card content
        pad, acc = S(12), S(4)
        lines = []
        if is_primary:
            lines.append(("PRIMARY  ·  LOCKED", 13, col, "SemiBold", 2))
        lines.append((t.name, 26, WHITE, "SemiBold Condensed", 1))
        info = self._range_txt(t) if t.dist is not None else "RANGE —"
        lines.append((f"{info}     {t.conf * 100:.0f}%", 19, col, "SemiBold Condensed", 0))
        if t.closing_display > 0:
            ttc = t.ttc
            s = f"CLOSING {t.closing_display:.1f} m/s" + (f"  ·  {ttc:.1f} s" if ttc and ttc < 10 else "")
            lines.append((s, 17, RED if (ttc and ttc < 2.5) else AMBER, "SemiBold Condensed", 0))
        heights = [S(sz * 1.22) for _, sz, *_ in lines]
        widths = [self.text.width(s, sz, w, tr) for s, sz, _, w, tr in lines]
        cw = int(max(widths) + 2 * pad + acc)
        ch = int(sum(heights) + 2 * pad - S(4))

        r, cost = self._place_card((x1, y1, x2, y2), cw, ch, placed)
        if cost and is_primary:
            return          # no clean spot: the PRIMARY TARGET panel already shows all of this
        placed.append(r)
        cxp, cyp = r[0], r[1]
        self.panel(out, hud, cxp, cyp, cxp + cw, cyp + ch, alpha=0.66, colour=LEVEL_PANEL[t.level],
                   outline=col, outline_a=0.5, cut=S(10), fade=a)
        cv2.rectangle(hud, (cxp + S(4), cyp + S(8)), (cxp + S(4) + acc - 1, cyp + ch - S(8)),
                      sc(col, 0.9 * a), -1)
        yy = cyp + pad
        for (s, sz, c, w, tr), lh in zip(lines, heights):
            self.text.add(cxp + pad + acc, yy, s, sz, c, w, "la", track=tr, alpha=a)
            yy += lh
        # leader line from the card to the nearest bracket corner (only if the card sits outside)
        if overlap(r, (x1, y1, x2, y2)) > 0:
            return
        cc = (cxp + cw / 2, cyp + ch / 2)
        corner = min([(x1, y1), (x2, y1), (x1, y2), (x2, y2)],
                     key=lambda p: (p[0] - cc[0]) ** 2 + (p[1] - cc[1]) ** 2)
        anchor = (int(min(max(corner[0], cxp), cxp + cw)), int(min(max(corner[1], cyp), cyp + ch)))
        if (anchor[0] - corner[0]) ** 2 + (anchor[1] - corner[1]) ** 2 > S(14) ** 2:
            cv2.line(hud, anchor, corner, sc(col, 0.55 * a), 1, cv2.LINE_AA)
            cv2.circle(hud, corner, S(3), sc(col, 0.8 * a), -1, cv2.LINE_AA)

    def _draw_lock(self, hud, t, now):
        S, a = self.S, t.alpha
        if self.lock_id != t.tid:
            self.lock_id, self.lock_t = t.tid, now
        k = ease_out((now - self.lock_t) / 0.45)
        base = LEVEL_COLOUR[t.level]
        col = sc(base, a * (0.4 + 0.6 * k))
        x1, y1, x2, y2 = self.to_disp(t.box)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        r0 = int(np.clip(0.42 * max(x2 - x1, y2 - y1), S(46), S(240)))
        r = int(r0 * (1 + 1.3 * (1 - k)))
        ang = (now * 45) % 360
        for i in range(3):
            st = ang + i * 120
            cv2.ellipse(hud, (cx, cy), (r, r), 0, st, st + 62, col, S(2), cv2.LINE_AA)
        cv2.ellipse(hud, (cx, cy), (r - S(9), r - S(9)), 0, -ang, -ang + 300, sc(base, 0.30 * a),
                    1, cv2.LINE_AA)
        for d, (dx, dy) in zip(("down", "up", "right", "left"), [(0, -1), (0, 1), (-1, 0), (1, 0)]):
            self.triangle(hud, cx + dx * (r + S(14)), cy + dy * (r + S(14)), S(7), col, d, filled=True)
        cv2.circle(hud, (cx, cy), S(3), col, -1, cv2.LINE_AA)

    def _draw_scan_arcs(self, hud, now, active):
        S, cx, cy = self.S, self.W // 2, self.H // 2
        a = 0.45 if active else 0.22
        ang = (now * 30) % 360
        for st in (ang, ang + 180):
            cv2.ellipse(hud, (cx, cy), (S(72), S(72)), 0, st, st + 40, sc(CYAN, a), 1, cv2.LINE_AA)

    @staticmethod
    def _range_txt(t):
        return t.range_text

    # -------------------------------------------------------------- panels
    def _draw_top_left(self, hud, now, boot):
        S = self.S
        x, y = S(78), S(52)
        cv2.circle(hud, (x + S(5), y + S(8)), S(5), sc(GREEN, boot), -1, cv2.LINE_AA)
        self.text.add(x + S(18), y, "SYSTEM ONLINE", 14, MUTED, "SemiBold", "la", track=3, stroke=2,
                      alpha=boot)
        self.text.add(x, y + S(24), time.strftime("%H:%M:%S", time.localtime(now)), 38, ICE,
                      "SemiBold Condensed", "la", track=1, stroke=2, alpha=boot)
        self.text.add(x + S(2), y + S(72), time.strftime("%a %d %b %Y", time.localtime(now)).upper(),
                      14, MUTED, "SemiBold", "la", track=2, stroke=2, alpha=boot)

    def _draw_top_centre(self, hud, visible, filter_priority, boot):
        S, W = self.S, self.W
        n_pri = sum(1 for t in visible if t.category != OBJECT)
        n_obj = len(visible) - n_pri
        s = f"{plural(n_pri, 'CONTACT')}  ·  {plural(n_obj, 'OBJECT')}" if visible else "NO CONTACTS"
        y = S(52)
        tw = self.text.width(s, 18, "SemiBold", 3)
        self.text.add(W // 2, y, s, 18, ICE, "SemiBold", "ma", track=3, stroke=2, alpha=boot)
        lc = sc(CYAN, 0.55 * boot)
        gap, ln = int(tw / 2) + S(22), S(190)
        for d in (-1, 1):
            xa, xb = W // 2 + d * gap, W // 2 + d * (gap + ln)
            cv2.line(hud, (xa, y + S(11)), (xb, y + S(11)), lc, 1, cv2.LINE_AA)
            cv2.line(hud, (xb, y + S(5)), (xb, y + S(17)), lc, S(2), cv2.LINE_AA)
        mode = "FILTER  ·  PRIORITY ONLY" if filter_priority else "FILTER  ·  ALL"
        self.text.add(W // 2, y + S(30), mode, 13, MUTED, "SemiBold", "ma", track=2, stroke=2, alpha=boot)

    def _draw_top_right(self, hud, stats, recording, now, boot):
        S = self.S
        xr, y = self.W - S(78), S(52)
        self.text.add(xr, y, f"{self.info['model']}  ·  {self.info['device']}", 14, MUTED, "SemiBold",
                      "ra", track=2, stroke=2, alpha=boot)
        self.text.add(xr, y + S(24), f"{stats['fps']:.0f} FPS   {stats['infer_ms']:.0f} ms", 30, ICE,
                      "SemiBold Condensed", "ra", track=1, stroke=2, alpha=boot)
        self.text.add(xr, y + S(64), f"RANGING  ·  {self.info['ranging']}", 13, MUTED, "SemiBold",
                      "ra", track=2, stroke=2, alpha=boot)
        row = y + S(88)
        link = stats.get("link")
        if link:                                        # phone camera: codec and incoming frame rate
            text, ok = link
            self.text.add(xr, row, text, 13, MUTED if ok else AMBER, "SemiBold", "ra", track=2, stroke=2,
                          alpha=boot)
            row += S(22)
        collect = stats.get("collect")
        if collect:                                     # training-data collection: frames saved so far
            text, ok = collect
            self.text.add(xr, row, text, 13, GREEN if ok else AMBER, "SemiBold", "ra", track=2, stroke=2,
                          alpha=boot)
            row += S(22)
        if recording:                                   # own row, below the telemetry block
            on = int(now * 2) % 2 == 0
            self.text.add(xr, row, "REC", 14, RED, "SemiBold", "ra", track=2, stroke=2)
            if on:
                cv2.circle(hud, (xr - S(52), row + S(7)), S(6), RED, -1, cv2.LINE_AA)

    def _draw_primary_panel(self, out, hud, t, now, boot, rect):
        S = self.S
        x1, y1, x2, y2 = rect
        w = x2 - x1
        px = x1 + S(20)
        if t is None:
            self.panel(out, hud, x1, y1, x2, y2, fade=boot)
            self.text.add(px, y1 + S(18), "PRIMARY TARGET", 14, MUTED, "SemiBold", "la", track=3, alpha=boot)
            dots = "." * (int(now * 2) % 4)
            self.text.add(px, y1 + S(44), "SCANNING" + dots, 34, MUTED, "SemiBold Condensed", "la",
                          track=2, alpha=boot)
            self.text.add(px, y1 + S(92), "No people, vehicles or animals in view", 15, DIM_TXT,
                          "Regular", "la", alpha=boot)
            return
        col = LEVEL_COLOUR[t.level]
        self.panel(out, hud, x1, y1, x2, y2, colour=LEVEL_PANEL[t.level], outline=col, fade=boot)
        cv2.rectangle(hud, (x1 + S(6), y1 + S(18)), (x1 + S(9), y1 + S(110)), sc(col, 0.9 * boot), -1)
        locked_flash = now - self.lock_t < 1.2 and int(now * 6) % 2 == 0
        self.text.add(px, y1 + S(18), "TARGET LOCKED" if locked_flash else "PRIMARY TARGET", 14,
                      col if locked_flash else MUTED, "SemiBold", "la", track=3, alpha=boot)
        self.text.add(x2 - S(20), y1 + S(18), f"TRK {t.tid:02d}", 14, MUTED, "SemiBold", "ra",
                      track=2, alpha=boot)
        self.text.add(px, y1 + S(42), t.name, 46, WHITE, "Bold Condensed", "la", track=1, alpha=boot)
        self.text.add(px, y1 + S(98), f"{t.category}  ·  CONFIDENCE {t.conf * 100:.0f}%", 15, MUTED,
                      "SemiBold", "la", track=2, alpha=boot)
        cv2.line(hud, (px, y1 + S(128)), (x2 - S(20), y1 + S(128)), sc(CYAN, 0.35 * boot), 1, cv2.LINE_AA)

        cw = (w - S(40)) // 2                                   # 2 x 2 readouts
        ttc = t.ttc
        cells = [
            ("RANGE", self._range_txt(t), col),
            self._motion_cell(t),
            ("CONTACT IN", f"{ttc:.1f} s" if ttc and ttc < 30 else "—",
             RED if (ttc and ttc < 2.5) else AMBER if ttc else WHITE),
            ("THREAT", t.level, col),
        ]
        for i, (lab, val, c) in enumerate(cells):
            cx = px + (i % 2) * cw
            cy = y1 + S(146) + (i // 2) * S(72)
            self.text.add(cx, cy, lab, 13, MUTED, "SemiBold", "la", track=2, alpha=boot)
            self.text.add(cx, cy + S(20), val, 32, c, "SemiBold Condensed", "la", alpha=boot)

        by, segs = y2 - S(34), 20                               # segmented threat bar
        seg_w = (w - S(40)) / segs
        filled = int(round(t.score / 100 * segs))
        for i in range(segs):
            sx = int(px + i * seg_w)
            c = sc(col, 0.95 * boot) if i < filled else sc(CYAN, 0.12 * boot)
            cv2.rectangle(hud, (sx, by), (int(sx + seg_w) - S(3), by + S(12)), c, -1)
        self.text.add(x2 - S(20), by - S(8), f"THREAT INDEX {t.score:.0f}", 12, MUTED, "SemiBold", "rb",
                      track=2, alpha=boot)

    @staticmethod
    def _motion_cell(t):
        v = t.closing_display
        if v > 0:
            return ("CLOSING", f"{v:.1f} m/s", AMBER)
        if v < 0:
            return ("RECEDING", f"{-v:.1f} m/s", WHITE)
        return ("MOTION", "STEADY" if t.dist is not None else "—", WHITE)

    def _draw_contacts_panel(self, out, hud, shown, primary, boot, rect):
        S = self.S
        x1, y1, x2, y2 = rect
        rows = shown[:6]
        row_h, head = S(60), S(50)
        extra = len(shown) - len(rows)
        self.panel(out, hud, x1, y1, x2, y2, corners=("tr", "bl"), fade=boot)
        self.text.add(x1 + S(20), y1 + S(18), "CONTACTS", 14, MUTED, "SemiBold", "la", track=3, alpha=boot)
        self.text.add(x2 - S(20), y1 + S(18), f"{len(shown):02d}", 14, ICE, "SemiBold", "ra",
                      track=2, alpha=boot)
        if not rows:
            self.text.add(x1 + S(20), y1 + head + S(14), "Nothing detected", 18, DIM_TXT, "Regular",
                          "la", alpha=boot)
            return
        for i, t in enumerate(rows):
            ry = y1 + head + i * row_h
            col = LEVEL_COLOUR[t.level]
            a = boot * max(t.alpha, 0.35)
            if t is primary:
                self.panel(out, hud, x1 + S(8), ry, x2 - S(8), ry + row_h - S(6), alpha=0.35,
                           colour=LEVEL_PANEL[t.level], outline=col, outline_a=0.55, cut=S(8), fade=boot)
            cv2.line(hud, (x1 + S(20), ry - 1), (x2 - S(20), ry - 1), sc(CYAN, 0.12 * boot), 1)
            cv2.rectangle(hud, (x1 + S(14), ry + S(10)), (x1 + S(17), ry + row_h - S(16)),
                          sc(col, 0.9 * a), -1)
            self.text.add(x1 + S(28), ry + S(8), t.name, 22, WHITE, "SemiBold Condensed", "la", alpha=a)
            sub = f"{t.category}  ·  {t.level}"
            if t.closing_display > 0:
                right, rcol = f"CLOSING {t.closing_display:.1f} m/s", AMBER
            else:
                right, rcol = f"{t.conf * 100:.0f}%", MUTED
            # never let the two small lines collide: shorten the left one if needed
            room = (x2 - S(22)) - (x1 + S(28)) - self.text.width(right, 12, "SemiBold", 1) - S(12)
            if self.text.width(sub, 12, "SemiBold", 2) > room:
                sub = t.category
            self.text.add(x1 + S(28), ry + S(36), sub, 12, MUTED, "SemiBold", "la", track=2, alpha=a)
            self.text.add(x2 - S(22), ry + S(6), self._range_txt(t), 24, col, "SemiBold Condensed", "ra",
                          alpha=a)
            self.text.add(x2 - S(22), ry + S(36), right, 12, rcol, "SemiBold", "ra", track=1, alpha=a)
        if extra > 0:
            self.text.add(x1 + S(28), y2 - S(26), f"+ {extra} MORE", 13, MUTED, "SemiBold", "la",
                          track=2, alpha=boot)

    def _draw_alert(self, out, hud, alerts, now, rect):
        if not alerts:
            return None
        S = self.S
        level, title, detail = alerts[0]
        col = LEVEL_COLOUR[level]
        pulse = 0.6 + 0.4 * math.sin(now * 2 * math.pi * (1.4 if level == HIGH else 0.7))
        x1, y1, x2, y2 = rect
        w, h = x2 - x1, y2 - y1
        self.panel(out, hud, x1, y1, x2, y2, alpha=0.74, colour=LEVEL_PANEL[level],
                   outline=col, outline_a=0.5 + 0.5 * pulse, corners=("tl", "tr", "bl", "br"), cut=S(16))
        tx, ty = x1 + S(54), y1 + h // 2
        self.triangle(hud, tx, ty, S(22), sc(col, 0.6 + 0.4 * pulse), "up")
        self.text.add(tx, ty + S(5), "!", 22, col, "Bold", "mm")
        self.text.add(x1 + S(98), y1 + S(14), title, 28, col, "Bold Condensed", "la", track=3)
        self.text.add(x1 + S(98), y1 + S(50), detail, 19, WHITE, "SemiBold Condensed", "la", track=1)
        if len(alerts) > 1:
            self.text.add(x1 + w - S(22), y1 + h // 2, f"+{len(alerts) - 1}", 20, col, "SemiBold", "rm")
        return level

    def _draw_depth(self, out, hud, depth_map, boot):
        S = self.S
        tw, th = S(320), S(180)
        x1, y2 = S(48), self.H - S(96)
        y1 = y2 - th
        near = 1.0 - np.clip(depth_map / 8.0, 0, 1)
        g = cv2.resize((near * 255).astype(np.uint8), (tw, th), interpolation=cv2.INTER_AREA)
        vis = cv2.merge([g, (g * 0.84).astype(np.uint8), (g * 0.28).astype(np.uint8)])
        out[y1:y2, x1:x1 + tw] = cv2.addWeighted(out[y1:y2, x1:x1 + tw], 0.25, vis, 0.85, 0)
        cv2.rectangle(hud, (x1, y1), (x1 + tw, y2), sc(CYAN, 0.5 * boot), 1, cv2.LINE_AA)
        self.text.add(x1, y1 - S(8), "DEPTH  ·  NEAR = BRIGHT", 12, MUTED, "SemiBold", "lb", track=2,
                      alpha=boot)

    def _draw_bottom(self, out, hud, now):
        S = self.S
        if now < self.hint_until:
            a = min(1.0, (self.hint_until - now) / 1.0)
            s = "Q  QUIT     F  FULLSCREEN     O  FILTER     S  SNAPSHOT     D  DEPTH VIEW     H  HELP"
            if self.info.get("collect"):
                s = s.replace("     H  HELP", "     C  MARK FOR TRAINING     H  HELP")
            self.text.add(self.W - S(78), self.H - S(56), s, 13, MUTED, "SemiBold", "rb", track=2,
                          stroke=2, alpha=a)
        if now < self.toast_until:
            a = min(1.0, (self.toast_until - now) / 0.4)
            w, h = S(380), S(46)
            x1, y1 = self.W // 2 - w // 2, self.H - S(130)
            self.panel(out, hud, x1, y1, x1 + w, y1 + h, fade=a)
            self.text.add(self.W // 2, y1 + h // 2, self.toast_text, 17, ICE, "SemiBold", "mm", track=3,
                          alpha=a)


# ------------------------------------------------------------------ phone pairing screen
class PairingScreen:
    """
    Shown in the HUD window while it waits for the phone: QR code, link, steps and live status,
    in the HUD's own style. The static part is drawn once; frame() only adds the status rows.
    """

    STEPS = (
        "Put the phone and this laptop on the same Wi-Fi, or the laptop on the phone's hotspot",
        "Scan the code with the phone camera, or type the link below into Chrome",
        "On the security warning tap  Advanced  then  Proceed  (it is this laptop's own key)",
        "Tap  Allow  for the camera, then hold the phone sideways",
    )

    def __init__(self, W, H, url):
        self.W, self.H, self.url = W, H, url
        self.u = u = H / 1080.0
        self.fonts = Fonts(u)
        self.text = TextLayer(self.fonts, u)
        S = self.S
        img = np.zeros((H, W, 3), np.uint8)
        img[:] = (14, 8, 3)
        # soft centre glow, so the screen reads as lit glass, not a flat fill
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2)
        glow = np.clip(1.0 - r / 1.2, 0, 1)[..., None] ** 2 * np.array((52, 30, 8), np.float32)
        img = cv2.add(img, glow.astype(np.uint8))

        bw = 1420                                          # composition width on the 1080p grid
        self.x0 = x0 = (W - S(bw)) // 2
        self.y0 = y0 = H // 2 - S(250)
        tile = 500
        # QR on a white tile (dark modules on light: what phone scanners expect)
        qr = cv2.QRCodeEncoder.create().encode(url)
        scale = max(1, S(tile - 40) // qr.shape[0])
        qr = cv2.resize(qr, (qr.shape[1] * scale, qr.shape[0] * scale), interpolation=cv2.INTER_NEAREST)
        side = S(tile)
        tx, ty = x0, y0
        img[ty:ty + side, tx:tx + side] = 255
        ox, oy = tx + (side - qr.shape[1]) // 2, ty + (side - qr.shape[0]) // 2
        img[oy:oy + qr.shape[0], ox:ox + qr.shape[1]] = qr[..., None]
        self._brackets(img, tx - S(16), ty - S(16), tx + side + S(16), ty + side + S(16), S(34))

        cx = self.cx = x0 + S(tile + 90)                   # text column
        t = self.text
        t.add(cx, y0 + S(6), "PHONE CAMERA LINK", 50, ICE, "Bold Condensed", "lt", track=5)
        t.add(cx, y0 + S(74), "Uses the phone's own camera and browser  ·  nothing to install",
              23, MUTED, "Regular", "lt", track=1)
        cv2.line(img, (cx, y0 + S(116)), (cx + S(830), y0 + S(116)), sc(CYAN, 0.55), max(1, S(1.5)),
                 cv2.LINE_AA)
        size = 23                                         # one size for all steps: the longest fits
        while size > 16 and max(t.width(st, size, "Regular") for st in self.STEPS) > S(800):
            size -= 1
        for i, step in enumerate(self.STEPS):
            yy = y0 + S(150 + i * 54)
            cv2.rectangle(img, (cx, yy - S(2)), (cx + S(30), yy + S(28)), sc(CYAN, 0.8), max(1, S(1.5)),
                          cv2.LINE_AA)
            t.add(cx + S(15), yy + S(13), str(i + 1), 19, CYAN, "Bold", "mm")
            t.add(cx + S(50), yy + S(13), step, size, ICE, "Regular", "lm")
        t.add(cx, y0 + S(386), "LINK", 17, MUTED, "SemiBold Condensed", "lt", track=4)
        size = 27
        while size > 16 and t.width(url, size, "SemiBold Condensed") > S(830):
            size -= 1
        t.add(cx, y0 + S(412), url, size, CYAN, "SemiBold Condensed", "lt", track=1)

        t.add(W // 2, H - S(52), "Q  QUIT        F  FULLSCREEN", 16, DIM_TXT, "SemiBold Condensed", "mm",
              track=4)
        self._brackets(img, S(36), S(36), W - S(36), H - S(36), S(60), alpha=0.5)
        t.add(S(70), S(66), "HUD VISION", 20, CYAN, "Bold Condensed", "lt", track=6)
        self.static = t.flush(img)

    def S(self, v):
        return int(round(v * self.u))

    def _brackets(self, img, x1, y1, x2, y2, L, alpha=0.85):
        c, w = sc(CYAN, alpha), max(1, self.S(2))
        for (x, y, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.line(img, (x, y), (x + dx * L, y), c, w, cv2.LINE_AA)
            cv2.line(img, (x, y), (x, y + dy * L), c, w, cv2.LINE_AA)

    def frame(self, phone_ok, ai_ok, now):
        img = self.static.copy()
        S, t = self.S, self.text
        pulse = 0.55 + 0.45 * math.sin(now * 2 * math.pi * 1.2)
        rows = (("PHONE", "CONNECTED" if phone_ok else "WAITING FOR THE PHONE", phone_ok),
                ("AI CORE", "READY" if ai_ok else "LOADING MODEL", ai_ok))
        for i, (label, state, ok) in enumerate(rows):
            x = self.cx + S(i * 400)
            y = self.y0 + S(486)
            col = GREEN if ok else AMBER
            cv2.circle(img, (x + S(7), y), S(7), sc(col, 1.0 if ok else pulse), -1, cv2.LINE_AA)
            t.add(x + S(26), y, label, 17, MUTED, "SemiBold Condensed", "lm", track=4)
            t.add(x + S(26) + t.width(label, 17, "SemiBold Condensed", 4) + S(14), y, state, 19,
                  col, "SemiBold Condensed", "lm", track=2, alpha=1.0 if ok else 0.6 + 0.4 * pulse)
        return t.flush(img)
