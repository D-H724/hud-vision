"""
Phone camera over Wi-Fi with nothing installed on the phone.

The laptop serves one web page over HTTPS. Opened in the phone's own browser (Chrome or Samsung
Internet), the page takes the phone's built-in camera, compresses it with the phone's hardware
video encoder (H.264 through WebCodecs; VP8 or JPEG where that is missing) and streams it over a
single WebSocket. The laptop decodes it (~3 ms) and runs the HUD on the GPU. In "HUD view" the
finished HUD goes back to the phone as H.264 from the laptop GPU's NVENC encoder.

Real video instead of separate JPEG images: ~5 Mbit/s instead of 40-60, so ordinary Wi-Fi or a
phone hotspot keeps up with 30 FPS. Both ends skip frames *before* encoding when the network
falls behind, so delay never builds up.

Browsers only allow camera access on HTTPS pages, so a self-signed certificate is created once in
.phonecam/. A random key in the link (and its QR code) keeps other devices on the same network
from sending frames or watching the HUD.
"""
import base64
import collections
import datetime
import hashlib
import json
import secrets
import socket
import ssl
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
CERT_DIR = HERE / ".phonecam"
PAGE = HERE / "phone.html"
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
MAX_MESSAGE = 8_000_000
# message types (first byte of a binary WebSocket message)
CAM_JPEG, CAM_VIDEO, HUD_VIDEO, HUD_JPEG = 1, 2, 3, 4


def lan_ip():
    """IP of the interface that carries the default route (Wi-Fi / hotspot). Sends nothing."""
    for probe in ("8.8.8.8", "10.255.255.255"):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect((probe, 1))
            ip = s.getsockname()[0]
            if not ip.startswith("0."):
                return ip
        except OSError:
            pass
        finally:
            s.close()
    return "127.0.0.1"


def ensure_cert():
    """Self-signed certificate for the HTTPS page, created on first use and then reused."""
    crt, key = CERT_DIR / "cert.pem", CERT_DIR / "key.pem"
    if crt.exists() and key.exists():
        return crt, key
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    CERT_DIR.mkdir(exist_ok=True)
    k = ec.generate_private_key(ec.SECP384R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "HUD Vision (this laptop)")])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
            .public_key(k.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=825))
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
            .sign(k, hashes.SHA384()))
    key.write_bytes(k.private_bytes(serialization.Encoding.PEM,
                                    serialization.PrivateFormat.PKCS8,
                                    serialization.NoEncryption()))
    crt.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return crt, key


# ------------------------------------------------------------------ video codecs (laptop side)
def _codec_string(annexb):
    """'avc1.PPCCLL' from the SPS in an H.264 keyframe, for the phone's VideoDecoder."""
    for start in (b"\x00\x00\x00\x01", b"\x00\x00\x01"):
        i = annexb.find(start)
        while i >= 0:
            j = i + len(start)
            if j + 4 <= len(annexb) and annexb[j] & 0x1F == 7:
                return "avc1.%02x%02x%02x" % (annexb[j + 1], annexb[j + 2], annexb[j + 3])
            i = annexb.find(start, j)
    return None


class CameraDecoder:
    """Decodes the phone's H.264 / VP8 stream; one packet in, one frame out, no buffering."""

    def __init__(self, codec):
        import av
        self.av = av
        self.ctx = av.CodecContext.create({"h264": "h264", "vp8": "vp8"}[codec], "r")
        self.ctx.thread_type = "SLICE"         # frame threading would hold frames back
        self.waiting_key = True

    def decode(self, data, key):
        if self.waiting_key and not key:
            return None
        self.waiting_key = False
        out = None
        for f in self.ctx.decode(self.av.Packet(data)):
            out = f.to_ndarray(format="bgr24")
        return out


class HudEncoder:
    """H.264 for the HUD view: NVENC on an NVIDIA GPU (~7 ms at 1920x1200), else x264."""

    def __init__(self, w, h, fps=30):
        import av
        from fractions import Fraction
        from av.video.frame import PictureType
        self.av, self.I = av, PictureType.I
        mbps = float(np.clip(8.0 * w * h / (1920 * 1080), 3.0, 10.0))
        last = None
        for name, opts in (("h264_nvenc", {"preset": "p1", "tune": "ull", "zerolatency": "1", "rc": "cbr",
                                           "delay": "0", "bf": "0", "forced-idr": "1"}),
                           ("libx264", {"preset": "ultrafast", "tune": "zerolatency"})):
            try:
                c = av.CodecContext.create(name, "w")
                c.width, c.height, c.pix_fmt = w, h, "yuv420p"
                c.time_base, c.framerate = Fraction(1, 1000), Fraction(fps, 1)
                c.bit_rate, c.gop_size, c.max_b_frames = int(mbps * 1e6), 10 * fps, 0
                c.options = opts
                c.open()
                self.ctx, self.name = c, name
                break
            except Exception as e:      # no NVIDIA GPU / driver: next encoder
                last = e
        else:
            raise RuntimeError(f"no H.264 encoder available: {last}")
        self.w, self.h, self.t0 = w, h, time.time()

    def encode(self, bgr, force_key=False):
        if bgr.shape[1] != self.w or bgr.shape[0] != self.h:
            bgr = cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
        yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
        vf = self.av.VideoFrame.from_ndarray(yuv, format="yuv420p")
        vf.pts = int((time.time() - self.t0) * 1000)
        if force_key:
            vf.pict_type = self.I
        return [(bytes(p), bool(p.is_keyframe)) for p in self.ctx.encode(vf)]


# ------------------------------------------------------------------ WebSocket (RFC 6455, server side)
def _ws_frame(payload, opcode):
    n = len(payload)
    if n < 126:
        head = struct.pack(">BB", 0x80 | opcode, n)
    elif n < 65536:
        head = struct.pack(">BBH", 0x80 | opcode, 126, n)
    else:
        head = struct.pack(">BBQ", 0x80 | opcode, 127, n)
    return head + payload


class WSParser:
    """Turns received bytes into complete messages: (opcode, payload)."""

    def __init__(self):
        self.buf = bytearray()
        self.parts, self.op = [], None

    def feed(self, data):
        self.buf += data
        out = []
        while True:
            b = self.buf
            if len(b) < 2:
                break
            fin, op = b[0] & 0x80, b[0] & 0x0F
            masked, n, i = b[1] & 0x80, b[1] & 0x7F, 2
            if n == 126:
                if len(b) < 4:
                    break
                n, i = struct.unpack_from(">H", b, 2)[0], 4
            elif n == 127:
                if len(b) < 10:
                    break
                n, i = struct.unpack_from(">Q", b, 2)[0], 10
            if n > MAX_MESSAGE:
                raise ValueError("message too large")
            mask = None
            if masked:
                if len(b) < i + 4:
                    break
                mask, i = bytes(b[i:i + 4]), i + 4
            if len(b) < i + n:
                break
            data = bytes(b[i:i + n])
            del self.buf[:i + n]
            if mask:
                m = np.frombuffer(mask * (n // 4 + 1), np.uint8)[:n]
                data = (np.frombuffer(data, np.uint8) ^ m).tobytes()
            if op >= 0x8:                       # control frames are never fragmented
                out.append((op, data))
                continue
            if op != 0:
                self.op, self.parts = op, []
            self.parts.append(data)
            if fin:
                out.append((self.op, b"".join(self.parts)))
                self.parts = []
        return out


class PhoneLink:
    """One connected phone page. Only its own connection thread touches the TLS socket."""

    def __init__(self):
        self.out = collections.deque()
        self.out_bytes = 0
        self.lock = threading.Lock()
        self.alive = True
        self.view, self.hud_mode = False, "h264"
        self.want_hud_key = False
        self.decoder, self.codec = None, "?"

    def send_text(self, obj):
        self._queue(_ws_frame(json.dumps(obj).encode(), 0x1))

    def send_bin(self, kind, payload, key=False):
        self._queue(_ws_frame(bytes((kind, 1 if key else 0)) + payload, 0x2))

    def _queue(self, frame):
        with self.lock:
            if self.alive:
                self.out.append(frame)
                self.out_bytes += len(frame)

    def pop_all(self):
        with self.lock:
            items, self.out, self.out_bytes = list(self.out), collections.deque(), 0
        return items


# ------------------------------------------------------------------ HTTP server
class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False          # never share the port with another running HUD

    def handle_error(self, request, client_address):
        pass                             # aborted TLS handshakes etc. while the phone connects


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "HUDVision"
    cam = None                           # the PhoneCamera, set on a subclass

    def log_message(self, *args):
        pass

    def _send(self, code, body=b"", ctype="text/plain; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        if u.path == "/favicon.ico":
            self._send(204)
            return
        if u.path not in ("/", "/ws"):
            self._send(404, b"not found")
            return
        if not secrets.compare_digest(q.get("k", ""), self.cam.key):
            self._send(403, "Open the exact link shown on the laptop (scan its QR code).".encode())
            return
        if u.path == "/":
            self._send(200, self.cam.page, "text/html; charset=utf-8")
            return
        key = self.headers.get("Sec-WebSocket-Key")
        if self.headers.get("Upgrade", "").lower() != "websocket" or not key:
            self._send(400, b"websocket expected")
            return
        accept = base64.b64encode(hashlib.sha1((key + WS_GUID).encode()).digest()).decode()
        self.send_response(101, "Switching Protocols")
        self.send_header("Upgrade", "websocket")
        self.send_header("Connection", "Upgrade")
        self.send_header("Sec-WebSocket-Accept", accept)
        self.end_headers()
        self.wfile.flush()
        self.close_connection = True
        self.cam._serve_link(self.connection)

    def do_POST(self):
        self.close_connection = True
        self._send(404, b"not found")


class PhoneCamera:
    """
    Same interface as the HUD's other live sources: read() gives the newest frame.
    read() never ends the stream: if the phone drops out it returns the last frame after
    `timeout` so the HUD stays responsive, and connected() turns False.
    """

    def __init__(self, width=1280, height=720, port=8443, view_width=0, mbps=5.0):
        self.w, self.h, self.view_w = width, height, view_width
        self.key = secrets.token_urlsafe(9)
        self.ip = lan_ip()
        self.port = port
        self.url = f"https://{self.ip}:{port}/?k={self.key}"
        self.page = (PAGE.read_text(encoding="utf-8")
                     .replace("__W__", str(width)).replace("__H__", str(height))
                     .replace("__BITRATE__", str(int(mbps * 1e6)))).encode("utf-8")

        self.cond = threading.Condition()
        self.frame, self.seq, self.read_seq, self.last_t = None, 0, 0, 0.0
        self.frames_in, self.rx_fps, self._rx_t = 0, 0.0, 0.0
        self.hud_fps, self.det_ms = 0.0, 0.0
        self.collect = -1                        # frames saved for training; -1 = collect mode off
        self.marks = 0                           # MARK presses on the phone not yet handled
        self.link, self.codec = None, "-"
        self.link_lock = threading.Lock()

        self.hud_cond = threading.Condition()
        self.hud_img, self.hud_seq = None, 0
        self.hud_sent, self.hud_codec = 0, "-"
        self.running = True

        crt, key = ensure_cert()
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(crt, key)
        handler = type("Handler", (_Handler,), {"cam": self})
        try:
            self.server = _Server(("0.0.0.0", port), handler)
        except OSError as e:
            raise SystemExit(f"Port {port} is busy ({e}). Close the other HUD or use --phone-port.")
        # handshake in the connection's own thread, so a stalled phone never blocks the others
        self.server.socket = ctx.wrap_socket(self.server.socket, server_side=True,
                                             do_handshake_on_connect=False)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        threading.Thread(target=self._hud_loop, daemon=True).start()

    # ---------------------------------------------------------------- connection
    def _serve_link(self, sock):
        link = PhoneLink()
        with self.link_lock:
            if self.link is not None:
                self.link.alive = False          # a reloaded page replaces the old one
            self.link = link
        parser, last_stats = WSParser(), 0.0
        try:
            while self.running and link.alive:
                items = link.pop_all()
                if items:
                    sock.settimeout(10.0)
                    sock.sendall(b"".join(items))
                now = time.time()
                if now - last_stats > 0.5:
                    last_stats = now
                    link.send_text({"t": "stats", "hud_fps": round(self.hud_fps, 1),
                                    "det_ms": round(self.det_ms), "rx_fps": round(self.rx_fps, 1),
                                    "collect": self.collect})
                sock.settimeout(0.004)           # poll: this thread also has to send
                try:
                    data = sock.recv(262144)
                except (socket.timeout, ssl.SSLWantReadError):
                    continue
                if not data:
                    break
                for op, payload in parser.feed(data):
                    if op == 0x8:
                        return
                    if op == 0x9:
                        link._queue(_ws_frame(payload, 0xA))
                    elif op == 0x1:
                        self._on_text(link, payload)
                    elif op == 0x2 and len(payload) > 2:
                        self._on_camera(link, payload)
        except (OSError, ValueError):
            pass
        finally:
            link.alive = False
            with self.link_lock:
                if self.link is link:
                    self.link = None

    def _on_text(self, link, payload):
        try:
            msg = json.loads(payload)
        except ValueError:
            return
        t = msg.get("t")
        if t == "hello":
            link.codec = msg.get("codec", "jpeg")
            link.decoder = CameraDecoder(link.codec) if link.codec in ("h264", "vp8") else None
            self.codec = msg.get("label", link.codec)
            if link.decoder is not None:
                link.send_text({"t": "key"})     # start the stream with a keyframe
        elif t == "view":
            link.hud_mode = "jpeg" if msg.get("codec") == "jpeg" else "h264"
            link.want_hud_key = True
            link.view = bool(msg.get("on"))
        elif t == "hudkey":
            link.want_hud_key = True
        elif t == "mark" and self.collect >= 0:
            with self.cond:
                self.marks += 1

    def _on_camera(self, link, payload):
        kind, key, data = payload[0], payload[1] == 1, payload[2:]
        img = None
        try:
            if kind == CAM_VIDEO and link.decoder is not None:
                img = link.decoder.decode(data, key)
            elif kind == CAM_JPEG:
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        except Exception:                        # corrupt packet: resync on the next keyframe
            if link.decoder is not None:
                link.decoder.waiting_key = True
                link.send_text({"t": "key"})
            return
        if img is None:
            return
        if (img.shape[1], img.shape[0]) != (self.w, self.h):
            img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)
        now = time.time()
        with self.cond:
            self.frame, self.last_t = img, now
            self.seq += 1
            self.frames_in += 1
            if self._rx_t and now > self._rx_t:
                f = 1 / (now - self._rx_t)
                self.rx_fps = 0.9 * self.rx_fps + 0.1 * f if self.rx_fps else f
            self._rx_t = now
            self.cond.notify_all()

    # ---------------------------------------------------------------- camera side
    def read(self, timeout=0.5):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > self.read_seq or not self.running, timeout)
            if self.frame is None:
                return False, None
            self.read_seq = self.seq
            return True, self.frame

    def take_marks(self):
        """MARK presses on the phone since the last call (collect mode)."""
        with self.cond:
            n, self.marks = self.marks, 0
        return n

    def connected(self, within=1.5):
        return time.time() - self.last_t < within

    # ---------------------------------------------------------------- HUD view on the phone
    def viewer_active(self):
        link = self.link
        return link is not None and link.alive and link.view

    def publish_hud(self, img):
        """Offer a finished HUD frame to the phone. `img` must not be modified afterwards."""
        with self.hud_cond:
            self.hud_img = img
            self.hud_seq += 1
            self.hud_cond.notify_all()

    def _hud_loop(self):
        """Encodes HUD frames for the phone on its own thread (never slows the HUD itself)."""
        enc, enc_link, sent_cfg, done = None, None, False, 0
        while self.running:
            with self.hud_cond:
                self.hud_cond.wait_for(lambda: self.hud_seq > done or not self.running, 0.5)
                img, seq = self.hud_img, self.hud_seq
            link = self.link
            if img is None or seq == done or link is None or not link.view:
                if link is None or not link.view:
                    enc = None                   # next view session starts with a fresh stream
                continue
            done = seq
            if link.out_bytes > 400_000:
                continue                         # network behind: skip this frame, before encoding
            h, w = img.shape[:2]
            if self.view_w and w > self.view_w:
                w, h = self.view_w, int(round(h * self.view_w / w))
            w, h = w - w % 2, h - h % 2
            try:
                if link.hud_mode == "jpeg":
                    small = img if (w, h) == img.shape[1::-1] else cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
                    link.send_bin(HUD_JPEG, cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
                    self.hud_codec = "JPEG"
                else:
                    if enc is None or enc_link is not link or (enc.w, enc.h) != (w, h):
                        enc, enc_link, sent_cfg = HudEncoder(w, h), link, False
                        link.want_hud_key = False
                        self.hud_codec = "H.264 " + ("NVENC" if enc.name == "h264_nvenc" else "x264")
                    force, link.want_hud_key = link.want_hud_key, False
                    for data, key in enc.encode(img, force_key=force):
                        if key and not sent_cfg:
                            link.send_text({"t": "hudcfg", "codec": _codec_string(data) or "avc1.640033",
                                            "w": w, "h": h})
                            sent_cfg = True
                        if sent_cfg:
                            link.send_bin(HUD_VIDEO, data, key)
            except Exception:
                link.hud_mode = "jpeg"           # no usable H.264 encoder: fall back to JPEG
                continue
            self.hud_sent += 1

    def release(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()
        with self.hud_cond:
            self.hud_cond.notify_all()
        link = self.link
        if link is not None:
            link.alive = False
        self.server.shutdown()
        self.server.server_close()
