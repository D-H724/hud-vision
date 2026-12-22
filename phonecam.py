"""
Phone camera over Wi-Fi with nothing installed on the phone.

The laptop serves one web page over HTTPS. Opened in the phone's own browser (Chrome or
Samsung Internet), the page uses the phone's built-in camera and posts JPEG frames back to
the laptop, where the HUD runs on the GPU. The page can also show the finished HUD full-screen
on the phone (for a phone-in-helmet setup).

Browsers only allow camera access on HTTPS pages, so a self-signed certificate is created once
in .phonecam/. A random key in the link (and its QR code) keeps other devices on the same
network from sending frames or watching the HUD.
"""
import datetime
import json
import secrets
import socket
import ssl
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
MAX_UPLOAD = 8_000_000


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


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False          # never share the port with another running HUD

    def handle_error(self, request, client_address):
        pass                             # aborted TLS handshakes etc. while the phone connects


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"        # keep-alive: one TLS handshake, then frame after frame
    server_version = "HUDVision"
    cam = None                           # the PhoneCamera, set on a subclass

    def log_message(self, *args):
        pass

    def _send(self, code, body=b"", ctype="text/plain; charset=utf-8", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _query(self):
        u = urlparse(self.path)
        return u.path, {k: v[0] for k, v in parse_qs(u.query).items()}

    def _authorised(self, q):
        if secrets.compare_digest(q.get("k", ""), self.cam.key):
            return True
        self._send(403, "Open the exact link shown on the laptop (scan its QR code).".encode())
        return False

    def do_GET(self):
        path, q = self._query()
        if path == "/":
            if self._authorised(q):
                self._send(200, self.cam.page, "text/html; charset=utf-8")
        elif path == "/hud.jpg":
            if self._authorised(q):
                try:
                    after = int(q.get("after", "0"))
                except ValueError:
                    after = 0
                data, seq = self.cam._hud_jpeg(after)
                if data is None:
                    self._send(204)
                else:
                    self._send(200, data, "image/jpeg", {"X-Seq": str(seq)})
        elif path == "/favicon.ico":
            self._send(204)
        else:
            self._send(404, b"not found")

    def do_POST(self):
        path, q = self._query()
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if path != "/frame" or not 0 < n <= MAX_UPLOAD:
            self.close_connection = True          # body not read: this connection is spent
            self._send(400 if path == "/frame" else 404)
            return
        body = self.rfile.read(n)
        if not self._authorised(q):
            return
        self.cam._push(body, q.get("s", ""), q.get("n", ""))
        self._send(200, json.dumps(self.cam.status()).encode(), "application/json")


class PhoneCamera:
    """
    Same interface as the HUD's other live sources: read() gives the newest frame.
    read() never ends the stream: if the phone drops out it returns the last frame after
    `timeout` so the HUD stays responsive, and connected() turns False.
    """

    def __init__(self, width=1280, height=720, port=8443, view_width=1280, quality=0.85):
        self.w, self.h, self.view_w = width, height, view_width
        self.key = secrets.token_urlsafe(9)
        self.ip = lan_ip()
        self.port = port
        self.url = f"https://{self.ip}:{port}/?k={self.key}"
        self.page = (PAGE.read_text(encoding="utf-8")
                     .replace("__W__", str(width)).replace("__H__", str(height))
                     .replace("__Q__", f"{quality:.2f}")).encode("utf-8")

        self.cond = threading.Condition()
        self.frame, self.seq, self.read_seq, self.last_t = None, 0, 0, 0.0
        self.session, self.last_n = "", -1
        self.frames_in, self.rx_fps, self._rx_t = 0, 0.0, 0.0
        self.hud_fps = 0.0

        self.hud_cond = threading.Condition()
        self.hud_img, self.hud_seq, self.hud_cache = None, 0, None
        self.view_t, self.hud_sent = 0.0, 0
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
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    # ---------------------------------------------------------------- camera side
    def _push(self, data, session, n):
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return
        if (img.shape[1], img.shape[0]) != (self.w, self.h):
            img = cv2.resize(img, (self.w, self.h), interpolation=cv2.INTER_AREA)
        try:
            n = int(n)
        except ValueError:
            n = None
        now = time.time()
        with self.cond:
            if n is not None:
                if session == self.session and n <= self.last_n:
                    return                        # arrived after a newer frame: drop it
                self.session, self.last_n = session, n
            self.frame, self.last_t = img, now
            self.seq += 1
            self.frames_in += 1
            if self._rx_t:
                dt = now - self._rx_t
                if dt > 0:
                    self.rx_fps = 0.9 * self.rx_fps + 0.1 / dt if self.rx_fps else 1 / dt
            self._rx_t = now
            self.cond.notify_all()

    def read(self, timeout=0.5):
        with self.cond:
            self.cond.wait_for(lambda: self.seq > self.read_seq or not self.running, timeout)
            if self.frame is None:
                return False, None
            self.read_seq = self.seq
            return True, self.frame

    def connected(self, within=1.5):
        return time.time() - self.last_t < within

    def status(self):
        return {"hud_fps": round(self.hud_fps, 1), "rx_fps": round(self.rx_fps, 1)}

    # ---------------------------------------------------------------- HUD view on the phone
    def viewer_active(self):
        return time.time() - self.view_t < 2.0

    def publish_hud(self, img):
        """Offer a finished HUD frame to the phone. `img` must not be modified afterwards."""
        with self.hud_cond:
            self.hud_img, self.hud_cache = img, None
            self.hud_seq += 1
            self.hud_cond.notify_all()

    def _hud_jpeg(self, after, timeout=1.0):
        self.view_t = time.time()
        with self.hud_cond:
            self.hud_cond.wait_for(lambda: self.hud_seq > after or not self.running, timeout)
            img, seq, cache = self.hud_img, self.hud_seq, self.hud_cache
        if img is None or seq <= after:
            return None, seq
        if cache is not None and cache[0] == seq:
            data = cache[1]
        else:                                     # encode here, off the HUD's render thread
            h, w = img.shape[:2]
            if w > self.view_w:
                img = cv2.resize(img, (self.view_w, int(round(h * self.view_w / w))),
                                 interpolation=cv2.INTER_AREA)
            data = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
            with self.hud_cond:
                if self.hud_seq == seq:
                    self.hud_cache = (seq, data)
        self.hud_sent += 1
        return data, seq

    def release(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()
        with self.hud_cond:
            self.hud_cond.notify_all()
        self.server.shutdown()
        self.server.server_close()
