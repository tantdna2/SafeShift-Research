"""Loopback-only CT3-M2 HTTP transport with a fixed local API."""

from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import re
import secrets
import socket
from time import monotonic

from safeshift.evaluation import ct3_audit as audit
from safeshift.evaluation import ct3_ui as ui
from safeshift.evaluation.ct3_ui_assets import content_security_policy, render_html

LOOPBACK = "127.0.0.1"
GET_ENDPOINTS = frozenset({"/", "/favicon.ico", "/api/state"})
POST_SCHEMAS = {
    "/api/verify": frozenset(),
    "/api/export-bundle": frozenset(),
    "/api/append-decision": ui.REVIEW_FIELDS,
}
MAX_BODY = 8192
SHUTDOWN_DRAIN_BYTES = 65536
SHUTDOWN_DRAIN_SECONDS = 0.10
SHUTDOWN_RECV_TIMEOUT = 0.05


def validate_bind_host(host):
    if host != LOOPBACK:
        raise audit.AuditError("NON_LOOPBACK_BIND_FORBIDDEN", status="SECURITY_REJECTED")


class _Handler(BaseHTTPRequestHandler):
    def setup(self):
        self.request.settimeout(5)
        super().setup()

    def log_message(self, *args):
        # Request targets and headers may originate outside the local app.
        pass

    def _single(self, name):
        fields = self.headers.get_all(name, ())
        return fields[0] if len(fields) == 1 else None

    def _reply(self, status, data=b"", content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Security-Policy", content_security_policy(live=True))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.close_connection = True
        if status != 204:
            self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)
        self.wfile.flush()

    def _json(self, status, value):
        self._reply(status, audit.canonical_bytes(value))

    def _reject(self, status, code, *, label="SECURITY_REJECTED", **details):
        self._json(status, {"status": label, "code": code, **details})

    def parse_request(self):
        if not super().parse_request():
            return False
        if self._single("Host") != self.server.authority:
            self._reject(403, "INVALID_HOST_HEADER")
        elif self.command not in ("GET", "POST"):
            self._reject(405, "METHOD_NOT_ALLOWED")
        else:
            # BaseHTTPRequestHandler normalizes leading slashes. Match the raw target.
            target = self.requestline.split()[1]
            allowed = GET_ENDPOINTS if self.command == "GET" else POST_SCHEMAS
            if target in allowed:
                return True
            self._reject(404, "ENDPOINT_NOT_FOUND")
        return False

    def do_GET(self):
        if self.path == "/favicon.ico":
            self._reply(204)
            return
        model = self.server.session.state()
        if self.path == "/api/state":
            self._json(200, model)
        else:
            html = render_html(model, csrf_token=self.server.csrf_token)
            self._reply(200, html.encode("utf-8"), "text/html; charset=utf-8")

    def _read_post(self):
        if self._single("Origin") != "http://" + self.server.authority:
            self._reject(403, "INVALID_ORIGIN_HEADER")
            return None
        fetch_site = self.headers.get_all("Sec-Fetch-Site", ())
        if fetch_site and fetch_site not in (["same-origin"], ["none"]):
            self._reject(403, "CROSS_SITE_REQUEST_FORBIDDEN")
            return None
        token = (self._single("X-SafeShift-CSRF") or "").encode("utf-8")
        if not compare_digest(token, self.server.csrf_token.encode("ascii")):
            self._reject(403, "INVALID_CSRF_TOKEN")
            return None
        media_type = self._single("Content-Type") or ""
        if not re.fullmatch(r'application/json(?:[ \t]*;[ \t]*charset=(?:utf-8|"utf-8"))?',
                            media_type, re.IGNORECASE):
            self._reject(415, "INVALID_CONTENT_TYPE")
            return None
        length = self._single("Content-Length")
        if "Transfer-Encoding" in self.headers or length is None or not re.fullmatch(r"[0-9]+", length):
            self._reject(400, "REQUEST_BODY_INVALID_OR_TOO_LARGE")
            return None
        digits = length.lstrip("0") or "0"
        if len(digits) > 4 or int(digits) > MAX_BODY:
            self._reject(413, "REQUEST_BODY_INVALID_OR_TOO_LARGE")
            return None
        size = int(digits)
        try:
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise audit.AuditError("INVALID_REQUEST_JSON")
            payload = audit._parse(raw, "INVALID_REQUEST_JSON")
        except (audit.AuditError, OSError):
            self._reject(400, "INVALID_REQUEST_JSON")
            return None
        if (not isinstance(payload, dict) or payload.keys() != POST_SCHEMAS[self.path]
                or any(not isinstance(value, str) for value in payload.values())):
            self._reject(400, "INVALID_PAYLOAD_SCHEMA")
            return None
        return payload

    def do_POST(self):
        payload = self._read_post()
        if payload is None:
            return
        session = self.server.session
        if self.path == "/api/verify":
            self._json(200, session.state())
            return
        try:
            if self.path == "/api/append-decision":
                event = session.append_decision(payload)
                self._json(201, {"status": "REVIEW_APPENDED", "event": event})
            else:
                bundle = session.export_live()
                self._json(201, {"status": "BUNDLE_EXPORTED", "bundle": bundle})
        except audit.AuditError as error:
            details = {}
            if error.code in (ui.PERSISTED_ERROR, "REVIEW_APPENDED_HEAD_RECEIPT_VERIFICATION_FAILED"):
                details = {"event_persisted": True, "retry_forbidden": True}
            elif error.code == "REVIEW_WRITE_OUTCOME_UNCERTAIN":
                details = {"retry_forbidden": True}
            status = 409
            if error.status == "ACCESS_DENIED":
                status = 403
            elif error.code in ("INVALID_REVIEW_PAYLOAD", "UNKNOWN_AUDIT_CASE_ID"):
                status = 400
            self._reject(status, error.code, label=error.status, **details)
        except OSError:
            self._reject(409, "LOCAL_IO_ERROR", label="INTEGRITY_HALT")


class CT3UIServer(ThreadingHTTPServer):
    def __init__(self, session, host=LOOPBACK, port=8765):
        validate_bind_host(host)
        super().__init__((host, port), _Handler)
        try:
            self.session = session
            self.csrf_token = secrets.token_urlsafe(32)
            self.authority = f"{LOOPBACK}:{self.server_port}"
            session.prepare_live()
        except BaseException:
            self.server_close()
            raise

    def shutdown_request(self, request):
        try:
            try:
                request.shutdown(socket.SHUT_WR)
            except OSError:
                pass

            # Unread receive data can turn close into a TCP reset on Windows.
            deadline = monotonic() + SHUTDOWN_DRAIN_SECONDS
            remaining = SHUTDOWN_DRAIN_BYTES
            while remaining:
                time_left = deadline - monotonic()
                if time_left <= 0:
                    break
                request.settimeout(min(SHUTDOWN_RECV_TIMEOUT, time_left))
                chunk = request.recv(min(4096, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:
            pass
        finally:
            self.close_request(request)
