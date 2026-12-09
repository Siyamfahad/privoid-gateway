"""Transparent recording proxy between privoid-gateway and its model backend.

Used only to record the README demo. It forwards every request unchanged to the
backend llama-server and appends what the backend *received* (the redacted prompt)
and each streamed delta it *sent back* (still containing placeholders) to a JSONL file.

Standard library only.
"""

from __future__ import annotations

import http.client
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM_HOST = os.environ.get("UPSTREAM_HOST", "local-llm")
UPSTREAM_PORT = int(os.environ.get("UPSTREAM_PORT", "8083"))
LISTEN_PORT = int(os.environ.get("LISTEN_PORT", "8090"))
LOG_PATH = os.environ.get("CAPTURE_LOG", "/demo/out/upstream.jsonl")

_lock = threading.Lock()
_HOP_HEADERS = {"host", "content-length", "connection", "transfer-encoding", "keep-alive"}


def _log(record: dict) -> None:
    with _lock, open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"  # close-delimited responses: simple and safe for streaming

    def log_message(self, fmt: str, *args) -> None:  # quiet access log
        pass

    def do_GET(self) -> None:
        self._forward("GET")

    def do_POST(self) -> None:
        self._forward("POST")

    def _forward(self, method: str) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        is_chat = self.path.rstrip("/").endswith("/chat/completions")
        req_id = f"{time.time():.6f}"

        if is_chat and body:
            try:
                req = json.loads(body)
                _log(
                    {
                        "kind": "request",
                        "id": req_id,
                        "t": time.time(),
                        "model": req.get("model"),
                        "stream": bool(req.get("stream")),
                        "messages": req.get("messages"),
                    }
                )
            except ValueError:
                pass

        headers = {k: v for k, v in self.headers.items() if k.lower() not in _HOP_HEADERS}
        conn = http.client.HTTPConnection(UPSTREAM_HOST, UPSTREAM_PORT, timeout=300)
        try:
            conn.request(method, self.path, body=body, headers=headers)
            resp = conn.getresponse()
        except OSError as exc:
            self.send_error(502, f"capture-proxy upstream error: {exc}")
            return

        self.send_response(resp.status)
        for key, value in resp.getheaders():
            if key.lower() not in _HOP_HEADERS:
                self.send_header(key, value)
        self.send_header("Connection", "close")
        self.end_headers()

        is_sse = "event-stream" in (resp.getheader("Content-Type") or "")
        collected: list[bytes] = []
        while True:
            line = resp.readline()  # http.client undoes chunked transfer encoding
            if not line:
                break
            self.wfile.write(line)
            self.wfile.flush()
            if not is_chat:
                continue
            if is_sse:
                text = line.decode("utf-8", "replace").strip()
                if text.startswith("data:"):
                    payload = text[5:].strip()
                    if payload and payload != "[DONE]":
                        try:
                            delta = (
                                json.loads(payload)["choices"][0].get("delta", {}).get("content")
                            )
                        except (ValueError, KeyError, IndexError, TypeError):
                            delta = None
                        if delta:
                            _log({"kind": "chunk", "id": req_id, "t": time.time(), "text": delta})
            else:
                collected.append(line)
        conn.close()

        if is_chat and not is_sse and collected:
            try:
                content = json.loads(b"".join(collected))["choices"][0]["message"]["content"]
                _log({"kind": "response", "id": req_id, "t": time.time(), "text": content})
            except (ValueError, KeyError, IndexError, TypeError):
                pass


if __name__ == "__main__":
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    print(
        f"capture-proxy :{LISTEN_PORT} -> {UPSTREAM_HOST}:{UPSTREAM_PORT}, log {LOG_PATH}",
        flush=True,
    )
    ThreadingHTTPServer(("0.0.0.0", LISTEN_PORT), ProxyHandler).serve_forever()  # noqa: S104 (in-container only)
