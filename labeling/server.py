"""Local server for the labelling page: serves <dir>/site and keeps the labels in <dir>/labels.json.
Nothing leaves the machine.

  GET  /api/labels        all labels so far, {id: label}
  POST /api/labels/<id>   save one label (JSON body), written to disk at once

usage: python labeling/server.py --dir my-labels [--port 8765]
"""

from __future__ import annotations

import argparse
import json
import os
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

LOCK = threading.Lock()
SITE = STORE = Path(".")


def load():
    return json.loads(STORE.read_text()) if STORE.exists() else {}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(SITE), **k)

    def log_message(self, fmt, *args):  # quiet: only saves are printed
        pass

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/labels"):
            with LOCK:
                return self._json(200, load())
        return super().do_GET()

    def do_POST(self):
        if not self.path.startswith("/api/labels/"):
            return self._json(404, {"error": "unknown"})
        tid = self.path.rsplit("/", 1)[-1]
        if not tid.replace("_", "").replace("-", "").isalnum():
            return self._json(400, {"error": "bad id"})
        n = int(self.headers.get("Content-Length") or 0)
        try:
            doc = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return self._json(400, {"error": "bad json"})
        with LOCK:
            data = load()
            data[tid] = doc
            tmp = STORE.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
            os.replace(tmp, STORE)
        done = sum(1 for d in data.values() if d.get("status") in ("approved", "corrected"))
        print(f"saved {tid}: {doc.get('status')}  (done {done}, total labels {len(data)})", flush=True)
        return self._json(200, {"ok": True})


def main() -> None:
    global SITE, STORE
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="folder made by make_tasks.py: site/ inside, labels.json is written next to it")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    SITE, STORE = Path(args.dir) / "site", Path(args.dir) / "labels.json"
    print(f"labelling page: http://localhost:{args.port}/  (labels -> {STORE})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
