#!/usr/bin/env python3
"""Static file server with HTTP Range support, for the Yuheng viewer.

Python's `http.server` does not implement Range requests, so <video> can load
but cannot seek. This small server adds single-range 206 responses, which lets
the viewer's chart playhead scrub the 20 fps clips.

Usage:
  python3 tools/serve_range.py --dir results/yuheng_reward_viewer --port 8765
"""
from __future__ import annotations

import argparse
import email.utils
import mimetypes
import os
import posixpath
import re
import shutil
import urllib.parse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class RangeHandler(SimpleHTTPRequestHandler):
    server_version = "YuhengViewer/1.0"

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", ""):
            self.send_response(302)
            self.send_header("Location", "/index.html")
            self.end_headers()
            return
        path = self.translate_path(self.path)
        if os.path.isdir(path):
            return super().do_GET()
        if not os.path.isfile(path):
            return super().do_GET()
        rng = self.headers.get("Range")
        if not rng:
            return super().do_GET()
        self._serve_range(Path(path), rng)

    def _serve_range(self, path: Path, rng: str) -> None:
        size = path.stat().st_size
        m = RANGE_RE.match(rng.strip())
        if not m:
            return self._serve_full(path)
        a, b = m.groups()
        if a == "" and b == "":
            return self._serve_full(path)
        if a == "":
            n = int(b)
            if n <= 0:
                return self._range_not_satisfiable(size)
            start = max(0, size - n)
            end = size - 1
        else:
            start = int(a)
            end = int(b) if b != "" else size - 1
        if start >= size or start > end:
            return self._range_not_satisfiable(size)
        end = min(end, size - 1)
        length = end - start + 1
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(length))
        self.send_header("Last-Modified", self.date_time_string(path.stat().st_mtime))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as f:
            f.seek(start)
            shutil.copyfileobj(f, self.wfile, length=1024 * 256)

    def _serve_full(self, path: Path) -> None:
        self.send_response(200)
        self.send_header("Content-Type", self.guess_type(str(path)))
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Last-Modified", self.date_time_string(path.stat().st_mtime))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as f:
            shutil.copyfileobj(f, self.wfile, length=1024 * 256)

    def _range_not_satisfiable(self, size: int) -> None:
        self.send_response(416)
        self.send_header("Content-Range", f"bytes */{size}")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def end_headers(self) -> None:
        # Advertise range support on full and 206 responses.
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/yuheng_reward_viewer",
                    help="directory to serve")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    root = Path(args.dir).resolve()
    if not (root / "index.html").is_file():
        raise SystemExit(f"index.html not found under {root}")
    mimetypes.add_type("video/webm", ".webm")
    mimetypes.add_type("video/mp4", ".mp4")
    handler = partial(RangeHandler, directory=str(root))
    httpd = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Yuheng viewer: http://{args.host}:{args.port}/", flush=True)
    print(f"serving {root}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
