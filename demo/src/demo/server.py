"""Local web server of the feed demo (standard library + numpy). Usage:

python -m src.demo.server --bundle outputs/demo_bundle

The browser keeps the clicks made in the demo and sends them with each request; nothing is stored here.
"""

import argparse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import webbrowser

from src.demo.engine import Demo

HERE = Path(__file__).resolve().parent
STATIC = {"/": ("static/index.html", "text/html; charset=utf-8"),
          "/app.js": ("static/app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("static/style.css", "text/css; charset=utf-8")}
STATIC |= {f"/fonts/{path.name}": (f"static/fonts/{path.name}", "font/woff2")
           for path in (HERE / "static/fonts").glob("*.woff2")}
MAX_CLICKS = 200
MAX_BODY = 100_000


class BadRequest(ValueError):
    pass


class App:
    def __init__(self, bundle):
        self.demo = Demo(bundle)
        self.pool = set(self.demo.pool)

    def items(self, indices):
        return [{"id": i, **{k: self.demo.news[i][k] for k in ("title", "abstract", "category")}} for i in indices]

    def topics_of(self, indices):
        return Counter(self.demo.news[i]["category"] for i in indices).most_common()

    def init(self):
        readers = [{**{k: item[k] for k in ("key", "kind", "topic", "user", "in_training")},
                    "count": len(item["history"]), "topics": self.topics_of(item["history"])}
                   for item in self.demo.meta["readers"]]
        return {"version": self.demo.meta["version"], "topics": self.demo.meta["topics"], "readers": readers,
                "pool": len(self.pool)}

    def page(self, body):
        """The feed of one reader after the clicks made in the demo."""
        base = self.demo.readers.get(body.get("reader") if isinstance(body.get("reader"), str) else None)
        if base is None:
            raise BadRequest("unknown reader")
        clicks = body.get("clicks", [])
        if not isinstance(clicks, list) or len(clicks) > MAX_CLICKS or any(type(i) is not int for i in clicks):
            raise BadRequest("invalid clicks")
        if not self.pool.issuperset(clicks):
            raise BadRequest("clicked news is not a candidate")
        feed = self.demo.feed(base.click(clicks))
        before = self.demo.feed(base) if clicks else feed
        return {"feed": self.items(feed), "history": self.items(base.history), "clicked": self.items(clicks),
                "now": self.topics_of(feed), "before": self.topics_of(before)}

    def topic(self, name):
        if name not in {topic["id"] for topic in self.demo.meta["topics"]}:
            raise BadRequest("unknown topic")
        return self.items(self.demo.topic(name))


def handler(app):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, body, kind="application/json; charset=utf-8"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def answer(self, make):
            try:
                self.reply(200, json.dumps(make(), ensure_ascii=False, allow_nan=False).encode())
            except (BadRequest, json.JSONDecodeError, UnicodeDecodeError) as error:
                self.reply(400, json.dumps({"error": str(error)}).encode())

        def body(self):
            length = self.headers.get("Content-Length", "")
            if not length.isdecimal() or not 0 < int(length) <= MAX_BODY:
                raise BadRequest("invalid body size")
            value = json.loads(self.rfile.read(int(length)))
            if not isinstance(value, dict):
                raise BadRequest("expected an object")
            return value

        def do_GET(self):
            path = self.path.split("?")[0]
            if path in STATIC:
                name, kind = STATIC[path]
                self.reply(200, (HERE / name).read_bytes(), kind)
            elif path == "/api/init":
                self.answer(app.init)
            elif path.startswith("/api/topic/"):
                self.answer(lambda: app.topic(path.rsplit("/", 1)[1]))
            else:
                self.reply(404, b"{}")

        def do_POST(self):
            if self.path == "/api/page":
                self.answer(lambda: app.page(self.body()))
            else:
                self.reply(404, b"{}")

        def log_message(self, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8050)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(App(args.bundle)))
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Demo đang chạy tại {url}\nĐóng cửa sổ này hoặc bấm Ctrl+C để dừng.", flush=True)
    if not args.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
