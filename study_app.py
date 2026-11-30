#!/usr/bin/env python3
"""
Study app: the flashcard app and the question-bank app in one web page
----------------------------------------------------------------------
Runs study_flashcards.py and study_questions.py together on one port, with a
"Flashcards | Questions" switch in the header:

    python study_app.py                       # http://localhost:8000
    python study_app.py --port 9000 --llm http://localhost:11434

    http://localhost:8000/cards/        flashcards (Review and Batch -> bank tabs)
    http://localhost:8000/questions/    questions  (Review and Batch -> bank tabs)

Run `python catalog_books.py` first, so there is a library of books to write from.
Both apps keep working on their own too (python study_flashcards.py / python study_questions.py).
This file only routes requests to them; nothing here changes how they work. Bank builds started in
either app run in the background and keep going while you switch.
"""

import argparse
import os
import sys
import time
from http.server import ThreadingHTTPServer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)
try:
    import llm
    import study_flashcards as rf
    import study_questions as rq
except ImportError as _ex:  # pragma: no cover
    sys.exit(f"study_app.py needs study_flashcards.py, study_questions.py, library.py and llm.py in the same folder: {_ex}")

MOUNTS = {"cards": "Flashcards", "questions": "Questions"}

SWITCH_CSS = """<style>
.appswitch{display:flex;background:var(--chip);border-radius:9px;padding:3px}
.appswitch a{padding:5px 12px;border-radius:7px;font-size:14px;color:var(--ink);text-decoration:none}
.appswitch a:hover{color:var(--accent)}
.appswitch a.on{background:var(--panel);box-shadow:var(--shadow);font-weight:650}
</style>
</head>"""


def mounted_page(html, name, title):
    """One app's page, adjusted to live under /<name>/: its calls to the server become relative
    ('/api/x' -> 'api/x', so they go to /<name>/api/x) and the header gets the app switch."""
    current = ' class="on" aria-current="page"'
    switch = "".join(f'<a href="../{key}/"{current if key == name else ""}>{label}</a>' for key, label in MOUNTS.items())
    switch += '<a href="../site/" target="_blank" rel="noopener" title="Open the static practice &amp; test website (docs/)">Practice site ↗</a>'
    html = html.replace("'/api/", "'api/").replace('"/qcard.', '"qcard.').replace('"/library_ui.js"', '"library_ui.js"')
    html = html.replace(f"<h1>📚 {title}</h1>", f'<h1>📚 Study</h1><nav class="appswitch" aria-label="App">{switch}</nav>', 1)
    html = html.replace("</head>", SWITCH_CSS, 1)
    return html.replace("<title>Study Flashcards</title>", "<title>Study: Flashcards</title>") \
               .replace("<title>Study Questions</title>", "<title>Study: Questions</title>")


PAGES = {}


SITE_TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8",
    ".csv": "text/csv; charset=utf-8", ".txt": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml", ".png": "image/png", ".ico": "image/x-icon",
}
DOCS_DIR = os.path.abspath(os.path.join(APP_DIR, "docs"))


class Handler(rq.Handler):
    """Sends /cards/... to the flashcard app, /questions/... to the question app, and /site/... to docs/."""
    server_version = "StudyApp/1.0"

    def _serve_site(self, rel):
        rel = rel.split("?", 1)[0].lstrip("/") or "index.html"
        full = os.path.abspath(os.path.join(DOCS_DIR, rel))
        if os.path.commonpath([full, DOCS_DIR]) != DOCS_DIR or not os.path.isfile(full):
            return self._send(404, {"error": "not found"})
        ext = os.path.splitext(full)[1].lower()
        with open(full, "rb") as fh:
            return self._send(200, fh.read(), SITE_TYPES.get(ext, "application/octet-stream"))

    def _route(self):
        """-> (app handler class or None, path inside that app). Redirects bare paths."""
        parts = self.path.split("?", 1)
        path, query = parts[0], ("?" + parts[1] if len(parts) > 1 else "")
        if path in ("/", "/index.html"):
            self._redirect("/cards/")
            return None, None
        if path == "/site":
            self._redirect("/site/")
            return None, None
        if path.startswith("/site/"):
            return "site", path[6:] + query
        for name in MOUNTS:
            if path == "/" + name:
                self._redirect(f"/{name}/")
                return None, None
            if path.startswith(f"/{name}/"):
                return name, path[len(name) + 1:] + query
        self._send(404, {"error": "not found"})
        return None, None

    def _redirect(self, to):
        self.send_response(302)
        self.send_header("Location", to)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        name, inner = self._route()
        if not name:
            return
        if name == "site":
            return self._serve_site(inner)
        if inner.split("?")[0] in ("/", "/index.html"):
            return self._send(200, PAGES[name], "text/html; charset=utf-8")
        self.path = inner
        return (rf.Handler if name == "cards" else rq.Handler).do_GET(self)

    def do_POST(self):
        name, inner = self._route()
        if not name:
            return
        self.path = inner
        return (rf.Handler if name == "cards" else rq.Handler).do_POST(self)


def main():
    ap = argparse.ArgumentParser(description="Flashcards and questions from your PDF books in one web page (run catalog_books.py first). "
                                 "Bank commands stay with each app: study_flashcards.py bank / study_questions.py bank.")
    ap.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0 = whole LAN)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--llm", default=None, help="LLM base URL (default: auto-detect localhost:18982)")
    ap.add_argument("--think", action="store_true", help="allow the model's thinking mode (off by default)")
    args = ap.parse_args()
    base = rf.normalize_base(args.llm) if args.llm else None
    Handler.default_llm = rf.Handler.default_llm = rq.Handler.default_llm = base
    llm.THINKING = args.think
    rf.migrate_legacy_bank()
    rf.migrate_legacy_bank(rq.LEGACY_BANK, rq.DEFAULT_BANK)
    rf.refresh_manifests()
    PAGES["cards"] = mounted_page(rf.INDEX_HTML, "cards", "Study Flashcards")
    PAGES["questions"] = mounted_page(rq.INDEX_HTML, "questions", "Study Questions")
    found = rf.detect_llm(base)
    print(f"LLM: {found or 'not reachable yet (set it in the UI Settings)'}")
    print(f"Thinking mode: {'on' if llm.THINKING else 'off'}")
    rf.print_library_status()
    print(f".apkg export: {'enabled' if rf.genanki else 'disabled (pip install genanki) - .txt export still works'}")
    print(f"Open http://localhost:{args.port}  ->  Flashcards: /cards/   Questions: /questions/   Site: /site/   (started {time.strftime('%H:%M')})")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
