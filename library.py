#!/usr/bin/env python3
"""
The PDF library: shared by catalog_books.py (which builds it) and the study apps (which read it).

    books/                     your PDFs (subfolders are fine)
    library/
      catalog.json             the catalog: books, chunks (summary, key terms, category), categories
      catalog.md               the same, readable (written by catalog_books.py)
      text/<book>.json         the text of every page, extracted once and reused
      usage.json               how often each chunk has been used to write cards / questions

A "chunk" is a run of consecutive pages (about 6,000 characters, cut at chapter and section starts
where the PDF has a table of contents). Chunks are what the LLM reads and summarises when cataloguing,
what categories are assigned to, and what each batch of cards or questions is written from.

The apps find text in the library two ways:
  * by category: the least-used chunk of that category (so, over many batches, every part of every
    book gets used);
  * by search: a BM25 keyword index over every page (used for custom topics and for the fact-check's
    "second look" across all books).

Requirements: Python 3.8+. Text extraction uses PyMuPDF if installed (best), else poppler's
`pdftotext` if it's on the PATH, else pypdf (pip install pypdf). The table of contents and printed page
numbers come from PyMuPDF or pypdf.
"""

import base64
import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import threading
import time
from collections import Counter, defaultdict

try:
    import pymupdf as fitz  # PyMuPDF, optional
except ImportError:  # pragma: no cover
    try:
        import fitz  # older PyMuPDF
    except ImportError:
        fitz = None
try:
    import pypdf
except ImportError:  # pragma: no cover
    pypdf = None

APP_DIR = os.path.dirname(os.path.abspath(__file__))
BOOKS_DIR = os.path.join(APP_DIR, "books")
LIB_DIR = os.path.join(APP_DIR, "library")
CATALOG_VERSION = 1

# Default sizes (characters; ~4 characters per token)
CHUNK_CHARS = 6000        # target size of a chunk
SKIP_TITLES = re.compile(r"^\s*(\d+\s*)?(index|subject index|author index|bibliography|references|contents|table of contents|"
                         r"acknowledge?ments?|copyright|about the authors?|list of (figures|tables)|dedication|"
                         r"cover|title page|half title)\s*$", re.I)


def slug(text, n=40):
    return re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")[:n].strip("-") or "book"


def file_sha1(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def engines():
    """Which PDF tools are available: text engine and outline engine."""
    text = "pymupdf" if fitz else ("pdftotext" if shutil.which("pdftotext") else ("pypdf" if pypdf else None))
    toc = "pymupdf" if fitz else ("pypdf" if pypdf else None)
    return text, toc


# ----------------------------------------------------------------------------
# Text extraction
# ----------------------------------------------------------------------------
_MATH_CHARS = re.compile(r"[∑∫√∂±≤≥≠≈∞αβγδεζηθλμπρσφψωΔΣΩ×÷∈∉⊂⊃∪∩→←↔]")
_BROKEN_GLYPHS = re.compile(r"[\ufffd\ue000-\uf8ff]")


def _page_vision_reason(fitz_page, raw_text):
    """Heuristic (PyMuPDF): why a page would benefit from vision OCR, or '' if normal text is fine."""
    stripped = (raw_text or "").strip()
    imgs = fitz_page.get_images(full=False) or []
    drawings = fitz_page.get_drawings() or []
    if len(stripped) < 40:
        return "scanned" if (imgs or len(drawings) >= 5) else ""  # skip genuinely blank pages
    if len(_BROKEN_GLYPHS.findall(raw_text)) >= 2:
        return "garbled math"
    lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
    short_lines = sum(1 for l in lines if len(l) <= 4)
    if len(lines) >= 12 and short_lines >= 10 and (short_lines / len(lines)) >= 0.30:
        return "equations/layout"
    if len(_MATH_CHARS.findall(raw_text)) >= 6:
        return "equations"
    try:
        tabs = fitz_page.find_tables()
        if tabs and tabs.tables:
            return "table"
    except Exception:
        pass
    try:
        p_area = max(1.0, abs(fitz_page.rect.width * fitz_page.rect.height))
        for im in imgs:
            for rect in fitz_page.get_image_rects(im[0]):
                if abs(rect.width * rect.height) / p_area >= 0.18:
                    return "figure/image"
    except Exception:
        pass
    return ""


def detect_vision_pages(path, mode="smart"):
    """Return {page_n: reason} for pages that should be transcribed by a vision LLM.
    mode: 'off' | 'smart' (scanned + tables/equations/figures) | 'all' (every non-blank page).
    Requires PyMuPDF."""
    if not fitz or mode == "off" or not path or not os.path.isfile(path):
        return {}
    out = {}
    doc = fitz.open(path)
    try:
        for i, p in enumerate(doc):
            raw = p.get_text("text") or ""
            if mode == "all":
                if len(raw.strip()) >= 10 or (p.get_images(full=False) or []) or len(p.get_drawings() or []) >= 5:
                    out[i + 1] = "all"
            else:
                why = _page_vision_reason(p, raw)
                if why:
                    out[i + 1] = why
    finally:
        doc.close()
    return out


def render_page_b64(path, page_n, max_dim=1400):
    """Render 1-based PDF page to a base64 JPEG (resized to <= max_dim on the longest side) for vision LLMs."""
    if not fitz:
        raise RuntimeError("Vision OCR requires PyMuPDF (pip install pymupdf).")
    doc = fitz.open(path)
    try:
        page = doc[page_n - 1]
        rect = page.rect
        longest = max(rect.width, rect.height, 1.0)
        zoom = min(150.0 / 72.0, max_dim / longest)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        data = pix.tobytes("jpeg", jpg_quality=85)
        return base64.b64encode(data).decode("ascii"), "image/jpeg"
    finally:
        doc.close()


def _extract_fitz(path):
    doc = fitz.open(path)
    pages = []
    for i, p in enumerate(doc):
        try:
            label = p.get_label() or ""
        except Exception:
            label = ""
        pages.append({"n": i + 1, "label": label, "text": p.get_text("text") or ""})
    toc = []
    try:
        toc = [(int(l), str(t).strip(), int(pg)) for l, t, pg in doc.get_toc(simple=True) if pg and pg > 0]
    except Exception:
        pass
    meta = doc.metadata or {}
    return pages, toc, {"title": meta.get("title") or "", "author": meta.get("author") or ""}


def _pypdf_outline(reader):
    out = []

    def walk(items, level):
        for it in items:
            if isinstance(it, list):
                walk(it, level + 1)
                continue
            try:
                pg = reader.get_destination_page_number(it)
            except Exception:
                continue
            if pg is not None and pg >= 0:
                out.append((level, str(getattr(it, "title", "") or "").strip(), pg + 1))
    try:
        walk(reader.outline, 1)
    except Exception:
        pass
    return out


def _pypdf_meta(path):
    """(reader or None, toc, labels, meta) from pypdf."""
    if not pypdf:
        return None, [], [], {}
    try:
        reader = pypdf.PdfReader(path, strict=False)
    except Exception:
        return None, [], [], {}
    toc = _pypdf_outline(reader)
    try:
        labels = list(reader.page_labels)
    except Exception:
        labels = []
    meta = {}
    try:
        m = reader.metadata or {}
        meta = {"title": str(m.get("/Title") or ""), "author": str(m.get("/Author") or "")}
    except Exception:
        pass
    return reader, toc, labels, meta


def _extract_pdftotext(path):
    r = subprocess.run(["pdftotext", "-enc", "UTF-8", path, "-"], capture_output=True, timeout=900)
    if r.returncode != 0:
        raise RuntimeError("pdftotext failed: " + r.stderr.decode("utf-8", "ignore")[:200])
    parts = r.stdout.decode("utf-8", "ignore").split("\f")
    if parts and not parts[-1].strip():
        parts = parts[:-1]
    return [{"n": i + 1, "label": "", "text": t} for i, t in enumerate(parts)]


def extract_pdf(path, log=print):
    """-> {"pages": [{n, label, text}], "toc": [(level, title, page)], "meta": {...}, "engine": "..."}
    Text is cleaned (running headers/footers removed, hyphenation joined, lines reflowed into paragraphs)."""
    text_engine, _ = engines()
    if not text_engine:
        raise RuntimeError("No PDF text extractor found. Install one: pip install pypdf  (or pip install pymupdf)")
    if text_engine == "pymupdf":
        pages, toc, meta = _extract_fitz(path)
    else:
        reader, toc, labels, meta = _pypdf_meta(path)
        if text_engine == "pdftotext":
            pages = _extract_pdftotext(path)
        else:
            pages = []
            for i, p in enumerate(reader.pages if reader else []):
                try:
                    t = p.extract_text() or ""
                except Exception:
                    t = ""
                pages.append({"n": i + 1, "label": "", "text": t})
        for p in pages:
            if p["n"] - 1 < len(labels):
                p["label"] = labels[p["n"] - 1]
    for p in pages:  # a label that is just the page index adds nothing
        if p["label"] == str(p["n"]):
            p["label"] = ""
    pages = clean_pages(pages)
    return {"pages": pages, "toc": toc, "meta": meta, "engine": text_engine}


_LIGS = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st",
         "­": "", "‐": "-", "‑": "-", "\r": "", " ": " ", "\t": " "}


def _norm_line(s):
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", s.lower())).strip()


def clean_pages(pages):
    """Remove running headers and footers (lines repeated at the top or bottom of many pages) and bare page
    numbers, then reflow each page into paragraphs separated by blank lines."""
    split = []
    for p in pages:
        t = p["text"] or ""
        for a, b in _LIGS.items():
            t = t.replace(a, b)
        split.append([l.rstrip() for l in t.split("\n")])
    edge = Counter()
    for lines in split:
        nonempty = [l for l in lines if l.strip()]
        for l in set(nonempty[:2] + nonempty[-2:]):
            k = _norm_line(l)
            if k and len(k) < 120:
                edge[k] += 1
    limit = max(3, int(len(pages) * 0.2))
    repeated = {k for k, n in edge.items() if n >= limit}
    out = []
    for p, lines in zip(pages, split):
        idx = [i for i, l in enumerate(lines) if l.strip()]
        drop = set()
        for i in idx[:3] + idx[-3:]:
            s = lines[i].strip()
            if _norm_line(s) in repeated or re.fullmatch(r"(page\s*)?[\divxlcIVXLC]{1,6}", s, re.I):
                drop.add(i)
        kept = [l for i, l in enumerate(lines) if i not in drop]
        out.append({"n": p["n"], "label": p.get("label", ""), "text": reflow(kept)})
    return out


_SENT_END = re.compile(r"[.!?:;][\"'”’)\]]?$")


def reflow(lines):
    """PDF lines -> paragraphs. A line that ends a sentence and is clearly shorter than the page's usual line
    ends a paragraph; so does a blank line; short lines on their own (headings) stay on their own."""
    lines = [l.strip() for l in lines]
    lens = sorted(len(l) for l in lines if l)
    med = lens[len(lens) // 2] if lens else 0
    paras, cur = [], ""
    for i, l in enumerate(lines):
        if not l:
            if cur:
                paras.append(cur)
                cur = ""
            continue
        nxt = next((x for x in lines[i + 1:i + 3] if x), "")
        heading = (not cur and len(l) < 70 and med and len(l) < 0.6 * med and not _SENT_END.search(l)
                   and (nxt[:1].isupper() or nxt[:1].isdigit()))
        if cur.endswith("-") and l[:1].islower():
            cur = cur[:-1] + l
        else:
            cur = (cur + " " + l) if cur else l
        if heading or (_SENT_END.search(l) and med and len(l) < 0.9 * med and (nxt[:1].isupper() or not nxt)):
            paras.append(cur)
            cur = ""
    if cur:
        paras.append(cur)
    out = []
    for p in paras:
        p = re.sub(r"\s+", " ", p).strip()
        if len(p) <= 1100:
            out.append(p)
            continue
        piece = ""
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", p):
            if piece and len(piece) + len(s) > 700:
                out.append(piece)
                piece = s
            else:
                piece = (piece + " " + s) if piece else s
        if piece:
            out.append(piece)
    return "\n\n".join(x for x in out if x)


# ----------------------------------------------------------------------------
# Chunking
# ----------------------------------------------------------------------------
def heading_path(toc, page):
    """The table-of-contents path in force at the top of a page, e.g. 'Ch. 3 Toy Physics > 3.2 Feather wand pacing'.
    Of the entries that start on the page itself, only the first heading (and its first subheadings) counts."""
    path, last_on_page = {}, None
    for level, title, pg in toc:
        if pg > page:
            break
        if pg == page:
            if last_on_page is not None and level <= last_on_page:
                break  # a sibling or a higher heading further down the page
            last_on_page = level
        path[level] = title
        for deeper in [k for k in path if k > level]:
            del path[deeper]
    return " > ".join(path[k] for k in sorted(path) if path[k])


def make_chunks(book_id, pages, toc, chunk_chars=CHUNK_CHARS):
    """Consecutive pages grouped into chunks of about chunk_chars, starting new chunks at chapters
    (TOC levels 1-2) and, when the current chunk is well filled, at sections (level 3)."""
    toc = sorted(toc, key=lambda x: (x[2], x[0]))
    strong = {pg for lvl, _, pg in toc if lvl <= 2}
    weak = {pg for lvl, _, pg in toc if lvl == 3}
    hard = {pg for lvl, t, pg in toc if SKIP_TITLES.match(t)}  # an index, reference list... starts a new chunk
    # Pages of top-level index / references / contents sections are skipped without asking the LLM. (Anything
    # less clear-cut, like a reference list at the end of a chapter, is left for the LLM to judge when it reads.)
    last = pages[-1]["n"] if pages else 0
    skip_pages = set()
    tops = [(t, pg) for lvl, t, pg in toc if lvl == 1]
    for i, (t, pg) in enumerate(tops):
        if SKIP_TITLES.match(t):
            end = tops[i + 1][1] - 1 if i + 1 < len(tops) else last
            shared = any(p2 == pg and (l2, t2) != (1, t) and SKIP_TITLES.match(t2) is None
                         for l2, t2, p2 in toc if toc.index((l2, t2, p2)) < toc.index((1, t, pg)))
            skip_pages.update(range(pg + (1 if shared else 0), end + 1))
    chunks, cur, size = [], [], 0

    def close():
        if not cur:
            return
        start, end = cur[0]["n"], cur[-1]["n"]
        head = heading_path(toc, start)
        inside = [t for lvl, t, pg in toc if start <= pg <= end and lvl <= 3 and t not in head.split(" > ")]
        chunks.append({"id": f"{book_id}:p{start}-{end}", "book": book_id, "start": start, "end": end,
                       "chars": size, "heading": head, "subheadings": inside[:12]})

    for p in pages:
        n, length = p["n"], len(p["text"])
        if length < 40:  # blank or image-only page: attach to the current chunk without counting it
            if cur:
                cur.append(p)
            continue
        if cur and (size + length > chunk_chars * 1.15 or (n in strong and size >= chunk_chars * 0.2)
                    or (n in weak and size >= chunk_chars * 0.6) or n in hard or ((cur[-1]["n"] in skip_pages) != (n in skip_pages))):
            close()
            cur, size = [], 0
        cur.append(p)
        size += length
    close()
    for c in chunks:
        c["skip"] = all(n in skip_pages for n in range(c["start"], c["end"] + 1))
    return chunks


# ----------------------------------------------------------------------------
# Search (BM25 over pages)
# ----------------------------------------------------------------------------
_STOP = set("""a an and are as at be been being but by can could did do does for from had has have how if in into is it its
may might more most much must no not of on or our over should so such than that the their them then there these they
this those to under up was were what when where whether which while who whom whose why will with would you your
also each other only same any all both between per via see fig figure table eq equation chapter section page""".split())


def _stem(w):
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def search_terms(text):
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", (text or "").lower().replace("-", " "))
            if w not in _STOP and (len(w) > 1 or w.isdigit())]


class SearchIndex:
    def __init__(self):
        self.docs = []           # (book_id, page_n, length)
        self.post = defaultdict(list)
        self.avg = 1.0

    def add(self, book_id, n, text):
        terms = Counter(search_terms(text))
        if not terms:
            return
        i = len(self.docs)
        self.docs.append((book_id, n, sum(terms.values())))
        for t, f in terms.items():
            self.post[t].append((i, f))

    def finish(self):
        self.avg = (sum(d[2] for d in self.docs) / len(self.docs)) if self.docs else 1.0

    def search(self, query, k=5, exclude=(), books=None):
        """-> [(score, book_id, page_n)], best first. exclude: {(book_id, n)} to leave out."""
        N = len(self.docs) or 1
        scores = defaultdict(float)
        for t in set(search_terms(query)):
            plist = self.post.get(t)
            if not plist:
                continue
            idf = math.log(1 + (N - len(plist) + 0.5) / (len(plist) + 0.5))
            for i, f in plist:
                dl = self.docs[i][2]
                scores[i] += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * dl / self.avg))
        out = []
        for i, s in sorted(scores.items(), key=lambda x: -x[1]):
            b, n, _ = self.docs[i]
            if (b, n) in exclude or (books and b not in books):
                continue
            out.append((s, b, n))
            if len(out) >= k:
                break
        return out


# ----------------------------------------------------------------------------
# The library (catalog + page text + search + usage)
# ----------------------------------------------------------------------------
def empty_catalog():
    return {"version": CATALOG_VERSION, "subject": "", "exam": "", "updated": "", "settings": {"chunk_chars": CHUNK_CHARS},
            "books": {}, "chunks": [], "categories": [], "categories_source": "", "angles": [], "question_types": [], "abbreviations": {}}


def short_title(title, n=48):
    t = re.split(r"\s*[:(]\s*", title or "")[0].strip() or (title or "").strip()
    return t if len(t) <= n else t[:n - 1].rstrip() + "…"


class Library:
    def __init__(self, root=LIB_DIR):
        self.root = root
        self.lock = threading.RLock()
        self._cat, self._mtime = None, None
        self._text = {}
        self._index = None
        self._index_key = None
        self._usage = None

    # ---- files ----
    @property
    def catalog_path(self):
        return os.path.join(self.root, "catalog.json")

    def text_path(self, book_id):
        return os.path.join(self.root, "text", book_id + ".json")

    def exists(self):
        return os.path.exists(self.catalog_path)

    def catalog(self, reload=False):
        """The catalog (reloaded automatically when catalog_books.py has changed it)."""
        with self.lock:
            try:
                mt = os.path.getmtime(self.catalog_path)
            except OSError:
                self._cat, self._mtime = empty_catalog(), None
                return self._cat
            if reload or self._cat is None or mt != self._mtime:
                with open(self.catalog_path, encoding="utf-8") as fh:
                    cat = json.load(fh)
                base = empty_catalog()
                base.update(cat)
                self._cat, self._mtime = base, mt
                self._index = None
            return self._cat

    def save_catalog(self, cat):
        with self.lock:
            os.makedirs(self.root, exist_ok=True)
            cat["updated"] = time.strftime("%Y-%m-%d %H:%M")
            tmp = self.catalog_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(cat, fh, indent=1, ensure_ascii=False)
            os.replace(tmp, self.catalog_path)
            self._cat, self._mtime = cat, os.path.getmtime(self.catalog_path)

    def save_text(self, book_id, data):
        os.makedirs(os.path.join(self.root, "text"), exist_ok=True)
        tmp = self.text_path(book_id) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(data, fh, ensure_ascii=False)
        os.replace(tmp, self.text_path(book_id))
        with self.lock:
            self._text.pop(book_id, None)

    def load_text(self, book_id):
        with self.lock:
            if book_id in self._text:
                return self._text[book_id]
        try:
            with open(self.text_path(book_id), encoding="utf-8") as fh:
                data = json.load(fh)
        except OSError:
            data = {"pages": [], "toc": []}
        data["by_n"] = {p["n"]: p for p in data.get("pages", [])}
        with self.lock:
            self._text[book_id] = data
        return data

    # ---- lookups ----
    def books(self):
        return self.catalog()["books"]

    def subject(self):
        return self.catalog().get("subject") or ""

    def categories(self):
        return self.catalog().get("categories") or []

    def category(self, key):
        """A category by id or (case-insensitive) name, or None."""
        k = str(key or "").strip().lower()
        for c in self.categories():
            if c["id"].lower() == k or c["name"].lower() == k:
                return c
        return None

    def chunks(self):
        return self.catalog().get("chunks") or []

    def chunk(self, chunk_id):
        return next((c for c in self.chunks() if c["id"] == chunk_id), None)

    def book_title(self, book_id, short=True):
        b = self.books().get(book_id) or {}
        t = b.get("title") or book_id
        return (b.get("short") or short_title(t)) if short else t

    def page(self, book_id, n):
        return self.load_text(book_id)["by_n"].get(n) or {"n": n, "label": "", "text": ""}

    def page_label(self, book_id, n):
        return self.page(book_id, n).get("label") or str(n)

    def page_ref(self, book_id, n):
        """Citation for one page, in the shape the apps use for sources."""
        b = self.books().get(book_id) or {}
        title = self.book_title(book_id)
        return {"kind": "book", "label": f"{title}, p. {self.page_label(book_id, n)}", "title": b.get("title") or title,
                "book": book_id, "page": n, "url": f"pdf/{book_id}#page={n}"}

    def pages_label(self, book_id, start, end):
        a, b = self.page_label(book_id, start), self.page_label(book_id, end)
        return f"{self.book_title(book_id)}, " + (f"p. {a}" if start == end else f"pp. {a}–{b}")

    def pdf_path(self, book_id):
        b = self.books().get(book_id)
        if not b:
            return None
        p = b.get("file", "")
        return p if os.path.isabs(p) else os.path.join(APP_DIR, p)

    # ---- text for prompts ----
    def chunk_pages(self, chunk):
        return [self.page(chunk["book"], n) for n in range(chunk["start"], chunk["end"] + 1)]

    def chunk_text(self, chunk, max_chars=7000, markers=True):
        out, size = [], 0
        for p in self.chunk_pages(chunk):
            if not p["text"].strip():
                continue
            block = (f"[page {p.get('label') or p['n']}]\n" if markers else "") + p["text"]
            if size + len(block) > max_chars:
                room = max_chars - size
                if room > 400:
                    out.append(block[:room].rsplit(" ", 1)[0] + " …")
                break
            out.append(block)
            size += len(block) + 2
        return "\n\n".join(out)

    def articles_for_pages(self, refs):
        """[(book_id, n), ...] -> [(label, text, ref)] for the fact-checker (one 'article' per page)."""
        out = []
        for b, n in refs:
            p = self.page(b, n)
            if p["text"].strip():
                ref = self.page_ref(b, n)
                out.append((ref["label"], p["text"], ref))
        return out

    # ---- search ----
    def index(self):
        with self.lock:
            cat = self.catalog()
            key = (self._mtime, len(cat["chunks"]))
            if self._index is not None and self._index_key == key:
                return self._index
            t0 = time.time()
            idx = SearchIndex()
            for c in cat["chunks"]:
                if c.get("skip"):
                    continue
                for p in self.chunk_pages(c):
                    if len(p["text"]) >= 40:
                        idx.add(c["book"], p["n"], p["text"])
            idx.finish()
            self._index, self._index_key = idx, key
            self.index_seconds = time.time() - t0
            return idx

    def search(self, query, k=5, exclude=(), books=None):
        return self.index().search(query, k=k, exclude=set(exclude), books=set(books) if books else None)

    # ---- usage (so every chunk gets its turn) ----
    @property
    def usage_path(self):
        return os.path.join(self.root, "usage.json")

    def usage(self):
        with self.lock:
            if self._usage is None:
                try:
                    with open(self.usage_path, encoding="utf-8") as fh:
                        self._usage = json.load(fh)
                except (OSError, ValueError):
                    self._usage = {}
            return self._usage

    def mark_used(self, kind, chunk_id):
        with self.lock:
            u = self.usage().setdefault(kind, {})
            u[chunk_id] = u.get(chunk_id, 0) + 1
            try:
                os.makedirs(self.root, exist_ok=True)
                tmp = self.usage_path + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(self._usage, fh, indent=0)
                os.replace(tmp, self.usage_path)
            except OSError:
                pass

    def category_chunks(self, cat_id, books=None):
        """Usable chunks of a category: its main chunks first, then chunks where it is a second category."""
        bset = set(books) if books else None
        ok = lambda c: not c.get("skip") and (bset is None or c.get("book") in bset)
        main = [c for c in self.chunks() if ok(c) and c.get("category") == cat_id]
        also = [c for c in self.chunks() if ok(c) and c.get("category") != cat_id and cat_id in (c.get("also") or [])]
        return main, also

    def pick_chunk(self, cat_id, kind, books=None):
        """The least-used chunk of a category (main chunks before secondary ones; ties broken at random)."""
        main, also = self.category_chunks(cat_id, books=books)
        if not main and not also:
            return None
        used = self.usage().get(kind, {})
        pool = [(used.get(c["id"], 0), 0, random.random(), c) for c in main] + \
               [(used.get(c["id"], 0), 1, random.random(), c) for c in also]
        best = min(pool, key=lambda x: x[:3])[3]
        self.mark_used(kind, best["id"])
        return best

    def coverage(self, kind):
        """{cat_id: (chunks used at least once, usable chunks)}"""
        used = self.usage().get(kind, {})
        out = {}
        for c in self.categories():
            main, _ = self.category_chunks(c["id"])
            out[c["id"]] = (sum(1 for x in main if used.get(x["id"])), len(main))
        return out

    # ---- grounding for one batch ----
    def grounding(self, topic, cat_key=None, kind="cards", max_chars=7000, books=None):
        """Reference text for one batch of cards/questions.
        -> {context, articles, source, refs, chunk, about} or None if the library has nothing for it.
        A catalogued category uses its least-used chunk; anything else (a custom topic) is searched for."""
        cat = self.category(cat_key) or self.category(topic)
        chunk = self.pick_chunk(cat["id"], kind, books=books) if cat else None
        if chunk:
            pages = [(chunk["book"], n) for n in range(chunk["start"], chunk["end"] + 1)]
            ctx = self.chunk_text(chunk, max_chars)
            about = f"{self.book_title(chunk['book'], short=False)}" + (f", {chunk['heading']}" if chunk.get("heading") else "") \
                    + f", pages {self.page_label(chunk['book'], chunk['start'])}–{self.page_label(chunk['book'], chunk['end'])}"
            return {"context": ctx, "articles": self.articles_for_pages(pages),
                    "source": self.pages_label(chunk["book"], chunk["start"], chunk["end"]),
                    "chunk": chunk["id"], "about": about, "summary": chunk.get("summary", ""),
                    "category": cat["id"]}
        query = topic + (" " + cat.get("description", "") if cat else "")
        hits = self.search(query, k=6, books=books)
        if not hits:
            return None
        pages, ctx, size = [], [], 0
        for _, b, n in hits:
            p = self.page(b, n)
            block = f"[{self.book_title(b)}, page {p.get('label') or n}]\n{p['text']}"
            if size + len(block) > max_chars and ctx:
                continue
            ctx.append(block[:max_chars])
            pages.append((b, n))
            size += len(block)
        src = "; ".join(self.pages_label(b, n, n) for b, n in pages)
        return {"context": "\n\n".join(ctx), "articles": self.articles_for_pages(pages), "source": src,
                "chunk": "", "about": f"pages found by searching the library for '{topic}'", "summary": "",
                "category": cat["id"] if cat else ""}

    def stats(self):
        cat = self.catalog()
        chunks = cat["chunks"]
        return {"exists": self.exists(), "subject": cat.get("subject", ""), "exam": cat.get("exam", ""),
                "books": len(cat["books"]), "chunks": sum(1 for c in chunks if not c.get("skip")),
                "summarised": sum(1 for c in chunks if c.get("summary")),
                "categorised": sum(1 for c in chunks if c.get("category")),
                "categories": len(cat.get("categories") or []), "updated": cat.get("updated", "")}


LIB = Library()
