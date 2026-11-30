#!/usr/bin/env python3
"""
Catalog the PDF books (step 1, run before the flashcard / question apps)
------------------------------------------------------------------------
Reads every PDF in books/, has the local LLM read the whole text one chunk at a time, works out
categories from what it read, and saves everything in library/ for the study apps:

    python catalog_books.py                          # do whatever is missing (safe to stop and re-run)
    python catalog_books.py --categories 12          # aim for about 12 categories
    python catalog_books.py --categories-file topics.txt   # use your own categories instead
    python catalog_books.py --recategorize           # work out the categories again, re-sort every chunk
    python catalog_books.py --reassign               # keep the categories (e.g. after editing them), re-sort chunks
    python catalog_books.py --extract-only           # just extract and chunk the text (no LLM), to check it
    python catalog_books.py --status                 # what's in the library
    python catalog_books.py --help

What it does, in order (each step is saved as it goes, so an interrupted run picks up where it stopped):
  1. Extract   the text of every page (once per book; a changed PDF is read again, a removed one dropped),
               remove running headers/footers, and split each book into chunks of ~6,000 characters
               that start at chapters and sections when the PDF has a table of contents.
  2. Read      one LLM call per chunk: a title, a 2-4 sentence summary, key terms, abbreviations, and
               whether it is teaching material at all (indexes, reference lists and front matter are skipped).
  3. Categories  from all the summaries, the LLM proposes categories that cover the material (exam-style
               content areas, not one per book). With --categories-file, your own list is used instead.
  4. Sort      every chunk gets a main category (and optionally a second one).
  5. Write     library/catalog.json (used by the apps) and library/catalog.md (for you to read).

Categories can be edited by hand in library/catalog.json ("categories": rename, reword a description,
delete one), followed by --reassign. Requirements: Python 3.8+ and pypdf (pip install pypdf); PyMuPDF
(pip install pymupdf) gives better text if installed.
"""

import argparse
import os
import re
import sys
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)
import library  # noqa: E402
import llm  # noqa: E402

LIB = library.LIB
DIGEST_CHARS = 18000     # how much catalog text goes into one category-proposal call
ASSIGN_BATCH = 20        # chunks per sorting call
USABLE = ("teaching", "problems", "data")


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------
# 1. Extract
# ----------------------------------------------------------------------------
def find_pdfs(folder):
    out = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(".pdf") and not f.startswith("."):
                out.append(os.path.join(root, f))
    return sorted(out)


def nice_title(meta_title, path):
    t = (meta_title or "").strip()
    bad = not t or len(t) < 4 or re.match(r"^(untitled|microsoft word|document|title|\d+)$", t, re.I) or t.lower().endswith((".doc", ".docx", ".pdf", ".indd"))
    if bad:
        t = re.sub(r"[_\-]+", " ", os.path.splitext(os.path.basename(path))[0]).strip()
        t = re.sub(r"\s+", " ", t)
    return t


def extract_all(cat, books_dir, chunk_chars, rechunk=False, reextract=False, log=say, stop_event=None):
    pdfs = find_pdfs(books_dir)
    if not pdfs:
        log(f"No PDFs found in {books_dir}. Put your books there (subfolders are fine) and run this again.")
    text_engine, _ = library.engines()
    known = cat["books"]
    by_file = {b.get("file"): bid for bid, b in known.items()}
    seen_ids = set()
    changed = False
    for path in pdfs:
        if stop_event and stop_event.is_set():
            break
        rel = os.path.relpath(path, APP_DIR).replace(os.sep, "/")
        sha = library.file_sha1(path)
        bid = by_file.get(rel)
        if not bid:
            base = library.slug(os.path.splitext(os.path.relpath(path, books_dir))[0])
            bid, k = base, 2
            while bid in known or bid in seen_ids:
                bid, k = f"{base}-{k}", k + 1
        seen_ids.add(bid)
        old = known.get(bid)
        has_text = os.path.exists(LIB.text_path(bid))
        same = old and old.get("sha1") == sha and has_text and not reextract
        engine_changed = bool(old and old.get("engine") and text_engine and old.get("engine") != text_engine)
        if same and not rechunk:
            continue
        if same and not engine_changed:  # only re-chunk
            data = LIB.load_text(bid)
            pages, toc = data["pages"], [tuple(t) for t in data.get("toc", [])]
            log(f"Re-chunking {rel}")
        else:
            reason = (" (re-extracting with " + text_engine + "; its chunks will be read again)" if old and (reextract or engine_changed)
                      else " (the file changed; its chunks will be read again)" if old else "")
            log(f"Extracting {rel} ...{reason}")
            t0 = time.time()
            try:
                ex = library.extract_pdf(path)
            except Exception as e:
                log(f"  ! Could not read {rel}: {e}")
                continue
            pages, toc = ex["pages"], ex["toc"]
            LIB.save_text(bid, {"file": rel, "sha1": sha, "engine": ex["engine"], "pages": pages, "toc": toc})
            with_text = sum(1 for p in pages if len(p["text"]) >= 40)
            title = (old or {}).get("title") if (old or {}).get("title_source") == "user" else nice_title(ex["meta"].get("title"), path)
            known[bid] = {"file": rel, "sha1": sha, "title": title, "short": library.short_title(title),
                          "author": ex["meta"].get("author", ""), "pages": len(pages), "text_pages": with_text,
                          "toc_entries": len(toc), "engine": ex["engine"]}
            if old and old.get("title_source") == "user":
                known[bid]["title_source"] = "user"
            log(f"  {len(pages)} pages ({with_text} with text), {len(toc)} table-of-contents entries, "
                f"{ex['engine']}, {time.time() - t0:.0f}s")
            if pages and with_text < len(pages) * 0.5:
                log(f"  ! Most pages of {rel} have no text: it is probably a scanned book. Run it through OCR first "
                    f"(e.g. `ocrmypdf in.pdf out.pdf`), then replace the file in books/.")
        chunks = library.make_chunks(bid, pages, toc, chunk_chars)
        known[bid]["chunk_chars"] = chunk_chars
        cat["chunks"] = [c for c in cat["chunks"] if c["book"] != bid] + chunks
        log(f"  {len(chunks)} chunks ({sum(1 for c in chunks if c['skip'])} skipped as index/contents/references)")
        changed = True
    if not (stop_event and stop_event.is_set()):
        gone = [bid for bid, b in known.items() if bid not in seen_ids]
        for bid in gone:
            log(f"Removing {known[bid].get('file')} from the library (the file is no longer in {os.path.relpath(books_dir, APP_DIR)}/)")
            del known[bid]
            cat["chunks"] = [c for c in cat["chunks"] if c["book"] != bid]
            try:
                os.remove(LIB.text_path(bid))
            except OSError:
                pass
            changed = True
    order = {bid: i for i, bid in enumerate(sorted(known, key=lambda b: known[b]["file"]))}
    cat["chunks"].sort(key=lambda c: (order.get(c["book"], 1e9), c["start"]))
    return changed


# ----------------------------------------------------------------------------
# 1b. Vision OCR (optional / smart default for scanned pages, tables & equations)
# ----------------------------------------------------------------------------
VISION_OCR_SYS = "You transcribe textbook pages accurately. Output ONLY the transcribed text, with no extra commentary."
VISION_OCR_PROMPT = (
    "Transcribe all readable content from this textbook page in natural reading order.\n"
    "- Omit running headers, footers, and standalone page numbers.\n"
    "- Write mathematical formulas and equations in LaTeX ($...$ inline, $$...$$ for display equations).\n"
    "- Preserve tables as clean Markdown tables.\n"
    "- If there is a figure or diagram with important labels or data, include a brief [Figure: ...] note.\n"
    "- Output ONLY the transcribed text."
)


def _ocr_one_page(base, model, pdf_path, page_n, max_tokens):
    b64, mime = library.render_page_b64(pdf_path, page_n)
    raw = llm.chat_vision(base, model, VISION_OCR_PROMPT, b64, mime=mime,
                          system=VISION_OCR_SYS, temperature=0.0, max_tokens=max_tokens)
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S | re.I).strip()
    return text


def _is_no_vision_error(msg):
    m = (msg or "").lower()
    return any(k in m for k in ("image", "vision", "mmproj", "multimodal", "unsupported", "http 400", "http 422", "does not support"))


def vision_ocr_all(cat, base, model, mode="smart", workers=1, max_tokens=4096, log=say, stop_event=None, progress=None):
    """Run vision-LLM OCR on flagged pages (mode: 'smart' | 'all' | 'off').
    Results are cached per page in library/text/<book>.json (with ocr=True) so interrupted runs resume cleanly.
    Gracefully skips if the loaded LLM does not support image input."""
    if mode == "off":
        return False
    if not library.fitz:
        log("Vision OCR skipped (install pymupdf to enable vision OCR for scanned pages, tables and equations).")
        return False
    tasks = []  # (bid, pdf_path, page_n, reason)
    book_data = {}
    for bid, b in sorted(cat["books"].items(), key=lambda x: x[1].get("file", "")):
        if stop_event and stop_event.is_set():
            return False
        pdf_path = LIB.pdf_path(bid)
        if not pdf_path or not os.path.isfile(pdf_path):
            continue
        data = LIB.load_text(bid)
        flagged = library.detect_vision_pages(pdf_path, mode=mode)
        if not flagged:
            continue
        by_n = data.get("by_n") or {p["n"]: p for p in data.get("pages", [])}
        pending = [(n, why) for n, why in sorted(flagged.items()) if n in by_n and not by_n[n].get("ocr")]
        if pending:
            book_data[bid] = data
            for n, why in pending:
                tasks.append((bid, pdf_path, n, why))
    if not tasks:
        return False

    reasons = Counter(why for *_, why in tasks)
    summary = ", ".join(f"{n} {k}" for k, n in reasons.most_common())
    log(f"Vision OCR ({mode}): {len(tasks)} page{'s' if len(tasks) != 1 else ''} flagged ({summary})"
        + (f", {workers} at a time" if workers > 1 else "") + ".")
    if progress:
        progress(0, len(tasks))

    # Probe the first page synchronously so text-only models fail fast with a single clear message
    first = tasks[0]
    try:
        first_txt = _ocr_one_page(base, model, first[1], first[2], max_tokens)
    except Exception as ex:
        err = str(ex).splitlines()[0][:200]
        if _is_no_vision_error(err):
            log("Vision OCR skipped: the current model/server does not support image input "
                "(load a vision model such as Qwen-VL / --mmproj to enable). Continuing with standard text extraction.")
            return False
        log(f"  [1/{len(tasks)}] {LIB.pages_label(first[0], first[2], first[2])} ({first[3]}): OCR failed ({err})")
        first_txt = ""

    changed_books = set()
    done, last_save, lock = [0], [time.time()], threading.Lock()

    def apply_result(bid, page_n, why, text, err=None):
        done[0] += 1
        if progress:
            progress(done[0], len(tasks))
        label = LIB.pages_label(bid, page_n, page_n)
        if text:
            data = book_data[bid]
            p = data["by_n"][page_n]
            p["text"] = text
            p["ocr"] = True
            p["ocr_reason"] = why
            changed_books.add(bid)
            log(f"  [{done[0]}/{len(tasks)}] {label} ({why}): OCR ok ({len(text)} chars)")
        elif err:
            log(f"  [{done[0]}/{len(tasks)}] {label} ({why}): OCR failed ({err})")
        if time.time() - last_save[0] > 15:
            for cb in list(changed_books):
                LIB.save_text(cb, {k: v for k, v in book_data[cb].items() if k != "by_n"})
            last_save[0] = time.time()

    apply_result(first[0], first[2], first[3], first_txt)
    rest = tasks[1:]
    if rest and not (stop_event and stop_event.is_set()):
        def work(t):
            bid, pdf_path, page_n, why = t
            if stop_event and stop_event.is_set():
                return bid, page_n, why, "", "stopped"
            try:
                return bid, page_n, why, _ocr_one_page(base, model, pdf_path, page_n, max_tokens), None
            except Exception as ex:
                return bid, page_n, why, "", str(ex).splitlines()[0][:200]

        pool = ThreadPoolExecutor(max_workers=max(1, workers))
        futures = [pool.submit(work, t) for t in rest]
        try:
            for f in as_completed(futures):
                if stop_event and stop_event.is_set():
                    for fut in futures:
                        fut.cancel()
                    try:
                        pool.shutdown(wait=False, cancel_futures=True)
                    except TypeError:
                        pool.shutdown(wait=False)
                    break
                bid, page_n, why, text, err = f.result()
                if err == "stopped":
                    continue
                with lock:
                    apply_result(bid, page_n, why, text, err)
        except KeyboardInterrupt:
            log("Stopping vision OCR: saving transcribed pages so far ...")
            for f in futures:
                f.cancel()
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                pool.shutdown(wait=False)
            for cb in changed_books:
                LIB.save_text(cb, {k: v for k, v in book_data[cb].items() if k != "by_n"})
            raise
        pool.shutdown()

    for cb in changed_books:
        data = book_data[cb]
        pages = data["pages"]
        toc = [tuple(t) for t in data.get("toc", [])]
        LIB.save_text(cb, {k: v for k, v in data.items() if k != "by_n"})
        b = cat["books"][cb]
        b["text_pages"] = sum(1 for p in pages if len(p["text"]) >= 40)
        chunk_chars = b.get("chunk_chars") or library.CHUNK_CHARS
        new_chunks = library.make_chunks(cb, pages, toc, chunk_chars)
        cat["chunks"] = [c for c in cat["chunks"] if c["book"] != cb] + new_chunks
    if changed_books:
        order = {bid: i for i, bid in enumerate(sorted(cat["books"], key=lambda b: cat["books"][b]["file"]))}
        cat["chunks"].sort(key=lambda c: (order.get(c["book"], 1e9), c["start"]))
        LIB.save_catalog(cat)
    return bool(changed_books)


# ----------------------------------------------------------------------------
# 2. Read every chunk
# ----------------------------------------------------------------------------
SUMMARY_SYS = ("You are a careful reader who catalogs textbooks for a study-question generator. You output ONLY valid JSON.")


def summarize_chunk(base, model, chunk, max_tokens):
    text = LIB.chunk_text(chunk, max_chars=int(chunk.get("chars", 6000) * 1.2) + 1000, markers=True)
    where = LIB.book_title(chunk["book"], short=False) + (f", {chunk['heading']}" if chunk.get("heading") else "") + \
        f", PDF pages {chunk['start']}-{chunk['end']}"
    prompt = "\n".join([
        f"This is part of a book: {where}.",
        "<<<", text, ">>>", "",
        "Catalog this part of the book. Return ONLY a JSON object with:",
        '- "title": a short descriptive title for this part (at most 10 words).',
        '- "summary": 2-4 sentences on what this part teaches: the concepts, methods, data, rules or worked examples in it.',
        '- "key_terms": up to 12 specific concepts, terms, quantities, formulas, instruments, standards or named rules it covers.',
        '- "abbreviations": an object of abbreviations used in the text with their expansions, e.g. {"ALARA": "as low as '
        'reasonably achievable"}. {} if none.',
        '- "content": one of "teaching" (explains concepts, methods, rules or worked examples), "problems" (exercises or '
        'problem sets), "data" (tables or appendices of values), "non-content" (index, list of references, table of '
        'contents, preface, acknowledgements, copyright page, blank or unreadable text).',
        '- "subject": the field of study this book belongs to, in 1-4 words.',
        'Example: {"title": "...", "summary": "...", "key_terms": ["..."], "abbreviations": {}, "content": "teaching", "subject": "..."}',
    ])
    raw = llm.chat(base, model, [{"role": "system", "content": SUMMARY_SYS}, {"role": "user", "content": prompt}],
                   temperature=0.0, max_tokens=max_tokens)
    items = llm.json_objects(raw) or llm.json_items(raw)
    o = next((x for x in items if isinstance(x, dict) and (x.get("summary") or x.get("title"))), None)
    if not o:
        raise ValueError("no readable JSON in the reply: " + (raw or "")[:160].replace("\n", " "))
    terms = o.get("key_terms") or o.get("keywords") or []
    if isinstance(terms, str):
        terms = [t.strip() for t in re.split(r"[;,]", terms)]
    abbr = o.get("abbreviations") or {}
    if isinstance(abbr, list):
        abbr = {str(a.get("abbreviation") or a.get("abbr") or ""): str(a.get("expansion") or "") for a in abbr if isinstance(a, dict)}
    content = str(o.get("content") or "teaching").strip().lower()
    content = next((c for c in USABLE + ("non-content",) if c.split("-")[0] in content), "teaching")
    return {"title": str(o.get("title") or "").strip()[:120], "summary": str(o.get("summary") or "").strip()[:900],
            "keywords": [str(t).strip()[:60] for t in terms if str(t).strip()][:12],
            "abbreviations": {str(k).strip(): str(v).strip() for k, v in abbr.items() if str(k).strip() and str(v).strip()},
            "content": content, "subject_guess": str(o.get("subject") or "").strip()[:60]}


def read_all(cat, base, model, workers, max_tokens, retries=2, log=say, stop_event=None, progress=None):
    todo = [c for c in cat["chunks"] if not c.get("summary") and not c.get("skip")]
    if not todo:
        return
    total = len([c for c in cat["chunks"] if not c.get("skip")])
    log(f"Reading {len(todo)} chunks with the LLM ({total - len(todo)} of {total} already read)"
        + (f", {workers} at a time" if workers > 1 else "") + ". Progress is saved as it goes.")
    if progress:
        progress(0, len(todo))
    lock, done, t0, last_save = threading.Lock(), [0], time.time(), [time.time()]

    def work(c):
        if stop_event and stop_event.is_set():
            return c, None, "stopped"
        err = None
        for _ in range(retries + 1):
            if stop_event and stop_event.is_set():
                return c, None, "stopped"
            try:
                return c, summarize_chunk(base, model, c, max_tokens), None
            except Exception as e:
                err = str(e).splitlines()[0][:200]
        return c, None, err

    pool = ThreadPoolExecutor(max_workers=max(1, workers))
    futures = [pool.submit(work, c) for c in todo]
    try:
        for f in as_completed(futures):
            if stop_event and stop_event.is_set():
                for fut in futures:
                    fut.cancel()
                try:
                    pool.shutdown(wait=False, cancel_futures=True)
                except TypeError:
                    pool.shutdown(wait=False)
                LIB.save_catalog(cat)
                return
            c, res, err = f.result()
            if err == "stopped":
                continue
            with lock:
                done[0] += 1
                if progress:
                    progress(done[0], len(todo))
                if res:
                    c.update(res)
                    if res["content"] == "non-content":
                        c["skip"] = True
                else:  # keep going; a fallback summary keeps the chunk usable and it isn't retried every run
                    first = LIB.chunk_text(c, 600, markers=False)
                    c.update({"title": c.get("heading", "").split(" > ")[-1] or "Untitled section",
                              "summary": first[:300], "keywords": [], "content": "teaching", "summary_failed": err})
                rate = done[0] / max(1e-6, time.time() - t0)
                left = (len(todo) - done[0]) / rate if rate else 0
                label = LIB.pages_label(c["book"], c["start"], c["end"])
                log(f"[{done[0]}/{len(todo)}] {label}: " + (("SKIP " if c.get("skip") else "") + c["title"] if res else f"failed ({err})")
                    + (f"   ~{left / 60:.0f} min left" if done[0] % 10 == 0 else ""))
                if time.time() - last_save[0] > 15:
                    LIB.save_catalog(cat)
                    last_save[0] = time.time()
    except KeyboardInterrupt:
        log("Stopping: saving what has been read so far ...")
        for f in futures:
            f.cancel()
        try:
            pool.shutdown(wait=False, cancel_futures=True)
        except TypeError:  # Python 3.8
            pool.shutdown(wait=False)
        LIB.save_catalog(cat)
        raise
    pool.shutdown()
    LIB.save_catalog(cat)


def update_subject_and_abbrevs(cat, forced_subject=None):
    if forced_subject:
        cat["subject"], cat["subject_source"] = forced_subject, "user"
    elif cat.get("subject_source") != "user":
        votes = Counter(re.sub(r"\s+", " ", c.get("subject_guess", "").lower()).strip()
                        for c in cat["chunks"] if c.get("subject_guess") and not c.get("skip"))
        if votes:
            cat["subject"] = votes.most_common(1)[0][0].capitalize()
    abbr = Counter()
    exp = {}
    for c in cat["chunks"]:
        for k, v in (c.get("abbreviations") or {}).items():
            k2 = k.lower().strip(".")
            if 1 < len(k2) <= 12 and re.fullmatch(r"[a-z0-9\-/]+", k2) and len(v) > len(k2):
                abbr[(k2, v.lower())] += 1
    for (k, v), n in abbr.most_common():
        exp.setdefault(k, v)
    cat["abbreviations"] = dict(sorted(exp.items()))


# ----------------------------------------------------------------------------
# 3. Categories
# ----------------------------------------------------------------------------
def digest_lines(cat):
    """One line per section of each book: the material, compressed, for the category proposal."""
    groups = []
    for c in cat["chunks"]:
        if c.get("skip") or not c.get("summary"):
            continue
        head = " > ".join((c.get("heading") or "").split(" > ")[:2])
        key = (c["book"], head)
        if groups and groups[-1][0] == key and (head or len(groups[-1][1]) < 4):
            groups[-1][1].append(c)
        else:
            groups.append((key, [c]))
    lines = []
    for (book, head), cs in groups:
        titles = "; ".join(dict.fromkeys(x.get("title", "") for x in cs if x.get("title")))[:220]
        terms = Counter(t.lower() for x in cs for t in x.get("keywords", []))
        line = f"- [{LIB.book_title(book)}] " + (f"{head}: " if head else "") + titles
        if terms:
            line += " | terms: " + ", ".join(t for t, _ in terms.most_common(10))
        lines.append(line[:420])
    return lines


CAT_RULES = [
    "Rules for the categories:",
    "- Together they cover ALL of the material; every part of every book fits at least one category.",
    "- They are content areas of the subject (like the content domains of a certification exam, e.g. \"Measurements and "
    "instrumentation\", \"Standards and regulations\"), NOT one category per book and NOT generic labels like \"Introduction\".",
    "- They don't overlap much and are roughly balanced in how much material each covers.",
    "- Each has a name of 2-6 words and a one-sentence description of what belongs in it.",
]


def propose_categories(cat, base, model, target, max_tokens, log=say):
    lines = digest_lines(cat)
    if not lines:
        raise RuntimeError("Nothing has been read yet, so there is nothing to work out categories from.")
    parts, cur, size = [], [], 0
    for l in lines:
        if cur and size + len(l) > DIGEST_CHARS:
            parts.append(cur)
            cur, size = [], 0
        cur.append(l)
        size += len(l) + 1
    parts.append(cur)
    subject = cat.get("subject") or "the subject"

    def ask(prompt):
        raw = llm.chat(base, model, [
            {"role": "system", "content": f"You are an expert in {subject} and an exam author. You output ONLY valid JSON."},
            {"role": "user", "content": prompt}], temperature=0.2, max_tokens=max_tokens)
        whole = next((o for o in llm.json_objects(raw) if isinstance(o.get("categories"), list)), {})
        items = whole["categories"] if whole else llm.json_items(raw, keys=("categories", "items", "results"))
        cats = [o for o in items if isinstance(o, dict) and o.get("name")]
        return cats, whole

    if len(parts) == 1:
        candidates = None
    else:
        log(f"The catalog is long, so categories are proposed in {len(parts)} parts and then merged.")
        candidates = []
        for i, part in enumerate(parts, 1):
            cats, _ = ask("\n".join([f"Here is part {i} of {len(parts)} of a catalog of study books on {subject}:", *part, "",
                                     f"Propose up to {target} categories for the material in this part.", *CAT_RULES, "",
                                     'Return ONLY a JSON array, e.g. [{"name": "...", "description": "..."}]']))
            candidates += cats
            log(f"  part {i}: {len(cats)} candidate categories")
    material = parts[0] if candidates is None else \
        [f"- {c['name']}: {c.get('description', '')}" for c in candidates]
    intro = (f"Here is a catalog of study books on {subject} (one line per section: book, section, topics, key terms):"
             if candidates is None else f"Here are candidate categories proposed for different parts of a library of study books on {subject}:")
    cats, whole = ask("\n".join([
        intro, *material, "",
        f"Define the final set of about {target} categories for questions and flashcards on this material"
        + (" (merge duplicates and near-duplicates)." if candidates is not None else "."), *CAT_RULES,
        "Also give:",
        '- "subject": the overall subject of these books in 1-5 words;',
        '- "angles": 6-10 kinds of content that recur in this material and make good questions (e.g. "key definitions", '
        '"worked examples", "comparisons"), each 2-8 words;',
        '- "question_types": 4-6 multiple-choice question styles that fit this subject (NOT topics/chapters, but styles '
        'such as definitions, applied scenarios, calculations, data interpretation, case analysis, rules/standards — only '
        'include styles that genuinely fit these books), each {"key": "short_slug", "label": "Short label", '
        '"what": "what it asks for", "lead": "typical lead-in question"}.',
        "",
        'Return ONLY a JSON object, e.g. {"subject": "...", "categories": [{"name": "...", "description": "..."}], '
        '"angles": ["..."], "question_types": [{"key": "concept", "label": "Concepts & definitions", '
        '"what": "the principle or term described", "lead": "Which of the following best describes ...?"}]}']))
    if not cats:
        raise RuntimeError("The LLM's reply had no usable categories. Run again, or give your own with --categories-file.")
    out, names = [], set()
    for c in cats:
        name = re.sub(r"\s+", " ", str(c["name"])).strip()[:80]
        if name.lower() in names:
            continue
        names.add(name.lower())
        out.append({"id": f"c{len(out) + 1:02d}", "name": name, "description": str(c.get("description") or "").strip()[:300]})
    if whole.get("subject") and cat.get("subject_source") != "user":
        cat["subject"] = str(whole["subject"]).strip()[:80]
    ang = whole.get("angles")
    if isinstance(ang, list):
        cat["angles"] = [str(a).strip()[:80] for a in ang if str(a).strip()][:12]
    qts = whole.get("question_types")
    if isinstance(qts, list) and cat.get("question_types_source") != "user":
        parsed_qt = _clean_question_types(qts)
        if parsed_qt:
            cat["question_types"] = parsed_qt
    return out


def _clean_question_types(items):
    out, keys = [], set()
    for q in items or []:
        if not isinstance(q, dict):
            continue
        label = re.sub(r"\s+", " ", str(q.get("label") or q.get("name") or "")).strip()[:60]
        if not label:
            continue
        raw_k = str(q.get("key") or label).strip().lower()
        key = re.sub(r"[^a-z0-9]+", "_", raw_k).strip("_")[:32] or f"type_{len(out) + 1}"
        if key in keys:
            continue
        keys.add(key)
        what = re.sub(r"\s+", " ", str(q.get("what") or q.get("description") or label)).strip()[:240]
        lead = re.sub(r"\s+", " ", str(q.get("lead") or "Which of the following is most appropriate?")).strip()[:140]
        out.append({"key": key, "label": label, "what": what, "lead": lead})
    return out[:12]


def read_categories_file(path):
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip().lstrip("-*• ").strip()
            if not line or line.startswith("#"):
                continue
            name, _, desc = line.partition(":")
            out.append({"id": f"c{len(out) + 1:02d}", "name": name.strip()[:80], "description": desc.strip()[:300]})
    if not out:
        sys.exit(f"{path} has no categories (one per line, optionally 'Name: description').")
    return out


# ----------------------------------------------------------------------------
# 4. Sort chunks into categories
# ----------------------------------------------------------------------------
def _match_cat(value, cats):
    v = str(value or "").strip().lower()
    if not v:
        return None
    for c in cats:
        if v == c["id"].lower() or v == c["name"].lower():
            return c["id"]
    m = re.search(r"c?(\d{1,2})", v)
    if m:
        cid = f"c{int(m.group(1)):02d}"
        if any(c["id"] == cid for c in cats):
            return cid
    return next((c["id"] for c in cats if v in c["name"].lower() or c["name"].lower() in v), None)


def keyword_guess(chunk, cats):
    """Fallback when the LLM gives no category: the category sharing the most words with the chunk."""
    words = set(library.search_terms(" ".join([chunk.get("title", ""), chunk.get("summary", ""), " ".join(chunk.get("keywords", []))])))
    best = max(cats, key=lambda c: len(words & set(library.search_terms(c["name"] + " " + c.get("description", "")))))
    return best["id"]


def assign_all(cat, base, model, max_tokens, everything=False, log=say, stop_event=None, progress=None):
    cats = cat["categories"]
    todo = [c for c in cat["chunks"] if not c.get("skip") and c.get("summary") and (everything or not c.get("category"))]
    if not todo:
        return
    log(f"Sorting {len(todo)} chunks into {len(cats)} categories ...")
    if progress:
        progress(0, len(todo))
    legend = [f"{c['id']}: {c['name']}" + (f" ({c['description']})" if c.get("description") else "") for c in cats]
    for bi in range(0, len(todo), ASSIGN_BATCH):
        if stop_event and stop_event.is_set():
            break
        batch = todo[bi:bi + ASSIGN_BATCH]
        missing = list(range(1, len(batch) + 1))
        for attempt in range(2):
            if stop_event and stop_event.is_set():
                break
            listing = []
            for i in missing:
                c = batch[i - 1]
                listing.append(f"{i}. [{LIB.book_title(c['book'])}] {c.get('heading', '')}\n   {c.get('title', '')}: {c.get('summary', '')}"
                               + (f"\n   terms: {', '.join(c.get('keywords', [])[:10])}" if c.get("keywords") else ""))
            try:
                raw = llm.chat(base, model, [
                    {"role": "system", "content": "You sort textbook sections into categories. You output ONLY valid JSON."},
                    {"role": "user", "content": "\n".join([
                        "Categories:", *legend, "", "Sections:", *listing, "",
                        "For each section give its main category id and, only if a large part of it clearly belongs to another "
                        "category too, that second id.",
                        'Return ONLY a JSON array, e.g. [{"section": 1, "category": "c03", "also": ["c05"]}]'])}],
                    temperature=0.0, max_tokens=max_tokens)
                got = {}
                for r in llm.json_items(raw):
                    try:
                        got[int(r.get("section") or r.get("chunk") or r.get("id"))] = r
                    except Exception:
                        pass
            except Exception as e:
                log(f"  sorting call failed: {str(e).splitlines()[0][:160]}")
                got = {}
            still = []
            for i in missing:
                r = got.get(i)
                cid = _match_cat(r.get("category"), cats) if r else None
                if not cid:
                    still.append(i)
                    continue
                c = batch[i - 1]
                c["category"] = cid
                also = r.get("also") or []
                also = also if isinstance(also, list) else [also]
                c["also"] = [x for x in dict.fromkeys(_match_cat(a, cats) for a in also) if x and x != cid][:2]
            missing = still
            if not missing:
                break
        if stop_event and stop_event.is_set():
            break
        for i in missing:
            c = batch[i - 1]
            c["category"], c["also"] = keyword_guess(c, cats), []
            c["category_guessed"] = True
        LIB.save_catalog(cat)
        done_n = min(bi + ASSIGN_BATCH, len(todo))
        if progress:
            progress(done_n, len(todo))
        log(f"  {done_n}/{len(todo)} sorted" + (f" ({len(missing)} by keyword match)" if missing else ""))


# ----------------------------------------------------------------------------
# 5. Report
# ----------------------------------------------------------------------------
def write_markdown(cat):
    lines = [f"# Library catalog: {cat.get('subject') or 'study books'}", "",
             f"Updated {cat.get('updated', '')}. Generated by catalog_books.py; edit categories in catalog.json, then run "
             "`python catalog_books.py --reassign`.", "", "## Books", "",
             "| Book | File | Pages | Chunks |", "|---|---|---|---|"]
    for bid, b in sorted(cat["books"].items(), key=lambda x: x[1]["file"]):
        n = sum(1 for c in cat["chunks"] if c["book"] == bid and not c.get("skip"))
        lines.append(f"| {b.get('title', bid)} | {b['file']} | {b.get('pages', '?')} | {n} |")
    lines += ["", "## Categories", ""]
    for cg in cat.get("categories") or []:
        main = [c for c in cat["chunks"] if c.get("category") == cg["id"] and not c.get("skip")]
        also = [c for c in cat["chunks"] if cg["id"] in (c.get("also") or []) and not c.get("skip")]
        lines += [f"### {cg['name']}  ({cg['id']})", "", cg.get("description", ""), "",
                  f"{len(main)} chunks" + (f", plus {len(also)} where it is the second category" if also else "") + ":", ""]
        for c in main:
            lines.append(f"- {LIB.pages_label(c['book'], c['start'], c['end'])}: {c.get('title', '')}")
        lines.append("")
    if cat.get("angles"):
        lines += ["## Recurring kinds of content", ""] + [f"- {a}" for a in cat["angles"]] + [""]
    skipped = [c for c in cat["chunks"] if c.get("skip")]
    if skipped:
        lines += ["## Skipped (not teaching material)", ""] + \
                 [f"- {LIB.pages_label(c['book'], c['start'], c['end'])}: {c.get('title') or c.get('heading') or ''}" for c in skipped] + [""]
    path = os.path.join(LIB.root, "catalog.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path


def status(cat):
    s = LIB.stats()
    print(f"Library: {os.path.relpath(LIB.root, APP_DIR)}/   subject: {cat.get('subject') or '(not known yet)'}"
          + (f"   exam: {cat['exam']}" if cat.get("exam") else ""))
    print(f"Books: {s['books']}   chunks: {s['chunks']} usable, {s['summarised']} read, {s['categorised']} sorted")
    for bid, b in sorted(cat["books"].items(), key=lambda x: x[1]["file"]):
        cs = [c for c in cat["chunks"] if c["book"] == bid]
        print(f"  {b['file']}: {b.get('title')} - {b.get('pages')} pages, {len(cs)} chunks "
              f"({sum(1 for c in cs if c.get('summary'))} read, {sum(1 for c in cs if c.get('skip'))} skipped)")
    if cat.get("categories"):
        print(f"Categories ({cat.get('categories_source') or 'llm'}):")
        for cg in cat["categories"]:
            n = sum(1 for c in cat["chunks"] if c.get("category") == cg["id"] and not c.get("skip"))
            print(f"  {cg['id']}  {cg['name']:<42} {n:>5} chunks")
    else:
        print("Categories: none yet")


# ----------------------------------------------------------------------------
# Background catalog job (used by the web apps' Books / Library dialog)
# ----------------------------------------------------------------------------
def list_book_pdfs(books_dir=library.BOOKS_DIR):
    """PDFs currently in books/, matched against library/catalog.json."""
    cat = LIB.catalog()
    by_file = {b.get("file"): (bid, b) for bid, b in (cat.get("books") or {}).items()}
    chunks_by_book = {}
    for c in cat.get("chunks") or []:
        if not c.get("skip"):
            chunks_by_book.setdefault(c["book"], []).append(c)
    out = []
    if not os.path.isdir(books_dir):
        return out
    for path in find_pdfs(books_dir):
        rel = os.path.relpath(path, APP_DIR).replace(os.sep, "/")
        try:
            size = os.path.getsize(path)
        except OSError:
            size = 0
        info = by_file.get(rel)
        if info:
            bid, b = info
            cs = chunks_by_book.get(bid, [])
            read_n = sum(1 for c in cs if c.get("summary"))
            cat_n = sum(1 for c in cs if c.get("category"))
            out.append({"file": rel, "name": os.path.basename(path), "title": b.get("title") or os.path.basename(path),
                        "size_mb": round(size / (1024 * 1024), 1), "pages": b.get("pages") or 0,
                        "chunks": len(cs), "read": read_n, "categorised": cat_n, "catalogued": bool(cs and cat_n == len(cs))})
        else:
            out.append({"file": rel, "name": os.path.basename(path), "title": os.path.basename(path),
                        "size_mb": round(size / (1024 * 1024), 1), "pages": 0,
                        "chunks": 0, "read": 0, "categorised": 0, "catalogued": False})
    return out


class CatalogJob:
    def __init__(self, opts):
        self.o = opts
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.log = deque(maxlen=500)
        self.seq = 0
        self.running = False
        self.finished = False
        self.error = None
        self.stage = ""
        self.done = 0
        self.total = 0
        self.started = self.ended = None

    def say(self, msg, kind="info"):
        with self.lock:
            self.seq += 1
            self.log.append({"i": self.seq, "t": time.strftime("%H:%M:%S"), "msg": str(msg), "kind": kind})

    def set_progress(self, done, total):
        self.done, self.total = done, total

    def stop(self):
        if self.running and not self.stop_event.is_set():
            self.stop_event.set()
            self.say("Stopping after the current step...", "warn")

    def status(self, since=0):
        with self.lock:
            log = [e for e in self.log if e["i"] > since]
        return {
            "running": self.running, "stopping": self.running and self.stop_event.is_set(),
            "finished": self.finished, "stopped": self.stop_event.is_set(), "error": self.error,
            "stage": self.stage, "done": self.done, "total": self.total, "log": log,
        }

    def run(self):
        self.running, self.started = True, time.time()
        try:
            self._run()
        except Exception as ex:
            self.error = str(ex)
            self.say("Stopped with an error: " + str(ex), "error")
        finally:
            self.running, self.finished, self.ended, self.stage = False, True, time.time(), ""

    def _run(self):
        o, stop = self.o, self.stop_event
        text_engine, toc_engine = library.engines()
        self.say(f"PDF text: {text_engine or 'NONE (pip install pymupdf or pypdf)'}   table of contents: {toc_engine or 'none'}")
        if not text_engine:
            raise RuntimeError("No PDF text extractor found. Run `pip install pymupdf` or `pip install pypdf`.")
        books_dir = o.get("books_dir") or library.BOOKS_DIR
        os.makedirs(books_dir, exist_ok=True)
        cat = LIB.catalog(reload=True)
        self.stage = "Extracting text"
        if extract_all(cat, books_dir, int(o.get("chunk_chars") or library.CHUNK_CHARS),
                       rechunk=bool(o.get("rechunk")), reextract=bool(o.get("reextract")),
                       log=self.say, stop_event=stop):
            LIB.save_catalog(cat)
        if o.get("exam") is not None and str(o.get("exam")).strip():
            cat["exam"] = str(o["exam"]).strip()
        if o.get("subject") and str(o["subject"]).strip():
            update_subject_and_abbrevs(cat, str(o["subject"]).strip())
        if not cat["books"]:
            LIB.save_catalog(cat)
            self.say("No PDF books in books/ yet. Add one or more PDFs above first.", "warn")
            return
        if o.get("extract_only"):
            LIB.save_catalog(cat)
            self.say("Extracted text from all books (skipped LLM reading).", "ok")
            return
        if stop.is_set():
            LIB.save_catalog(cat)
            self.say("Stopped. Progress so far is saved.", "warn")
            return

        usable = [c for c in cat["chunks"] if not c.get("skip")]
        recat = bool(o.get("recategorize"))
        reassign = bool(o.get("reassign"))
        vision_mode = str(o.get("vision_ocr") or "smart").strip().lower()
        if vision_mode not in ("smart", "all", "off"):
            vision_mode = "smart"
        base = llm.detect_llm(llm.normalize_base(o.get("base_url")) if o.get("base_url") else None)
        if not base:
            raise RuntimeError("Could not reach an LLM. Start it or set its address in Settings.")
        model = o.get("model") or (llm.list_models(base) or [None])[0]
        max_tokens = int(o.get("max_tokens") or 4096)
        workers = max(1, min(8, int(o.get("workers") or 1)))
        target_cats = max(2, min(40, int(o.get("categories") or 12)))
        self.say(f"LLM: {base}   model: {model or '(server default)'}   thinking: {'on' if llm.THINKING else 'off'}")

        if vision_mode != "off":
            self.stage = "Vision OCR"
            self.done = self.total = 0
            if vision_ocr_all(cat, base, model, mode=vision_mode, workers=workers, max_tokens=max_tokens,
                              log=self.say, stop_event=stop, progress=self.set_progress):
                usable = [c for c in cat["chunks"] if not c.get("skip")]
            if stop.is_set():
                LIB.save_catalog(cat)
                self.say("Stopped. Progress so far is saved — click Catalog books again to continue.", "warn")
                return

        work = (any(not c.get("summary") for c in usable) or any(not c.get("category") for c in usable)
                or not cat.get("categories") or recat or reassign)
        if not work:
            update_subject_and_abbrevs(cat, str(o["subject"]).strip() if o.get("subject") else None)
            LIB.save_catalog(cat)
            write_markdown(cat)
            self.say("Nothing new to read: the library is already up to date.", "ok")
            return

        self.stage = "Reading chunks"
        read_all(cat, base, model, workers, max_tokens, log=self.say, stop_event=stop, progress=self.set_progress)
        if stop.is_set():
            LIB.save_catalog(cat)
            self.say("Stopped. Progress so far is saved — click Catalog books again to continue.", "warn")
            return
        update_subject_and_abbrevs(cat, str(o["subject"]).strip() if o.get("subject") else None)

        everything = reassign
        if recat or not cat.get("categories"):
            self.stage = "Creating categories"
            self.done = self.total = 0
            n_read = sum(1 for c in cat["chunks"] if c.get("summary") and not c.get("skip"))
            self.say(f"Working out about {target_cats} categories from {n_read} chunk summaries ...")
            cat["categories"] = propose_categories(cat, base, model, target_cats, max(max_tokens, 4096), log=self.say)
            cat["categories_source"] = "llm"
            everything = True
            for c in cat["categories"]:
                self.say(f"  {c['id']}  {c['name']}: {c['description']}")
        LIB.save_catalog(cat)
        if stop.is_set():
            self.say("Stopped. Progress so far is saved.", "warn")
            return

        valid = {c["id"] for c in cat["categories"]}
        for c in cat["chunks"]:
            if c.get("category") and c["category"] not in valid:
                c.pop("category", None)
            c["also"] = [x for x in c.get("also") or [] if x in valid]

        self.stage = "Sorting chunks"
        assign_all(cat, base, model, max_tokens, everything=everything, log=self.say, stop_event=stop, progress=self.set_progress)
        LIB.save_catalog(cat)
        write_markdown(cat)
        if stop.is_set():
            self.say("Stopped. Progress so far is saved.", "warn")
        else:
            s = LIB.stats()
            self.say(f"Done. Library ready: {s['books']} book{'s' if s['books'] != 1 else ''}, "
                     f"{s['chunks']} chunks, {s['categories']} categories ({s['subject'] or 'study books'}).", "ok")


CATALOG_JOB = {"job": None}
CATALOG_LOCK = threading.Lock()


def start_job(opts):
    with CATALOG_LOCK:
        job = CATALOG_JOB["job"]
        if job and job.running:
            raise RuntimeError("A catalog build is already running.")
        job = CatalogJob(opts)
        CATALOG_JOB["job"] = job
        threading.Thread(target=job.run, name="catalog-books", daemon=True).start()
    return {"ok": True}


def stop_job():
    with CATALOG_LOCK:
        job = CATALOG_JOB["job"]
        if job:
            job.stop()
    return {"ok": True}


def save_meta(subject=None, exam=None):
    """Update the library's subject (site title) and exam name without re-cataloguing."""
    cat = LIB.catalog(reload=True)
    if subject is not None:
        s = str(subject).strip()[:80]
        cat["subject"] = s
        cat["subject_source"] = "user" if s else ""
    if exam is not None:
        cat["exam"] = str(exam).strip()[:100]
    LIB.save_catalog(cat)
    if os.path.exists(os.path.join(LIB.root, "catalog.md")):
        write_markdown(cat)
    return {"subject": cat.get("subject", ""), "exam": cat.get("exam", "")}


def save_categories(items):
    """Save user-edited categories [{id?, name, description}] into catalog.json."""
    with CATALOG_LOCK:
        job = CATALOG_JOB["job"]
        if job and job.running:
            raise RuntimeError("Stop the catalog job before editing categories.")
    cat = LIB.catalog(reload=True)
    used_ids = set()
    out = []
    next_n = 1
    for raw in items or []:
        name = re.sub(r"\s+", " ", str(raw.get("name") or "")).strip()[:80]
        if not name:
            continue
        cid = str(raw.get("id") or "").strip()
        if not cid or cid in used_ids or not re.fullmatch(r"c\d{2,}", cid):
            while f"c{next_n:02d}" in used_ids:
                next_n += 1
            cid = f"c{next_n:02d}"
        used_ids.add(cid)
        out.append({"id": cid, "name": name, "description": str(raw.get("description") or "").strip()[:300]})
    if not out:
        raise ValueError("Keep at least one category.")
    cat["categories"] = out
    cat["categories_source"] = "user"
    valid = {c["id"] for c in out}
    for c in cat.get("chunks") or []:
        if c.get("category") and c["category"] not in valid:
            c.pop("category", None)
        c["also"] = [x for x in c.get("also") or [] if x in valid]
    LIB.save_catalog(cat)
    write_markdown(cat)
    return out


def save_question_types(items):
    """Save user-edited question types [{key?, label, what, lead?}] into catalog.json."""
    cat = LIB.catalog(reload=True)
    cleaned = _clean_question_types(items)
    cat["question_types"] = cleaned
    cat["question_types_source"] = "user"
    LIB.save_catalog(cat)
    return cleaned


def job_status(since=0):
    job = CATALOG_JOB["job"]
    return {
        "pdfs": list_book_pdfs(),
        "categories": LIB.categories(),
        "question_types": LIB.catalog().get("question_types") or [],
        "library": LIB.stats(),
        "engines": dict(zip(("text", "toc"), library.engines())),
        "job": job.status(since) if job else {"idle": True, "running": False},
    }


def main():
    ap = argparse.ArgumentParser(description="Catalog the PDF books in books/ for the study apps (run this first).",
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="examples:\n" + "\n".join(l for l in __doc__.splitlines() if l.startswith("    python")))
    ap.add_argument("--books", default=os.path.join(APP_DIR, "books"), help="folder with the PDFs (default books/)")
    ap.add_argument("--categories", type=int, default=12, help="about how many categories to make (default 12)")
    ap.add_argument("--categories-file", help="text file with your own categories, one per line ('Name' or 'Name: description')")
    ap.add_argument("--recategorize", action="store_true", help="work out the categories again and re-sort every chunk")
    ap.add_argument("--reassign", action="store_true", help="keep the current categories, re-sort every chunk")
    ap.add_argument("--extract-only", action="store_true", help="only extract and chunk the text (no LLM)")
    ap.add_argument("--status", action="store_true", help="show what's in the library and exit")
    ap.add_argument("--subject", help="name the subject yourself (otherwise the LLM names it)")
    ap.add_argument("--exam", help="the exam you're preparing for (used in the difficulty descriptions), e.g. 'Certified Cat Butler exam'")
    ap.add_argument("--chunk-chars", type=int, default=library.CHUNK_CHARS, help=f"chunk size in characters (default {library.CHUNK_CHARS})")
    ap.add_argument("--rechunk", action="store_true", help="split books into chunks again with --chunk-chars (re-extracts if a better PDF engine is now installed; chunks are read again)")
    ap.add_argument("--reextract", action="store_true", help="re-extract text from every PDF and re-chunk (chunks are read again)")
    ap.add_argument("--vision-ocr", choices=["smart", "all", "off"], default="smart",
                    help="use a vision-capable LLM to transcribe pages: smart (scanned + tables/equations, default), all (every page), or off")
    ap.add_argument("--workers", type=int, default=1, help="LLM calls at a time while reading (needs a server with parallel slots)")
    ap.add_argument("--llm", help="LLM base URL (default: auto-detect localhost:18982)")
    ap.add_argument("--model", help="model name (default: first model the server lists)")
    ap.add_argument("--think", action="store_true", help="allow the model's thinking mode (off by default)")
    ap.add_argument("--max-tokens", type=int, default=4096, help="reply length limit per LLM call (default 4096)")
    args = ap.parse_args()
    llm.THINKING = args.think

    cat = LIB.catalog(reload=True)
    if args.status:
        status(cat)
        return
    text_engine, toc_engine = library.engines()
    say(f"PDF text: {text_engine or 'NONE (pip install pypdf)'}   table of contents: {toc_engine or 'none (pip install pypdf)'}")
    if not text_engine:
        sys.exit(1)
    os.makedirs(args.books, exist_ok=True)
    if extract_all(cat, args.books, args.chunk_chars, rechunk=args.rechunk, reextract=args.reextract):
        LIB.save_catalog(cat)
    if args.exam is not None:
        cat["exam"] = args.exam.strip()
    if args.subject:
        update_subject_and_abbrevs(cat, args.subject.strip())
    if not cat["books"]:
        LIB.save_catalog(cat)
        return
    if args.extract_only:
        LIB.save_catalog(cat)
        say(f"Extracted. Page text is in {os.path.relpath(os.path.join(LIB.root, 'text'), APP_DIR)}/ "
            "(open a file to check the text quality). Run without --extract-only to have the LLM read it.")
        return

    usable = [c for c in cat["chunks"] if not c.get("skip")]
    work = (any(not c.get("summary") for c in usable) or any(not c.get("category") for c in usable)
            or not cat.get("categories") or args.recategorize or args.reassign or args.categories_file or args.vision_ocr != "off")
    if not work:
        update_subject_and_abbrevs(cat, args.subject.strip() if args.subject else None)
        LIB.save_catalog(cat)
        md = write_markdown(cat)
        status(cat)
        print(f"\nNothing new to read: the library is up to date ({os.path.relpath(md, APP_DIR)}).")
        return
    base = llm.detect_llm(llm.normalize_base(args.llm) if args.llm else None)
    if not base:
        sys.exit("Could not reach an LLM. Start it, or give its address with --llm http://host:port")
    model = args.model or (llm.list_models(base) or [None])[0]
    say(f"LLM: {base}   model: {model or '(server default)'}   thinking: {'on' if llm.THINKING else 'off'}")
    try:
        if args.vision_ocr != "off":
            vision_ocr_all(cat, base, model, mode=args.vision_ocr, workers=args.workers, max_tokens=args.max_tokens)
        read_all(cat, base, model, args.workers, args.max_tokens)
    except KeyboardInterrupt:
        sys.exit("Stopped. Run again to continue.")
    update_subject_and_abbrevs(cat, args.subject.strip() if args.subject else None)

    everything = args.reassign
    if args.categories_file:
        new = read_categories_file(args.categories_file)
        if [(c["name"], c["description"]) for c in new] != [(c["name"], c.get("description", "")) for c in cat.get("categories") or []]:
            cat["categories"], cat["categories_source"] = new, "user"
            everything = True
            say(f"Using your {len(new)} categories from {args.categories_file}.")
    elif args.recategorize or not cat.get("categories"):
        say(f"Working out about {args.categories} categories from {sum(1 for c in cat['chunks'] if c.get('summary') and not c.get('skip'))} chunk summaries ...")
        cat["categories"] = propose_categories(cat, base, model, args.categories, max(args.max_tokens, 4096))
        cat["categories_source"] = "llm"
        everything = True
        for c in cat["categories"]:
            say(f"  {c['id']}  {c['name']}: {c['description']}")
    LIB.save_catalog(cat)
    valid = {c["id"] for c in cat["categories"]}
    for c in cat["chunks"]:  # a category deleted by hand: re-sort its chunks
        if c.get("category") and c["category"] not in valid:
            c.pop("category", None)
        c["also"] = [x for x in c.get("also") or [] if x in valid]
    assign_all(cat, base, model, args.max_tokens, everything=everything)
    LIB.save_catalog(cat)
    md = write_markdown(cat)
    print()
    status(cat)
    print(f"\nDone. Catalog: {os.path.relpath(LIB.catalog_path, APP_DIR)}   readable version: {os.path.relpath(md, APP_DIR)}")
    print("Next: python study_app.py   (or: python study_flashcards.py bank / python study_questions.py bank)")


if __name__ == "__main__":
    main()
