#!/usr/bin/env python3
"""
Study Flashcard Builder (from your PDF books)
---------------------------------------------
Writes flashcards from the books in your PDF library with a local LLM, fact-checks each one against the
book pages it came from, lets you accept / reject / edit them in a browser UI, and exports the accepted
cards to Anki. Builds the card bank (docs/cards/*.csv) for the static website too.

First catalog the books (once, and again whenever you add books):
    python catalog_books.py

Then:
    python study_flashcards.py                # serves on http://0.0.0.0:8000
    python study_flashcards.py --port 9000
    python study_flashcards.py --llm http://localhost:11434

Then open http://localhost:8000 (or http://<this-machine-ip>:8000 from another device on your network).
The "Review" tab generates cards for you to accept and export; the "Batch -> bank" tab pre-generates a
large bank (docs/cards/cards.csv) for the website.

The bank can also be built from the command line (same options as the Batch tab):
    python study_flashcards.py bank --levels 3-6 --count 24    # difficulty range 1-10
    python study_flashcards.py bank --levels 7-10 --count 8    # beyond exam level
    python study_flashcards.py bank --help

Requirements: Python 3.8+ and pypdf (for catalog_books.py).
Optional:     pip install genanki   -> enables native .apkg export
              (without it you can still export an Anki-importable .txt file)

LLM: works with any OpenAI-compatible server (llama.cpp, LM Studio, vLLM, text-generation-webui,
Ollama /v1 ...) and falls back to Ollama's native API. Thinking mode (e.g. Qwen3's <think> step) is
switched off for every request; pass --think to allow it.
"""

import argparse
import csv
import hashlib
import html
import io
import json
import os
import random
import re
import sys
import tempfile
import threading
import time
import urllib.parse
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import llm  # LLM client (llm.py, same folder)
import library  # the PDF library built by catalog_books.py (library.py, same folder)
import catalog_books  # PDF cataloguer + background job (catalog_books.py, same folder)
import study_dedupe  # near-duplicate check (study_dedupe.py, same folder)
from llm import (LLM_CANDIDATES, normalize_base, list_models, ping, detect_llm, chat,  # noqa: F401
                 json_items, _json_array)

try:
    import genanki  # optional
except ImportError:  # pragma: no cover
    genanki = None

LIB = library.LIB
NO_LIBRARY_HELP = ("No library yet. Put your PDF books in the books/ folder and run `python catalog_books.py`, "
                   "then reload this page.")


def subject():
    """The subject of the books as catalog_books.py named it, for use inside sentences ('feline management')."""
    s = LIB.subject().strip()
    if not s:
        return "the subject"
    return s[0].lower() + s[1:] if len(s) > 1 and s[1].islower() else s


def topics():
    """(name, category id) for every category in the library catalog: the topics of the apps."""
    return [(c["name"], c["id"]) for c in LIB.categories()]


# Kinds of content to emphasise, rotated between batches. catalog_books.py asks the LLM for ones that fit
# the books; these are used until then.
GENERIC_ANGLES = [
    "definitions and terminology",
    "key principles and how they work",
    "formulas, units and calculations",
    "specific values, limits and thresholds",
    "standards, rules and requirements",
    "methods, procedures and instruments",
    "applications and worked examples",
    "comparisons between similar concepts",
    "common mistakes and misconceptions",
]


def angles():
    return LIB.catalog().get("angles") or GENERIC_ANGLES


# Difficulty scale shown as the slider in the web UI: level -> (short name, audience, what to ask).
# {subject} and {exam} are filled in from the library catalog (catalog_books.py --exam "Certified Cat Butler exam").
DIFFICULTY_SCALE = {
    1: ("Basics", "someone meeting {subject} for the first time",
        "Core definitions and the single most important fact about each concept. Avoid numbers other than the most famous ones."),
    2: ("Fundamentals", "a student in an introductory {subject} course",
        "Standard terminology, basic principles, units, and simple one-step relationships."),
    3: ("Student", "an advanced student of {subject}",
        "Typical applications, the standard formulas and what each term in them means, key relationships between quantities."),
    4: ("Junior practitioner", "an entry-level practitioner or technician in {subject}",
        "Routine procedures, choosing and using common instruments and methods, interpreting common results, basic rules and limits."),
    5: ("Practitioner", "an experienced practitioner in {subject}",
        "Multi-step reasoning, standard methods and their limitations, typical values and when they apply."),
    6: ("Exam level", "a candidate preparing for {exam}",
        "Certification-exam detail: specific values, standards and requirements, multi-step calculations, "
        "telling apart look-alike concepts."),
    7: ("Senior specialist", "a senior specialist in {subject}",
        "Less common situations, exceptions to the rules, precise requirements, the derivations and assumptions behind "
        "formulas. Skip anything a generalist would know."),
    8: ("Expert", "a recognised expert in {subject}",
        "Exact values from tables, edge cases, special situations, the reasoning behind standards, subtle distinctions."),
    9: ("Subspecialist", "a subspecialist or researcher in {subject}",
        "Niche topics and deep theory, uncommon methods, fine distinctions between closely related concepts."),
    10: ("Stumper", "a world expert; most practitioners should get these wrong",
         "Obscure but verifiable details stated in the text, specific numeric values, and multi-step reasoning "
         "(a short scenario leading to one specific answer)."),
}
DEFAULT_DIFFICULTY = 5

# Level aliases accepted by --levels (none by default; kept so older banks with names still load).
DIFFICULTY = {}


def difficulty(level):
    """(name, audience, focus) for a level, with the subject and exam filled in."""
    name, audience, focus = DIFFICULTY_SCALE[level]
    subj = subject()
    exam = (LIB.catalog().get("exam") or "").strip()
    exam = (exam if exam.lower().startswith("the ") else "the " + exam) if exam else f"the professional certification exam in {subj}"
    return name, audience.format(subject=subj, exam=exam), focus


def difficulty_level(value):
    """Accept 1-10 (int or string); return an int 1-10."""
    if isinstance(value, str) and value.strip().lower() in DIFFICULTY:
        return DIFFICULTY[value.strip().lower()]
    try:
        return max(1, min(10, int(float(value))))
    except (TypeError, ValueError):
        return DEFAULT_DIFFICULTY


# How much book text goes into each prompt (characters; ~4 characters per token).
GEN_CHARS = 7000      # reference text given to the model when writing (about one chunk)
CHECK_CHARS = 9000    # passages given to the model when fact-checking a batch


# ----------------------------------------------------------------------------
# Matching quotes to source text
# ----------------------------------------------------------------------------
_STOP = set("""a an and are as at be by for from has have in is it its of on or that the this to was were
which with what who whom whose when where why how most more than other also may can not no used use
these those such into over each card answer question""".split())


def _terms(text):
    return {w for w in re.findall(r"[a-z0-9][a-z0-9\-]{2,}", (text or "").lower()) if w not in _STOP}


def relevant_passages(articles, cards, max_chars=CHECK_CHARS):
    """Pick the paragraphs of the articles most related to these cards (so facts deep in an
    article can be checked too). Returns text with '## Title' headers, in article order."""
    paras = []  # (article index, para index, title, text)
    for ai, (title, text, *_) in enumerate(articles):
        for pi, para in enumerate(p.strip() for p in re.split(r"\n\s*\n|\n(?=[A-Z][^\n]{0,60}\n)", text)):
            if len(para) > 40:
                paras.append((ai, pi, title, para))
    if not paras:
        return ""
    df = {}
    pterms = [_terms(p[3]) for p in paras]
    for ts in pterms:
        for w in ts:
            df[w] = df.get(w, 0) + 1
    chosen = {(paras[0][0], paras[0][1])}  # always keep the lead paragraph
    budget = max_chars - len(paras[0][3])
    for c in cards:
        want = _terms(" ".join([c.get("front", ""), c.get("back", ""), c.get("extra", "")]))
        scored = sorted(((sum(1.0 / df[w] for w in want & ts), i) for i, ts in enumerate(pterms)), reverse=True)
        for score, i in scored[:2]:  # the two best paragraphs per card
            key = (paras[i][0], paras[i][1])
            if score > 0 and key not in chosen and len(paras[i][3]) <= budget:
                chosen.add(key)
                budget -= len(paras[i][3]) + 2
    # Fill any room left with the paragraphs most related to the batch as a whole
    # (so a short article is simply included in full).
    want_all = _terms(" ".join(" ".join([c.get("front", ""), c.get("back", ""), c.get("extra", "")]) for c in cards))
    overall = sorted(range(len(paras)), key=lambda i: (-sum(1.0 / df[w] for w in want_all & pterms[i]), i))
    for i in overall:
        key = (paras[i][0], paras[i][1])
        if key not in chosen and len(paras[i][3]) + 2 <= budget:
            chosen.add(key)
            budget -= len(paras[i][3]) + 2
    out, last_title = [], None
    for ai, pi, title, para in paras:
        if (ai, pi) in chosen:
            if title != last_title:
                out.append(f"## {title}")
                last_title = title
            out.append(para)
    return "\n\n".join(out)


def _norm_quote(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9%<>=.\s]", " ", (s or "").lower())).strip()


def quote_in_text(quote, text):
    """True if the quote (or most of it) really appears in the text."""
    q, t = _norm_quote(quote), _norm_quote(text)
    if len(q) < 8:
        return False
    if q in t:
        return True
    words = q.split()
    if len(words) < 6:
        return False
    chunks = [" ".join(words[i:i + 5]) for i in range(0, len(words) - 4, 2)]
    return sum(ch in t for ch in chunks) >= max(1, int(len(chunks) * 0.6))


VERDICT_TAG = {"supported": "check::supported", "not_in_source": "check::not_in_source",
               "contradicted": "check::contradicted"}


CHECK_RULES = [
    "For each card, find the passage in the sources that best addresses the card's question, and decide "
    "whether that passage agrees with the card's ANSWER.",
    '- "evidence": the passage, copied word for word from the sources (at most 40 words). Use "" if the sources '
    "do not address the question at all.",
    '- "agrees": "yes" if the evidence confirms the answer; "no" if it states something different or incompatible '
    '(for example the card says a value increases but the source says it decreases); "partly" if the '
    'answer is only partly right; "unclear" if the evidence is related but does not settle it.',
    '- "note": one short sentence explaining your decision.',
    "Judge only from the sources, not from your own knowledge.",
]


def _derive_check(r, text, titles, source_ref=None, sources_by_id=None):
    """Turn the checker's {evidence, agrees, note} into a verdict. The code decides the verdict, so a
    model that finds contradicting evidence but mislabels it can't wave a wrong card through."""
    evidence = str(r.get("evidence") or "").strip()
    note = str(r.get("note") or "").strip()
    agrees = str(r.get("agrees") or "").strip().lower()
    if not agrees and r.get("verdict"):  # tolerate the older {"verdict": ...} format
        v = str(r["verdict"]).strip().lower().replace(" ", "_").replace("-", "_")
        agrees = {"supported": "yes", "contradicted": "no"}.get(v, "unclear")
    ref = source_ref
    if sources_by_id and evidence:
        sid = str(r.get("source") or "").strip().upper().strip("[]")
        found = sources_by_id.get(sid) if sid in sources_by_id else None
        if not found or not quote_in_text(evidence, found["text"]):
            found = next((x for x in sources_by_id.values() if quote_in_text(evidence, x["text"])), None)
        ref = found["ref"] if found else None
        ok = found is not None
    else:
        ok = bool(evidence) and quote_in_text(evidence, text)
    if not evidence:
        verdict = "not_in_source"
    elif not ok:
        verdict = "not_in_source"
        note = "The checker quoted text that isn't in the sources, so this wasn't verified."
        evidence, ref = "", None
    elif agrees in ("yes", "true", "supported"):
        verdict = "supported"
    elif agrees in ("no", "false", "partly", "partial", "partially", "contradicted"):
        verdict = "contradicted"
        if agrees.startswith("part"):
            note = ("Only partly right. " + note).strip()
    else:
        verdict = "not_in_source"  # related passage, but it doesn't settle the card
    out = {"verdict": verdict, "evidence": evidence[:400], "note": note[:300], "sources": titles}
    if ref and verdict != "not_in_source":
        out["source_ref"] = ref
    elif evidence:
        out["closest"] = True  # a related passage that doesn't confirm the card
        if ref:
            out["source_ref"] = ref
    return out


def check_cards(base, model, cards, articles, max_tokens=8192, source_label=None):
    """Fact-check cards against the book pages they were written from. articles: [(label, text, ref)], one per
    page. Sets card['check'] = {verdict, evidence, note, sources[, source_ref]};
    verdict: supported | not_in_source | contradicted | unchecked."""
    titles = [source_label] if source_label else list(dict.fromkeys(a[0] for a in articles))[:4]
    context = relevant_passages(articles, cards, max_chars=CHECK_CHARS)
    if not context:
        for c in cards:
            c["check"] = {"verdict": "unchecked", "note": "No book text to check against.", "sources": titles}
        return
    lines = [f"{i}. Q: {c['front']}\n   A: {c['back']}" for i, c in enumerate(cards, 1)]
    prompt = "\n".join([
        "Sources (pages from the textbooks):", "<<<", context, ">>>", "", *CHECK_RULES,
        "", "Cards:", *lines, "",
        'Return ONLY a JSON array with one object per card, e.g. '
        '[{"card": 1, "evidence": "...", "agrees": "yes", "note": "..."}]',
    ])
    raw = chat(base, model, [
        {"role": "system", "content": f"You are a meticulous fact-checker for study material on {subject()}. You compare "
                                      "flashcards with source text and output ONLY valid JSON."},
        {"role": "user", "content": prompt},
    ], temperature=0.0, max_tokens=max_tokens)
    by_card = {}
    for r in _json_array(raw):
        try:
            by_card[int(r.get("card"))] = r
        except Exception:
            pass
    first_ref = articles[0][2] if articles and len(articles[0]) > 2 else None
    for i, c in enumerate(cards, 1):
        r = by_card.get(i)
        if not r:
            c["check"] = {"verdict": "unchecked", "note": "The checker gave no verdict for this card.", "sources": titles}
            continue
        # credit the page the quote came from
        ref = None
        ev = str(r.get("evidence") or "")
        for t, x, *rest in articles:
            if ev and quote_in_text(ev, x):
                ref = rest[0] if rest else None
                break
        c["check"] = _derive_check(r, context, titles, source_ref=ref or first_ref)


# ----------------------------------------------------------------------------
# Second look for cards the pages they came from didn't confirm: search the whole library
# (every book, BM25 keyword index) for that card's specific fact, then check again.
# ----------------------------------------------------------------------------
def _search_queries(base, model, cards, topic, max_tokens):
    """One LLM call: search words for each card."""
    lines = [f"{i}. Q: {c['front']}\n   A: {c['back']}" for i, c in enumerate(cards, 1)]
    raw = chat(base, model, [
        {"role": "system", "content": "You write precise search queries for a textbook index. Output ONLY valid JSON."},
        {"role": "user", "content": "\n".join([
            f"These flashcards on {subject()} are about: {topic}.",
            "For each card, give 4-8 search words that would find the textbook passage confirming or refuting its answer: "
            "the most specific terms, names, quantities and units (no quotes, no AND/OR).",
            "", *lines, "",
            'Return ONLY a JSON array, e.g. [{"card": 1, "query": "..."}]'])},
    ], temperature=0.0, max_tokens=max_tokens)
    out = {}
    for r in _json_array(raw):
        try:
            out[int(r.get("card"))] = r
        except Exception:
            pass
    return out


def deep_check_cards(base, model, cards, topic, max_tokens=8192, log=None, exclude=()):
    """Second look for cards marked not_in_source: search every book in the library for that card's fact
    (leaving out the pages already checked) and re-check each card against the best pages found."""
    todo = [c for c in cards if (c.get("check") or {}).get("verdict") == "not_in_source"]
    if not todo or not LIB.exists():
        return
    queries = _search_queries(base, model, todo, topic, max_tokens)
    for i, c in enumerate(todo, 1):
        q = str((queries.get(i) or {}).get("query") or "").strip()
        terms = " ".join(sorted(_terms(c["front"] + " " + c["back"])))
        seen, hits = set(exclude), []
        for query in [x for x in (q, terms) if x]:
            for _, b, n in LIB.search(query, k=4, exclude=seen):
                hits.append((b, n))
                seen.add((b, n))
        hits = hits[:4]
        if not hits:
            c["check"]["searched"] = [f"Searched the library for '{q or terms[:60]}': nothing else found."]
            continue
        sources = {}
        for k, (b, n) in enumerate(hits, 1):
            ref = LIB.page_ref(b, n)
            text = relevant_passages([(ref["label"], LIB.page(b, n)["text"], ref)], [c], max_chars=2200)
            text = re.sub(r"^## [^\n]*\n+", "", text)
            if text:
                sources[f"S{k}"] = {"text": text, "ref": ref, "head": ref["label"]}
        searched = [f"Searched the library for '{q or terms[:60]}': " + ", ".join(x["head"] for x in sources.values())]
        if not sources:
            c["check"]["searched"] = searched
            continue
        blocks = [f"[{sid}] {x['head']}\n{x['text']}" for sid, x in sources.items()]
        raw = chat(base, model, [
            {"role": "system", "content": "You are a meticulous fact-checker. Output ONLY valid JSON."},
            {"role": "user", "content": "\n".join([
                "Sources:", "<<<", "\n\n".join(blocks), ">>>", "", *CHECK_RULES,
                '- "source": the id of the source the evidence comes from, e.g. "S1" or "S3".',
                "", f"Card:\nQ: {c['front']}\nA: {c['back']}", "",
                'Return ONLY a JSON array with one object, e.g. '
                '[{"card": 1, "evidence": "...", "source": "S1", "agrees": "yes", "note": "..."}]'])},
        ], temperature=0.0, max_tokens=max_tokens)
        res = _json_array(raw)
        if not res:
            c["check"]["searched"] = searched + ["The second check gave no answer."]
            continue
        prev = c["check"]
        new = _derive_check(res[0], "", prev.get("sources", []), sources_by_id=sources)
        new["searched"] = searched
        new["second_look"] = True
        if new["verdict"] == "not_in_source" and prev.get("evidence") and not new.get("evidence"):
            new.update({k: prev[k] for k in ("evidence", "closest", "source_ref") if k in prev})
        c["check"] = new
        if log:
            log(c, new)


def article_pages(articles):
    """The (book, page) pairs behind a list of articles, so the second look can search elsewhere."""
    return [(a[2]["book"], a[2]["page"]) for a in articles if len(a) > 2 and a[2] and a[2].get("book")]


# ----------------------------------------------------------------------------
# Card generation
# ----------------------------------------------------------------------------
def norm_text(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def parse_cards(text):
    data = json_items(text)
    cards = []
    for o in data or []:
        if not isinstance(o, dict):
            continue
        front = o.get("front") or o.get("question") or o.get("q")
        back = o.get("back") or o.get("answer") or o.get("a")
        if not front or not back:
            continue
        tags = o.get("tags") or []
        if isinstance(tags, str):
            tags = re.split(r"[,\s]+", tags)
        cards.append({
            "front": str(front).strip(),
            "back": str(back).strip(),
            "extra": str(o.get("extra") or o.get("explanation") or "").strip(),
            "tags": [re.sub(r"\s+", "_", str(t).strip()) for t in tags if str(t).strip()],
        })
    return cards


def book_grounding(req, topic, kind):
    """Reference text for one batch: (grounding dict or None, note or None). See library.Library.grounding."""
    if not req.get("use_books", req.get("use_web", True)):
        return None, None
    if not LIB.exists():
        return None, "No library yet (run catalog_books.py); written from the model's own knowledge."
    # room for a whole chunk, even when catalog_books.py was run with a larger --chunk-chars
    biggest = max([b.get("chunk_chars") or 0 for b in LIB.books().values()] + [0])
    books = req.get("books") or None
    g = LIB.grounding(topic, req.get("category") or req.get("wiki_query"), kind=kind,
                      max_chars=int(req.get("context_chars") or max(GEN_CHARS, biggest * 1.25)), books=books)
    if not g or not g["context"].strip():
        return None, f"Nothing in the library matched '{topic}'; written from the model's own knowledge."
    return g, None


def topic_line(topic, g):
    cat = LIB.category((g or {}).get("category")) or LIB.category(topic)
    return topic + (f" ({cat['description']})" if cat and cat.get("description") and cat["name"] == topic else "")


def generate_cards(req):
    base = req.get("base_url") or detect_llm()
    if not base:
        raise RuntimeError("No LLM reachable. Check the LLM address in Settings.")
    topic = req.get("topic") or subject()
    count = max(1, min(int(req.get("count", 8)), 20))
    level = difficulty_level(req.get("difficulty"))
    level_name, audience, level_focus = difficulty(level)
    angle = req.get("angle") or "mixed"
    if angle == "mixed":
        pool = angles()
        angle = ", ".join(random.sample(pool, min(3, len(pool))))
    avoid = [a for a in req.get("avoid", []) if a][-40:]
    use_books = req.get("use_books", req.get("use_web", True))
    g, web_note = book_grounding(req, topic, "cards")
    context = g["context"] if g else ""
    articles = g["articles"] if g else []

    sys_msg = (f"You are an expert in {subject()} and an experienced educator who writes high-yield, factually precise "
               "Anki flashcards from textbooks. You output ONLY valid JSON.")
    user = [
        f"Write {count} distinct flashcards about: {topic_line(topic, g)}.",
        f"Difficulty: level {level} of 10 ({level_name}). Write for {audience}.",
        f"At this level, ask about: {level_focus}",
        f"Emphasise, where the material allows: {angle}.",
        "Rules:",
        "- One testable fact per card (minimum information principle).",
        "- 'front' is a clear question; never put the answer in the question.",
        ("- 'front' may be a short scenario (up to 50 words) ending in a question."
         if level >= 8 else "- Keep 'front' to one or two sentences."),
        f"- 'back' is the short answer (ideally under {30 if level >= 8 else 20} words); give units with every number.",
        "- 'extra' is an optional one-sentence explanation, formula or mnemonic.",
        "- 'tags' is a list of 1-3 short lowercase tags.",
        "- Each card must make sense on its own: never refer to 'the text', 'the passage', 'this chapter' or 'the figure'.",
        "- Vary the card types: definitions, relationships, numbers/thresholds, methods, applications.",
    ]
    if context:
        user += ["- Only use facts stated in the reference text below; don't add facts it doesn't contain. If it has "
                 "fewer good facts than asked for, write fewer cards."]
    else:
        user += ["- Only include facts you are certain of; skip anything you are unsure of."]
    if level >= 7:
        user += [
            "- Every card must be genuinely hard for the audience above; do not include basic textbook facts.",
            "- Hard does not mean uncertain: each card needs one unambiguous, verifiable correct answer.",
        ]
    if avoid:
        user.append("Do NOT repeat or rephrase any of these existing questions:\n- " + "\n- ".join(avoid))
    if context:
        user.append(f"Reference text ({g['about']}):\n<<<\n{context}\n>>>")
    user.append('Return ONLY a JSON array, e.g. [{"front": "...", "back": "...", "extra": "...", "tags": ["..."]}]')

    raw = chat(base, req.get("model"), [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "\n".join(user)},
    ], temperature=float(req.get("temperature", 0.7)), max_tokens=int(req.get("max_tokens") or 8192))

    cards = parse_cards(raw)
    seen = {norm_text(a) for a in avoid}
    out = []
    topic_tag = "study::" + re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")
    for c in cards:
        k = norm_text(c["front"])
        if not k or k in seen:
            continue
        seen.add(k)
        c["topic"] = topic
        c["difficulty"] = level
        c["tags"] = sorted(set(c["tags"] + [topic_tag, f"difficulty::{level}"]))
        c["source"] = ("LLM + " + g["source"]) if g else "LLM"
        c["section"] = g["chunk"] if g else ""
        out.append(c)
    if not out and cards:
        raise RuntimeError(f"All {len(cards)} cards the model wrote repeated existing ones.")
    if not out:
        raise RuntimeError("The model's reply could not be parsed into cards. Try again or use a different model.\n\nReply started with: " + (raw or "")[:300])

    check_note = None
    if use_books and req.get("verify", True):
        if articles:
            mt = int(req.get("max_tokens") or 8192)
            try:
                check_cards(base, req.get("model"), out, articles, max_tokens=mt, source_label=g["source"])
                if req.get("deep_check", True):
                    try:
                        deep_check_cards(base, req.get("model"), out, topic, max_tokens=mt, exclude=article_pages(articles))
                    except Exception as ex:
                        check_note = f"Library search failed ({str(ex).splitlines()[0][:120]})."
            except Exception as ex:
                check_note = f"Fact-check failed ({str(ex).splitlines()[0][:120]}); cards are unchecked."
                for c in out:
                    c["check"] = {"verdict": "unchecked", "note": check_note, "sources": [g["source"]]}
        else:
            for c in out:
                c["check"] = {"verdict": "unchecked", "note": "The library had no text to check against.", "sources": []}
        for c in out:
            tag = VERDICT_TAG.get(c["check"]["verdict"])
            if tag:
                c["tags"] = sorted(set(c["tags"] + [tag]))
            ref = c["check"].get("source_ref") if c["check"]["verdict"] != "not_in_source" else None
            c["source"] = c["source"] + f" | check: {c['check']['verdict'].replace('_', ' ')}" + (f" ({ref['label']})" if ref else "")
    counts = {}
    for c in out:
        v = (c.get("check") or {}).get("verdict")
        if v:
            counts[v] = counts.get(v, 0) + 1
    note = "; ".join(x for x in (web_note, check_note) if x) or None
    return {"cards": out, "note": note, "web_error": None, "base_url": base, "check_counts": counts,
            "source": g["source"] if g else None}


def mark_duplicates(items, kind):
    """Review tab: flag items that duplicate something already in docs/<kind>/ (see study_dedupe.py)."""
    try:
        idx = study_dedupe.cached_folder_index(os.path.join(APP_DIR, "docs", kind), kind)
    except Exception:
        return
    for it in items:
        m = idx.find(it)
        if m:
            r = m[1].ref["row"]
            it["duplicate"] = {"score": round(m[0], 2), "file": m[1].ref["file"],
                               "text": (r.get("front") if kind == "cards" else r.get("stem", ""))[:200],
                               "answer": r.get("back", "") if kind == "cards" else study_dedupe.answer_text(r)}


# ----------------------------------------------------------------------------
# Anki export
# ----------------------------------------------------------------------------
def _anki_math(s):
    """Convert $...$ / $$...$$ to Anki's native MathJax delimiters \\(...\\) / \\[...\\]."""
    s = re.sub(r"\$\$(.+?)\$\$", r"\\[\1\\]", s, flags=re.S)
    return re.sub(r"(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)\$", r"\\(\1\\)", s)


def to_html(s):
    return _anki_math(html.escape(s or "")).replace("\r\n", "\n").replace("\n", "<br>")


def stable_id(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16) | (1 << 30)


def back_html(c):
    b = to_html(c.get("back"))
    if c.get("extra"):
        b += "<br><br><small style='color:#666'>" + to_html(c["extra"]) + "</small>"
    return b


def export_txt(cards, deck):
    """Anki 2.1.55+ text import file with header directives."""
    lines = [
        "#separator:tab", "#html:true", "#notetype:Basic",
        f"#deck:{deck}", "#tags column:3",
    ]
    for c in cards:
        f = to_html(c.get("front")).replace("\t", " ")
        b = back_html(c).replace("\t", " ")
        t = " ".join(c.get("tags") or [])
        lines.append(f"{f}\t{b}\t{t}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def export_apkg(cards, deck):
    model = genanki.Model(
        stable_id("study-flashcards-model-v1"), "Study Flashcard",
        fields=[{"name": "Front"}, {"name": "Back"}, {"name": "Extra"}, {"name": "Source"}],
        templates=[{
            "name": "Card 1",
            "qfmt": "<div class='front'>{{Front}}</div>",
            "afmt": "{{FrontSide}}<hr id=answer><div class='back'>{{Back}}</div>"
                    "{{#Extra}}<div class='extra'>{{Extra}}</div>{{/Extra}}"
                    "<div class='src'>{{Source}}</div>",
        }],
        css=".card{font-family:-apple-system,Segoe UI,Roboto,sans-serif;font-size:20px;"
            "text-align:center;color:#222;background:#fff}.back{font-weight:600}"
            ".extra{margin-top:14px;font-size:16px;color:#555}.src{margin-top:18px;"
            "font-size:11px;color:#999}.nightMode .card{color:#eee;background:#222}",
    )
    d = genanki.Deck(stable_id("deck:" + deck), deck)
    for c in cards:
        d.add_note(genanki.Note(
            model=model,
            fields=[to_html(c.get("front")), to_html(c.get("back")),
                    to_html(c.get("extra")), to_html(c.get("source"))],
            tags=[re.sub(r"\s+", "_", t) for t in (c.get("tags") or [])],
            guid=genanki.guid_for(c.get("front"), deck),
        ))
    fd, path = tempfile.mkstemp(suffix=".apkg")
    os.close(fd)
    try:
        genanki.Package(d).write_to_file(path)
        with open(path, "rb") as fh:
            return fh.read()
    finally:
        os.remove(path)


# ----------------------------------------------------------------------------
# Card bank: pre-generated cards for the GitHub Pages site (docs/cards/*.csv)
# Used by the "Batch -> bank" tab and by `python study_flashcards.py bank ...`.
# ----------------------------------------------------------------------------
APP_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BANK = "docs/cards/cards.csv"
LEGACY_BANK = "docs/cards.csv"   # where the bank lived before banks moved into docs/cards/
BANK_FIELDS = ["id", "topic", "level", "front", "back", "extra", "tags", "source", "created", "check", "evidence",
               "check_source", "check_url", "section"]
BANK_DEFAULT_LEVELS = [3, 4, 5, 6]  # Batch tab default range: med student -> fellow


def bank_level(value):
    """Bank 'level' column -> int 1-10. Older banks used student/resident/fellow (= 3/5/6)."""
    return difficulty_level(value if str(value or "").strip() else DEFAULT_DIFFICULTY)


def level_label(n):
    return f"L{n} {DIFFICULTY_SCALE[n][0]}"


def parse_levels(text):
    """'3-8', '3,5,6', 'fellow', or a mix like 'student,7-9' -> sorted list of ints 1-10."""
    out = set()
    for part in str(text).split(","):
        part = part.strip().lower()
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", part)
        if m:
            a, b = sorted((int(m.group(1)), int(m.group(2))))
            if a < 1 or b > 10:
                raise ValueError(f"Level range {part!r} must be within 1-10")
            out.update(range(a, b + 1))
        elif part in DIFFICULTY or (part.isdigit() and 1 <= int(part) <= 10):
            out.add(difficulty_level(part))
        else:
            extra = f", or {', '.join(DIFFICULTY)}" if DIFFICULTY else ""
            raise ValueError(f"Unknown level {part!r}. Use numbers 1-10 or a range like 3-8{extra}")
    return sorted(out)


def card_id(front):
    return hashlib.sha1(norm_text(front).encode()).hexdigest()[:12]


def bank_path(p, restrict=True):
    """Resolve a bank file path. From the web UI it must be a .csv inside the app folder."""
    p = (p or DEFAULT_BANK).strip()
    full = os.path.abspath(p if os.path.isabs(p) or not restrict else os.path.join(APP_DIR, p))
    if not full.lower().endswith(".csv"):
        raise ValueError("The bank file must be a .csv file.")
    if restrict and os.path.commonpath([full, APP_DIR]) != APP_DIR:
        raise ValueError("The bank file must be inside the app's folder (e.g. docs/cards/cards.csv).")
    return full


def show_path(full):
    rel = os.path.relpath(full, APP_DIR)
    return full if rel.startswith("..") else rel.replace(os.sep, "/")


def write_manifest(path):
    """Keep <folder>/index.json listing the CSV banks in a docs/cards/ or docs/questions/ folder.
    The GitHub Pages sites read it to find every bank file (a static site can't list a folder)."""
    folder = os.path.dirname(os.path.abspath(path))
    if os.path.basename(folder) not in ("cards", "questions"):
        return
    try:
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(".csv"))
        tmp = os.path.join(folder, "index.json.tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"files": files, "updated": time.strftime("%Y-%m-%d %H:%M")}, fh, indent=1)
        os.replace(tmp, os.path.join(folder, "index.json"))
        qts = {q["key"]: q["label"] for q in (LIB.catalog().get("question_types") or []) if q.get("key") and q.get("label")}
        if LIB.subject() or qts:  # docs/site.json: lets the website name itself and label question types
            site = os.path.join(os.path.dirname(folder), "site.json")
            with open(site + ".tmp", "w", encoding="utf-8") as fh:
                json.dump({"subject": LIB.subject(), "exam": LIB.catalog().get("exam", ""), "question_types": qts}, fh)
            os.replace(site + ".tmp", site)
    except OSError as ex:
        print(f"Couldn't update {folder}/index.json: {ex}")


def refresh_manifests():
    """Rebuild index.json in docs/cards/ and docs/questions/ (when they exist), so CSV files copied in by hand
    are listed too. Runs whenever either app or `bank` command starts."""
    for sub in ("cards", "questions"):
        folder = os.path.join(APP_DIR, "docs", sub)
        if os.path.isdir(folder):
            write_manifest(os.path.join(folder, "_.csv"))


def migrate_legacy_bank(legacy=LEGACY_BANK, new=DEFAULT_BANK):
    """Banks used to be one file next to the page (docs/cards.csv). Move it into its folder once, so the
    site finds it with the others. Does nothing if the new file already exists."""
    old_p, new_p = os.path.join(APP_DIR, legacy), os.path.join(APP_DIR, new)
    if os.path.exists(old_p) and not os.path.exists(new_p):
        os.makedirs(os.path.dirname(new_p), exist_ok=True)
        os.replace(old_p, new_p)
        write_manifest(new_p)
        print(f"Moved {legacy} to {new} (banks now live in that folder; the site reads every .csv in it).")


BANK_FILE_LOCK = threading.RLock()


def load_bank(path):
    with BANK_FILE_LOCK:
        if not os.path.exists(path):
            return []
        with open(path, newline="", encoding="utf-8") as fh:
            rows = [dict(r) for r in csv.DictReader(fh)]
    for r in rows:  # store levels as numbers 1-10
        r["level"] = str(bank_level(r.get("level")))
    return rows


def save_bank(path, rows):
    with BANK_FILE_LOCK:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        rows = sorted(rows, key=lambda r: (r["topic"], bank_level(r["level"])))
        tmp = path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=BANK_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
        write_manifest(path)


def bank_summary(path):
    rows = load_bank(path)
    stats = {}
    for r in rows:
        stats.setdefault(r.get("topic", ""), {}).setdefault(r.get("level", ""), 0)
        stats[r["topic"]][r["level"]] += 1
    checks = {}
    for r in rows:
        v = r.get("check") or "unchecked"
        checks[v] = checks.get(v, 0) + 1
    return {"path": show_path(path), "exists": os.path.exists(path), "total": len(rows),
            "stats": stats, "levels": sorted({int(r["level"]) for r in rows}), "checks": checks}


def bank_url(ref):
    """Links into the PDFs only work in the local app, so banks (for the website) keep no URL for book pages."""
    ref = ref or {}
    return "" if ref.get("kind") == "book" else ref.get("url", "")


def deck_name():
    return LIB.subject().capitalize() if LIB.subject() else "Study cards"


def book_list():
    """Catalogued books for the web UI book filter."""
    return [{"id": bid, "title": LIB.book_title(bid), "pages": b.get("pages") or 0}
            for bid, b in sorted(LIB.books().items(), key=lambda x: x[1].get("file", ""))]


def card_to_row(c):
    ck = c.get("check") or {}
    v = "" if ck.get("stale") else (ck.get("verdict") or "")
    ref = ck.get("source_ref") or {}
    tags = [t for t in (c.get("tags") or []) if not t.startswith("check::")]
    if v in VERDICT_TAG:
        tags.append(VERDICT_TAG[v])
    return {
        "id": c.get("id") or card_id(c["front"]),
        "topic": c.get("topic", ""),
        "level": str(difficulty_level(c.get("difficulty") or c.get("level"))),
        "front": c["front"],
        "back": c["back"],
        "extra": c.get("extra", ""),
        "tags": " ".join(sorted(set(tags))),
        "source": c.get("source", "LLM"),
        "created": c.get("created") or time.strftime("%Y-%m-%d"),
        "check": v,
        "evidence": ck.get("evidence", "") if v != "contradicted"
        else (ck.get("evidence", "") + (" | " + ck["note"] if ck.get("note") else "")),
        "check_source": ref.get("label", "") if v in ("supported", "contradicted") else "",
        "check_url": bank_url(ref) if v in ("supported", "contradicted") else "",
        "section": c.get("section", ""),
    }


def add_to_bank(path, cards):
    with BANK_FILE_LOCK:
        job = BATCH["job"]
        if job and job.running and os.path.abspath(job.o["out"]) == os.path.abspath(path):
            raise RuntimeError("A bank build is writing to this file right now. Try again when it has finished.")
        rows = load_bank(path)
        seen = {norm_text(r["front"]) for r in rows}
        folder = os.path.dirname(os.path.abspath(path))
        idx = (study_dedupe.folder_index(folder, "cards", skip_path=path) if os.path.basename(folder) == "cards"
               else study_dedupe.DupIndex("cards"))
        for r in rows:
            idx.add(r)
        added = near = 0
        for c in cards:
            if not c.get("front") or not c.get("back") or norm_text(c["front"]) in seen:
                continue
            if idx.find(c):
                near += 1
                continue
            seen.add(norm_text(c["front"]))
            idx.add(c)
            rows.append(card_to_row(c))
            added += 1
        if added:
            save_bank(path, rows)
        return {"added": added, "skipped": len(cards) - added, "near_duplicates": near, "total": len(rows),
                "path": show_path(path)}


def topic_list(kind):
    """Topics for the web UI: every category, with how much of it has been used to write this kind of item."""
    cov = LIB.coverage(kind)
    out = []
    for c in LIB.categories():
        used, total = cov.get(c["id"], (0, 0))
        out.append({"name": c["name"], "cat": c["id"], "description": c.get("description", ""), "chunks": total, "used": used})
    return out


def parse_topics(raw):
    """Web UI topics [{name, cat}] -> [(name, category id or the name for a custom topic)]."""
    return [(str(t["name"]).strip(), str(t.get("cat") or t.get("wiki") or t["name"]).strip())
            for t in raw or [] if str(t.get("name", "")).strip()]


def cli_topics(only, custom):
    """--topics / --custom -> [(name, category id)]. Exits with a message if nothing matches."""
    if not LIB.exists():
        sys.exit(NO_LIBRARY_HELP)
    tps = topics()
    if only:
        wanted = [t.strip().lower() for t in only.split(",") if t.strip()]
        tps = [t for t in tps if any(w in t[0].lower() or w == t[1].lower() for w in wanted)]
        if not tps and not custom:
            sys.exit(f"No categories match {only!r}. Categories: " + "; ".join(f"{i} {n}" for n, i in topics())
                     + ". Use --custom for other topics.")
    tps += [(c, c) for c in custom or []]
    if not tps:
        sys.exit("The library has no categories yet. Run `python catalog_books.py` to finish cataloguing.")
    return tps


def say_library(say, use_books, o, kind):
    if not use_books:
        say("Book grounding: off (written from the model's own knowledge, not fact-checked)")
        return
    s = LIB.stats()
    if not s["exists"]:
        say("ERROR: " + NO_LIBRARY_HELP + " Continuing without the books.", "error")
        return
    say(f"Library: {s['books']} books, {s['chunks']} chunks, {s['categories']} categories ({s['subject'] or 'subject not named'})")
    what = "questions" if kind == "questions" else "cards"
    say("Fact-check: " + ("on" + (" + search of the rest of the library" if o.get("deep_check", True) else "")
                          + (f", contradicted {what} left out" if o.get("drop_contradicted", True) else "")
                          if o.get("verify", True) else "off"))


class BankBuild:
    """One bank-building run: tops every (topic, level) pair up to `count` cards.

    Saves the CSV after every LLM call, so it can be stopped and resumed at any time.
    Runs in a background thread for the web UI, or directly for the command line.
    """

    def __init__(self, opts, echo=False):
        self.o = opts
        self.echo = echo
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.log = deque(maxlen=500)
        self.seq = 0
        self.running = False
        self.finished = False
        self.error = None
        self.contact_error = None
        self.added = self.needed = self.pairs_total = self.pairs_done = self.bank_total = self.dropped = 0
        self.checks = {}
        self.current = None
        self.started = self.ended = None

    def say(self, msg, kind="info"):
        with self.lock:
            self.seq += 1
            self.log.append({"i": self.seq, "t": time.strftime("%H:%M:%S"), "msg": msg, "kind": kind})
        if self.echo:
            print(msg, flush=True)

    def stop(self):
        if self.running and not self.stop_event.is_set():
            self.stop_event.set()
            self.say("Stopping after the current LLM call...", "warn")

    def status(self, since=0):
        with self.lock:
            log = [e for e in self.log if e["i"] > since]
        elapsed = ((self.ended or time.time()) - self.started) if self.started else 0
        rate = self.added / elapsed * 60 if elapsed > 5 and self.added else None
        left = max(0, self.needed - self.added)
        return {
            "running": self.running, "stopping": self.running and self.stop_event.is_set(),
            "finished": self.finished, "stopped": self.stop_event.is_set(), "error": self.error,
            "contact_error": self.contact_error, "out": show_path(self.o["out"]),
            "added": self.added, "needed": self.needed, "bank_total": self.bank_total,
            "pairs_total": self.pairs_total, "pairs_done": self.pairs_done, "current": self.current,
            "elapsed_s": round(elapsed), "rate": rate, "checks": self.checks, "dropped": self.dropped,
            "eta_s": round(left / rate * 60) if rate and self.running else None, "log": log,
        }

    def run(self):
        self.running, self.started = True, time.time()
        try:
            self._run()
        except Exception as ex:
            self.error = str(ex)
            self.say("Stopped with an error: " + str(ex), "error")
        finally:
            self.running, self.finished, self.ended, self.current = False, True, time.time(), None

    def _run(self):
        o, stop = self.o, self.stop_event
        base = detect_llm(o.get("base_url"))
        if not base:
            raise RuntimeError("Could not reach an LLM. Start it, or set its address in Settings / with --llm.")
        model = o.get("model") or (list_models(base) or [None])[0]
        self.say(f"LLM: {base}   model: {model or '(server default)'}   thinking: {'on' if llm.THINKING else 'off'}")
        say_library(self.say, o["use_books"], o, "cards")

        path = o["out"]
        rows = load_bank(path)
        seen = {norm_text(r["front"]) for r in rows}
        self.bank_total = len(rows)
        self.say(f"Bank: {show_path(path)} ({len(rows)} existing cards)")
        # near-duplicate check against every card bank in the folder (all topics), see study_dedupe.py
        dup_idx = None
        if o.get("dedupe", True):
            folder = os.path.dirname(os.path.abspath(path))
            if os.path.basename(folder) == "cards":
                dup_idx = study_dedupe.folder_index(folder, "cards", skip_path=path)
            else:
                dup_idx = study_dedupe.DupIndex("cards")
            for r in rows:
                dup_idx.add(r)
            self.say(f"Duplicate check: on (similarity >= {dup_idx.threshold:.2f}, against {len(dup_idx.items)} cards)")

        jobs = []
        for name, cat in o["topics"]:
            for lvl in o["levels"]:
                have = sum(1 for r in rows if r["topic"] == name and r["level"] == str(lvl))
                if have < o["count"]:
                    jobs.append((name, cat, lvl, have))
        self.pairs_total = len(jobs)
        self.needed = sum(o["count"] - h for *_, h in jobs)
        if not jobs:
            self.say(f"Nothing to do: every selected topic/level already has {o['count']} cards.", "ok")
            return
        self.say(f"Levels: {', '.join(level_label(l) for l in o['levels'])}")
        self.say(f"{len(jobs)} topic/level pairs need {self.needed} more cards.")

        notes_seen = set()
        try:
            for ji, (name, cat, lvl, have) in enumerate(jobs, 1):
                if stop.is_set():
                    break
                self.current = {"topic": name, "level": lvl, "label": level_label(lvl), "index": ji}
                angle_i, stalls = 0, 0
                ANGLES = angles()
                while have < o["count"] and stalls < 3 and not stop.is_set():
                    n = min(o["batch"], o["count"] - have)
                    angle = ANGLES[(angle_i + ji) % len(ANGLES)]  # rotate the focus for coverage
                    angle_i += 1
                    avoid = study_dedupe.avoid_sample([r["front"] for r in rows if r["topic"] == name], 40)
                    res = None
                    for attempt in range(o.get("retries", 2) + 1):
                        if stop.is_set():
                            break
                        try:
                            res = generate_cards({
                                "base_url": base, "model": model, "topic": name, "category": cat,
                                "count": n, "difficulty": lvl, "angle": angle, "use_books": o["use_books"],
                                "books": o.get("books") or None,
                                "verify": o.get("verify", True), "deep_check": o.get("deep_check", True),
                                "temperature": o.get("temperature", 0.7), "avoid": avoid,
                                "max_tokens": o.get("max_tokens", 8192),
                            })
                            break
                        except Exception as ex:
                            self.say(f"  {name} [L{lvl}] attempt {attempt + 1} failed: {str(ex).splitlines()[0][:160]}", "warn")
                    if not res:
                        stalls += 1
                        continue
                    new, dropped, counts, dups = 0, 0, {}, 0
                    for c in res["cards"]:
                        if have + new >= o["count"]:
                            break  # the model sent more than asked for; keep the bank at the target
                        k = norm_text(c["front"])
                        if k in seen:
                            dups += 1
                            continue
                        seen.add(k)
                        if dup_idx is not None and dup_idx.find(c):
                            dups += 1
                            continue
                        ck = c.get("check") or {}
                        v = ck.get("verdict")
                        if v:
                            counts[v] = counts.get(v, 0) + 1
                            self.checks[v] = self.checks.get(v, 0) + 1
                        if v == "contradicted" and o.get("drop_contradicted", True):
                            dropped += 1
                            continue
                        if dup_idx is not None:
                            dup_idx.add(c)
                        rows.append({
                            "id": card_id(c["front"]), "topic": name, "level": str(lvl),
                            "front": c["front"], "back": c["back"], "extra": c.get("extra", ""),
                            "tags": " ".join(c.get("tags") or []), "source": c.get("source", "LLM"),
                            "created": time.strftime("%Y-%m-%d"),
                            "check": v or "", "evidence": ck.get("evidence", "") if v != "contradicted"
                            else (ck.get("evidence", "") + (" | " + ck["note"] if ck.get("note") else "")),
                            "check_source": (ck.get("source_ref") or {}).get("label", "") if v in ("supported", "contradicted") else "",
                            "check_url": bank_url(ck.get("source_ref")) if v in ("supported", "contradicted") else "",
                            "section": c.get("section", ""),
                        })
                        new += 1
                    have += new
                    self.added += new
                    self.dropped += dropped
                    stalls = stalls + 1 if new == 0 else 0
                    save_bank(path, rows)
                    self.bank_total = len(rows)
                    ck_txt = (f"   check: {counts.get('supported', 0)} supported, {counts.get('not_in_source', 0)} not in source, "
                              f"{counts.get('contradicted', 0)} contradicted" + (f" (left out)" if dropped else "")
                              + (f", {counts['unchecked']} unchecked" if counts.get("unchecked") else "")) if counts else ""
                    self.dups = getattr(self, "dups", 0) + dups
                    self.say(f"[{ji}/{len(jobs)}] {name} [L{lvl}] +{new} -> {have}/{o['count']}{ck_txt}"
                             + (f"; {dups} duplicate{'s' if dups != 1 else ''} skipped" if dups else ""), "ok")
                    if res.get("note") and res["note"] not in notes_seen:
                        notes_seen.add(res["note"])
                        self.say("  note: " + res["note"], "warn")
                if stalls >= 3 and have < o["count"] and not stop.is_set():
                    self.say(f"  Moving on from {name} [L{lvl}] at {have}/{o['count']}: the last 3 batches added nothing new "
                             "(the model kept repeating existing cards, or its replies were unusable).", "warn")
                self.pairs_done = ji
        except KeyboardInterrupt:
            stop.set()
        save_bank(path, rows)
        self.bank_total = len(rows)
        self.say(("Stopped. " if stop.is_set() else "Done. ")
                 + f"Added {self.added} cards; the bank now has {len(rows)} ({show_path(path)})."
                 + (f" Left out {self.dropped} contradicted cards." if self.dropped else "")
                 + (f" Skipped {self.dups} duplicates." if getattr(self, "dups", 0) else ""), "ok")


BATCH = {"job": None}
BATCH_LOCK = threading.Lock()


def start_batch(req):
    def clamp(v, lo, hi, default):
        try:
            return max(lo, min(hi, int(v)))
        except (TypeError, ValueError):
            return default
    topics = parse_topics(req.get("topics"))
    try:
        raw = req.get("levels") or []
        levels = parse_levels(",".join(str(x) for x in raw) if isinstance(raw, list) else raw)
    except ValueError as ex:
        raise ValueError(str(ex))
    if not topics:
        raise ValueError("Pick at least one topic.")
    if not levels:
        raise ValueError("Pick at least one level.")
    opts = {
        "topics": topics, "levels": levels,
        "count": clamp(req.get("count"), 1, 1000, 24), "batch": clamp(req.get("batch"), 1, 20, 8),
        "use_books": bool(req.get("use_books", req.get("use_web", True))), "books": req.get("books") or None,
        "out": bank_path(req.get("out")),
        "verify": bool(req.get("verify", True)), "drop_contradicted": bool(req.get("drop_contradicted", True)),
        "deep_check": bool(req.get("deep_check", True)),
        "base_url": normalize_base(req.get("base_url")) or None, "model": req.get("model") or None,
        "temperature": float(req.get("temperature") or 0.7), "max_tokens": 8192, "retries": 2,
    }
    with BATCH_LOCK:
        job = BATCH["job"]
        if job and job.running:
            raise RuntimeError("A bank build is already running.")
        job = BankBuild(opts)
        BATCH["job"] = job
        threading.Thread(target=job.run, name="bank-build", daemon=True).start()
    return {"ok": True}


def bank_cli(argv):
    ap = argparse.ArgumentParser(
        prog="study_flashcards.py bank",
        description="Build or top up the card bank (docs/cards/cards.csv) for the GitHub Pages site. "
                    "Safe to stop with Ctrl+C and re-run: it only adds what's missing.")
    ap.add_argument("--out", default=os.path.join(APP_DIR, "docs", "cards", "cards.csv"),
                    help="CSV to write/extend (default docs/cards/cards.csv; the site reads every .csv in docs/cards/)")
    ap.add_argument("--count", type=int, default=24, help="target cards per topic per level (default 24)")
    ap.add_argument("--levels", default="3-6",
                    help="difficulty levels 1-10: a range (3-8) or a list (3,5,6); default 3-6")
    ap.add_argument("--topics", help="only categories whose name or id contains one of these (comma list; default: all)")
    ap.add_argument("--custom", action="append", help="extra topic, written from pages found by searching the library (repeatable)")
    ap.add_argument("--batch", type=int, default=8, help="cards requested per LLM call (default 8, max 20)")
    ap.add_argument("--llm", help="LLM base URL (default: auto-detect localhost:18982)")
    ap.add_argument("--model", help="model name (default: first model the server lists)")
    ap.add_argument("--think", action="store_true", help="allow the model's thinking mode (off by default)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=8192, help="reply length limit per LLM call (default 8192)")
    ap.add_argument("--no-books", "--no-web", dest="no_books", action="store_true",
                    help="write from the model's own knowledge instead of the books (also skips the fact-check)")
    ap.add_argument("--no-check", action="store_true", help="don't fact-check cards against the book pages")
    ap.add_argument("--keep-contradicted", action="store_true", help="keep cards the fact-check says a source contradicts")
    ap.add_argument("--no-extra-lookups", action="store_true",
                    help="don't search the rest of the library for cards their own pages don't confirm")
    ap.add_argument("--no-dedupe", action="store_true", help="don't skip near-duplicates of cards already in the bank folder")
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args(argv)
    migrate_legacy_bank()
    refresh_manifests()

    llm.THINKING = args.think
    try:
        levels = parse_levels(args.levels)
    except ValueError as ex:
        sys.exit(str(ex))
    if not levels:
        sys.exit("No levels given.")
    topics = cli_topics(args.topics, args.custom)
    job = BankBuild({
        "topics": topics, "levels": levels, "count": args.count, "batch": max(1, min(20, args.batch)),
        "use_books": not args.no_books, "out": bank_path(args.out, restrict=False),
        "verify": not args.no_check, "drop_contradicted": not args.keep_contradicted,
        "deep_check": not args.no_extra_lookups, "dedupe": not args.no_dedupe,
        "base_url": normalize_base(args.llm) if args.llm else None, "model": args.model,
        "temperature": args.temperature, "max_tokens": args.max_tokens, "retries": args.retries,
    }, echo=True)
    try:
        job.run()
    except KeyboardInterrupt:
        print("\nStopped - progress so far is saved.")
    if job.error:
        sys.exit(1)


# ----------------------------------------------------------------------------
# Web server
# ----------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "StudyFlashcards/1.0"
    default_llm = None

    def log_message(self, fmt, *args):
        print("[%s] %s" % (time.strftime("%H:%M:%S"), fmt % args))

    def _send(self, code, body, ctype="application/json", extra_headers=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n).decode("utf-8") or "{}")

    def _send_pdf(self, book_id):
        """Serve a catalogued book, so evidence links like pdf/<book>#page=12 open the page in the browser."""
        path = LIB.pdf_path(urllib.parse.unquote(book_id))
        if not path or not os.path.isfile(path):
            return self._send(404, {"error": "no such book in the library"})
        with open(path, "rb") as fh:
            data = fh.read()
        return self._send(200, data, "application/pdf", {"Content-Disposition": "inline"})

    def _library_get(self, route, query):
        if route == "/library_ui.js":
            self._send(200, LIBRARY_UI_JS, "text/javascript; charset=utf-8")
            return True
        if route == "/api/library/status":
            since = int((query.get("since") or ["0"])[0] or 0)
            self._send(200, catalog_books.job_status(since))
            return True
        if route == "/api/dedupe/scan":
            kind = (query.get("kind") or ["cards"])[0]
            if kind not in ("cards", "questions"):
                self._send(400, {"error": "kind must be cards or questions"})
                return True
            try:
                th = float((query.get("threshold") or [""])[0]) if (query.get("threshold") or [""])[0] else study_dedupe.THRESHOLDS[kind]
            except ValueError:
                th = study_dedupe.THRESHOLDS[kind]
            files = study_dedupe.folder_files(study_dedupe.bank_folder(kind))
            pairs, items = study_dedupe.find_pairs(kind, th, files) if files else ([], [])
            def _ser(ref):
                r = ref["row"]
                return {
                    "file": ref["file"], "path": show_path(ref["path"]), "i": ref["i"],
                    "topic": r.get("topic", ""), "level": r.get("level", ""),
                    "check": r.get("check", ""), "key_check": r.get("key_check", ""),
                    "title": (r.get("front") if kind == "cards" else r.get("stem", ""))[:260],
                    "answer": r.get("back", "") if kind == "cards" else study_dedupe.answer_text(r),
                    "objective": r.get("objective", "") if kind == "questions" else "",
                }
            out = [{"score": round(s, 2), "keep": _ser(k), "drop": _ser(d)} for s, k, d in sorted(pairs, key=lambda x: -x[0])]
            self._send(200, {"kind": kind, "threshold": th, "total": len(items), "files": len(files), "pairs": out})
            return True
        return False

    def _library_post(self):
        url = urllib.parse.urlsplit(self.path)
        route, query = url.path, urllib.parse.parse_qs(url.query)
        if route == "/api/library/upload":
            raw_name = urllib.parse.unquote((query.get("name") or [""])[0]).strip()
            name = os.path.basename(raw_name.replace("\\", "/"))
            name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(". ")
            if not name or not name.lower().endswith(".pdf"):
                self._send(400, {"error": "Only .pdf files can be uploaded."})
                return True
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                self._send(400, {"error": "Empty upload."})
                return True
            os.makedirs(library.BOOKS_DIR, exist_ok=True)
            dest = os.path.abspath(os.path.join(library.BOOKS_DIR, name))
            if os.path.commonpath([dest, library.BOOKS_DIR]) != os.path.abspath(library.BOOKS_DIR):
                self._send(400, {"error": "Invalid filename."})
                return True
            tmp = dest + ".tmp"
            left = length
            try:
                with open(tmp, "wb") as fh:
                    while left > 0:
                        chunk = self.rfile.read(min(1 << 20, left))
                        if not chunk:
                            break
                        fh.write(chunk)
                        left -= len(chunk)
                os.replace(tmp, dest)
            except Exception as ex:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                self._send(500, {"error": str(ex)})
                return True
            self._send(200, {"ok": True, "name": name, "file": show_path(dest), "pdfs": catalog_books.list_book_pdfs()})
            return True
        if route == "/api/library/delete":
            req = self._body()
            job = catalog_books.CATALOG_JOB["job"]
            if job and job.running:
                self._send(409, {"error": "Stop the catalog job before deleting books."})
                return True
            rel = str(req.get("file") or "").strip()
            full = os.path.abspath(os.path.join(APP_DIR, rel))
            books_abs = os.path.abspath(library.BOOKS_DIR)
            if not rel or not full.lower().endswith(".pdf") or os.path.commonpath([full, books_abs]) != books_abs:
                self._send(400, {"error": "Invalid book path."})
                return True
            if not os.path.isfile(full):
                self._send(404, {"error": "File not found."})
                return True
            os.remove(full)
            self._send(200, {"ok": True, "pdfs": catalog_books.list_book_pdfs()})
            return True
        if route == "/api/library/catalog":
            req = self._body()
            try:
                self._send(200, catalog_books.start_job(req))
            except (ValueError, RuntimeError) as ex:
                self._send(409, {"error": str(ex)})
            return True
        if route == "/api/library/stop":
            self._body()
            self._send(200, catalog_books.stop_job())
            return True
        if route == "/api/library/meta":
            req = self._body()
            res = catalog_books.save_meta(subject=req.get("subject"), exam=req.get("exam"))
            refresh_manifests()
            self._send(200, {"ok": True, **res})
            return True
        if route == "/api/library/qtypes":
            req = self._body()
            qts = catalog_books.save_question_types(req.get("question_types") or [])
            refresh_manifests()
            self._send(200, {"ok": True, "question_types": qts})
            return True
        if route == "/api/library/categories":
            req = self._body()
            try:
                cats = catalog_books.save_categories(req.get("categories") or [])
                self._send(200, {"ok": True, "categories": cats})
            except (ValueError, RuntimeError) as ex:
                self._send(409, {"error": str(ex)})
            return True
        if route == "/api/dedupe/apply":
            req = self._body()
            kind = req.get("kind")
            if kind not in ("cards", "questions"):
                self._send(400, {"error": "kind must be cards or questions"})
                return True
            base_dir = os.path.abspath(study_dedupe.bank_folder(kind))
            drops = {}
            for item in req.get("drops") or []:
                rel = str(item.get("path") or "").strip()
                full = os.path.abspath(os.path.join(APP_DIR, rel))
                if not rel or not full.lower().endswith(".csv") or os.path.commonpath([full, base_dir]) != base_dir:
                    continue
                drops.setdefault(full, set()).add(int(item["i"]))
            with BANK_FILE_LOCK:
                study_dedupe.remove_rows(drops)
            self._send(200, {"ok": True, "removed": sum(len(v) for v in drops.values())})
            return True
        return False

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        route, query = url.path, urllib.parse.parse_qs(url.query)
        if route in ("/", "/index.html"):
            return self._send(200, INDEX_HTML, "text/html; charset=utf-8")
        if self._library_get(route, query):
            return
        if route.startswith("/pdf/"):
            return self._send_pdf(route[5:])
        if route == "/api/batch/status":
            job = BATCH["job"]
            since = int((query.get("since") or ["0"])[0] or 0)
            return self._send(200, job.status(since) if job else {"idle": True, "running": False})
        if route == "/api/bank":
            try:
                return self._send(200, bank_summary(bank_path((query.get("out") or [""])[0])))
            except Exception as ex:
                return self._send(400, {"error": str(ex)})
        if route == "/api/config":
            base = detect_llm(self.default_llm)
            return self._send(200, {
                "llm_base": base or (self.default_llm or LLM_CANDIDATES[0]),
                "llm_ok": bool(base),
                "models": list_models(base) if base else [],
                "topics": topic_list("cards"),
                "books": book_list(),
                "angles": angles(),
                "difficulty": [{"level": k, "name": v[0], "audience": difficulty(k)[1]} for k, v in DIFFICULTY_SCALE.items()],
                "library": LIB.stats(), "library_help": NO_LIBRARY_HELP,
                "default_difficulty": DEFAULT_DIFFICULTY,
                "apkg": genanki is not None,
                "bank_default_levels": BANK_DEFAULT_LEVELS,
                "default_bank": DEFAULT_BANK,
            })
        self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            if self._library_post():
                return
            req = self._body()
            if self.path == "/api/connect":
                base = normalize_base(req.get("base_url"))
                ok = ping(base)
                return self._send(200, {"llm_base": base, "llm_ok": ok,
                                        "models": list_models(base) if ok else []})
            if self.path == "/api/generate":
                res = generate_cards(req)
                mark_duplicates(res["cards"], "cards")
                return self._send(200, res)
            if self.path == "/api/batch/start":
                try:
                    return self._send(200, start_batch(req))
                except (ValueError, RuntimeError) as ex:
                    return self._send(409, {"error": str(ex)})
            if self.path == "/api/batch/stop":
                job = BATCH["job"]
                if job:
                    job.stop()
                return self._send(200, {"ok": True})
            if self.path == "/api/bank/add":
                try:
                    return self._send(200, add_to_bank(bank_path(req.get("out")), req.get("cards") or []))
                except (ValueError, RuntimeError) as ex:
                    return self._send(409, {"error": str(ex)})
            if self.path == "/api/export":
                cards = req.get("cards") or []
                deck = (req.get("deck") or deck_name()).strip() or deck_name()
                fmt = req.get("format", "apkg")
                safe = re.sub(r"[^A-Za-z0-9_-]+", "_", deck) or "deck"
                if fmt == "apkg" and genanki is not None:
                    data, ext, ctype = export_apkg(cards, deck), "apkg", "application/octet-stream"
                else:
                    data, ext, ctype = export_txt(cards, deck), "txt", "text/plain; charset=utf-8"
                return self._send(200, data, ctype, {
                    "Content-Disposition": f'attachment; filename="{safe}.{ext}"',
                    "X-Filename": f"{safe}.{ext}",
                })
            self._send(404, {"error": "not found"})
        except Exception as ex:
            self._send(500, {"error": str(ex)})


LIBRARY_UI_JS = r"""(function(){
const CSS = `
#libDialog,#dedupeDialog{max-width:740px;width:95%;padding:18px 20px}
#libDialog h2,#dedupeDialog h2{margin:0 0 10px}
#libDrop{display:block;border:2px dashed var(--line);border-radius:10px;padding:18px;text-align:center;cursor:pointer;background:var(--chip);transition:border-color .15s,background .15s}
#libDrop:hover,#libDrop.over{border-color:var(--accent)}
#libDrop input{display:none}
#libList{margin:10px 0 0;max-height:170px;overflow:auto;display:flex;flex-direction:column;gap:6px}
.lib-item{display:flex;gap:8px;align-items:center;padding:7px 10px;border:1px solid var(--line);border-radius:8px;font-size:13px;background:var(--panel)}
.lib-item .name{font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;min-width:0}
.lib-item .meta{font-size:12px;color:var(--muted);white-space:nowrap}
.lib-item .badge{font-size:11px;padding:2px 7px;border-radius:99px;background:var(--chip);color:var(--muted);white-space:nowrap}
.lib-item .badge.ok{background:var(--ok-bg);color:var(--ok);font-weight:600}
.lib-item button{padding:3px 8px;font-size:12px;color:var(--bad);flex:none}
.lib-grid{display:grid;grid-template-columns:1fr 1fr 90px 80px;gap:8px;margin-top:10px}
@media (max-width:640px){.lib-grid{grid-template-columns:1fr 1fr}}
.lib-bar{height:8px;background:var(--chip);border-radius:99px;overflow:hidden;margin:10px 0 6px}
.lib-bar > div{height:100%;width:0;background:var(--accent);transition:width .3s}
#libLog{height:170px;margin-top:8px}
#libDot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-left:5px;vertical-align:middle;background:transparent}
#libDot.on{background:var(--ok);animation:pulse 1.4s ease-in-out infinite}
#libCatBox,#libQtBox{margin-top:10px;border:1px solid var(--line);border-radius:10px;padding:8px 12px;background:var(--panel)}
#libCatBox summary,#libQtBox summary{cursor:pointer;font-size:13px;font-weight:600;color:var(--ink)}
.cat-rows{display:flex;flex-direction:column;gap:6px;max-height:200px;overflow:auto;margin-top:8px}
.cat-row{display:grid;grid-template-columns:180px 1fr auto;gap:6px;align-items:center}
@media (max-width:600px){.cat-row{grid-template-columns:1fr auto}}
.cat-row input{padding:5px 8px;font-size:13px}
.cat-row button{padding:4px 8px;font-size:12px;color:var(--bad)}
#dedupeList{display:flex;flex-direction:column;gap:10px;max-height:55vh;overflow:auto;margin-top:10px}
.dp-pair{border:1px solid var(--line);border-radius:10px;padding:10px 12px;background:var(--panel)}
.dp-cols{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:6px}
@media (max-width:640px){.dp-cols{grid-template-columns:1fr}}
.dp-side{border:1.5px solid var(--line);border-radius:8px;padding:8px 10px;font-size:13px;background:var(--chip);transition:opacity .15s,border-color .15s}
.dp-side.keep{border-color:var(--ok);background:var(--panel)}
.dp-side.drop{opacity:.5;border-style:dashed;border-color:var(--bad)}
.dp-side .q{font-weight:600;margin-top:4px}.dp-side .a{color:var(--muted);margin-top:4px;font-size:12px}
.dp-acts{display:flex;gap:6px;margin-top:8px;flex-wrap:wrap;align-items:center}
.dp-acts button{padding:4px 10px;font-size:12px}
.dp-acts button.on{background:var(--accent);color:var(--accent-ink);border-color:var(--accent);font-weight:600}
`;
const HTML = `
<dialog id="libDialog">
  <div class="row" style="justify-content:space-between;margin-bottom:8px">
    <h2 style="margin:0;flex:0;white-space:nowrap">PDF Library</h2>
    <span class="small" id="libSummary" style="text-align:right"></span>
  </div>
  <label id="libDrop">
    <input type="file" id="libFile" accept=".pdf,application/pdf" multiple>
    <div style="font-weight:600">Drop PDF textbooks here, or click to choose files</div>
    <div class="small" style="margin-top:3px">Files are saved into <code>books/</code> on this computer and never uploaded externally.</div>
  </label>
  <div class="small" id="libUploadMsg" style="margin-top:6px"></div>
  <div id="libList"></div>
  <div class="lib-grid">
    <div><label class="f" style="margin-top:4px" for="libSubject">Subject / site title</label><input id="libSubject" placeholder="auto-detected" style="width:100%"></div>
    <div><label class="f" style="margin-top:4px" for="libExam">Exam name (optional)</label><input id="libExam" placeholder="e.g. Certified Cat Butler exam" style="width:100%"></div>
    <div><label class="f" style="margin-top:4px" for="libCats">Categories</label><input id="libCats" type="number" min="2" max="40" value="12" style="width:100%"></div>
    <div><label class="f" style="margin-top:4px" for="libWorkers" title="Parallel LLM calls while reading (needs a server with parallel slots)">Workers</label><input id="libWorkers" type="number" min="1" max="8" value="1" style="width:100%"></div>
  </div>
  <div style="display:flex;gap:12px;flex-wrap:wrap;margin-top:8px;align-items:center">
    <label class="small" style="display:flex;gap:6px;align-items:center;color:var(--ink)" title="Uses a vision-capable LLM (e.g. Qwen-VL / --mmproj) to transcribe pages; skipped automatically for text-only models">
      Vision OCR
      <select id="libVisionOcr" style="padding:3px 7px;font-size:12px">
        <option value="smart" selected>Smart (scanned, tables &amp; equations)</option>
        <option value="all">All pages (highest fidelity)</option>
        <option value="off">Off (text only)</option>
      </select>
    </label>
    <label class="small" style="display:flex;gap:6px;align-items:center;color:var(--ink)"><input type="checkbox" id="libRecat"> Re-generate categories</label>
    <label class="small" style="display:flex;gap:6px;align-items:center;color:var(--ink)"><input type="checkbox" id="libExtractOnly"> Extract text only (no LLM)</label>
    <span style="flex:1"></span>
    <button id="libSaveMeta" style="padding:4px 10px;font-size:12px" title="Save Subject / site title and Exam name without re-cataloguing">Save title &amp; exam</button>
  </div>
  <details id="libCatBox">
    <summary>Edit categories / exam outline (<span id="libCatCount">0</span>)</summary>
    <div class="small" style="margin-top:4px">Rename, edit, or delete categories, or paste your own exam outline (one <code>Name: description</code> per line).</div>
    <div class="cat-rows" id="libCatRows"></div>
    <div id="libOutlineWrap" hidden style="margin-top:8px">
      <textarea id="libOutline" rows="4" style="width:100%" placeholder="Feeding Schedules and Bowl Diplomacy: portion control and 4 a.m. alarms&#10;Litter Box Engineering"></textarea>
      <div style="display:flex;gap:6px;margin-top:6px"><button id="libApplyOutline" class="primary">Use these lines</button><button id="libCancelOutline">Cancel</button></div>
    </div>
    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px">
      <button id="libAddCat">＋ Add category</button>
      <button id="libPasteOutline">Paste outline</button>
      <span style="flex:1"></span>
      <button id="libSaveCats">Save</button>
      <button id="libSaveResort" class="primary">Save &amp; re-sort chunks</button>
    </div>
  </details>
  <details id="libQtBox">
    <summary>Edit question types (<span id="libQtCount">0</span>)</summary>
    <div class="small" style="margin-top:4px">Generated automatically during cataloguing (empty until you catalog books or add your own).</div>
    <div class="cat-rows" id="libQtRows"></div>
    <div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:8px">
      <button id="libAddQt">＋ Add question type</button>
      <span style="flex:1"></span>
      <button id="libSaveQts" class="primary">Save question types</button>
    </div>
  </details>
  <div style="display:flex;gap:8px;margin-top:12px;align-items:center">
    <button class="primary" id="libStart" style="flex:1">Catalog books</button>
    <button id="libStop" disabled>Stop</button>
    <button id="libClose">Done</button>
  </div>
  <div class="lib-bar" id="libBarWrap" hidden><div id="libBar"></div></div>
  <div class="small" id="libState" style="margin-top:6px"></div>
  <div class="log" id="libLog" hidden aria-live="polite"></div>
</dialog>
<dialog id="dedupeDialog">
  <div class="row" style="justify-content:space-between;margin-bottom:8px">
    <h2 style="margin:0;flex:0;white-space:nowrap" id="dedupeTitle">Check duplicates</h2>
    <div style="display:flex;gap:6px;align-items:center;flex:0">
      <label class="small" for="dedupeTh">Threshold</label>
      <input id="dedupeTh" type="number" step="0.05" min="0.2" max="0.95" style="width:74px;padding:4px 6px">
      <button id="dedupeRescan">Scan</button>
    </div>
  </div>
  <div class="small" id="dedupeSummary"></div>
  <div id="dedupeList"></div>
  <div style="display:flex;gap:8px;margin-top:12px;align-items:center">
    <button class="primary" id="dedupeApply" disabled style="flex:1">Remove selected duplicates</button>
    <button id="dedupeClose">Close</button>
  </div>
</dialog>`;

const st = { since: 0, timer: null, running: false, dirty: false, getLLM: null, toast: null, catsLoaded: false };
const $ = s => document.querySelector(s);

async function req(url, opts){
  const r = await fetch(url, opts);
  if(!r.ok){ let m = 'HTTP ' + r.status; try{ m = (await r.json()).error || m }catch(e){} throw new Error(m) }
  return r.json();
}

function addCatRow(c){
  const row = document.createElement('div'); row.className = 'cat-row';
  row.dataset.id = (c && c.id) || '';
  const nm = document.createElement('input'); nm.placeholder = 'Category name'; nm.value = (c && c.name) || '';
  const ds = document.createElement('input'); ds.placeholder = 'Description (optional)'; ds.value = (c && c.description) || '';
  const del = document.createElement('button'); del.textContent = '✕'; del.title = 'Delete category';
  del.onclick = () => { row.remove(); $('#libCatCount').textContent = $('#libCatRows').children.length };
  row.append(nm, ds, del);
  $('#libCatRows').appendChild(row);
  $('#libCatCount').textContent = $('#libCatRows').children.length;
}
function renderCats(cats){
  $('#libCatRows').innerHTML = '';
  (cats || []).forEach(addCatRow);
  $('#libCatCount').textContent = (cats || []).length;
}
function collectCats(){
  return [...$('#libCatRows').children].map(r => {
    const [nm, ds] = r.querySelectorAll('input');
    return { id: r.dataset.id || '', name: nm.value.trim(), description: ds.value.trim() };
  }).filter(c => c.name);
}
function addQtRow(q){
  const row = document.createElement('div'); row.className = 'cat-row';
  row.dataset.key = (q && q.key) || ''; row.dataset.lead = (q && q.lead) || '';
  const lb = document.createElement('input'); lb.placeholder = 'Label (e.g. Case analysis)'; lb.value = (q && q.label) || '';
  const wh = document.createElement('input'); wh.placeholder = 'What it asks for (optional)'; wh.value = (q && q.what) || '';
  const del = document.createElement('button'); del.textContent = '✕'; del.title = 'Delete question type';
  del.onclick = () => { row.remove(); $('#libQtCount').textContent = $('#libQtRows').children.length };
  row.append(lb, wh, del);
  $('#libQtRows').appendChild(row);
  $('#libQtCount').textContent = $('#libQtRows').children.length;
}
function renderQts(qts){
  $('#libQtRows').innerHTML = '';
  (qts || []).forEach(addQtRow);
  $('#libQtCount').textContent = (qts || []).length;
}
function collectQts(){
  return [...$('#libQtRows').children].map(r => {
    const [lb, wh] = r.querySelectorAll('input');
    return { key: r.dataset.key || '', label: lb.value.trim(), what: wh.value.trim(), lead: r.dataset.lead || '' };
  }).filter(q => q.label);
}

function renderList(pdfs, running){
  const box = $('#libList'); box.innerHTML = '';
  if(!pdfs || !pdfs.length){
    const d = document.createElement('div'); d.className = 'small'; d.style.padding = '8px 2px';
    d.textContent = 'No PDFs in books/ yet. Add one or more PDF files above, then click Catalog books.';
    box.appendChild(d); return;
  }
  pdfs.forEach(p => {
    const row = document.createElement('div'); row.className = 'lib-item';
    const nm = document.createElement('span'); nm.className = 'name'; nm.textContent = p.name; nm.title = p.title || p.name;
    const mt = document.createElement('span'); mt.className = 'meta'; mt.textContent = p.size_mb + ' MB' + (p.pages ? ` · ${p.pages} pp` : '');
    const bg = document.createElement('span');
    if(p.catalogued){ bg.className = 'badge ok'; bg.textContent = `✓ ${p.chunks} chunks` }
    else if(p.chunks){ bg.className = 'badge'; bg.textContent = `${p.read}/${p.chunks} read` }
    else { bg.className = 'badge'; bg.textContent = 'New' }
    const del = document.createElement('button'); del.textContent = '✕'; del.title = 'Remove PDF from books/'; del.disabled = running;
    del.onclick = async () => {
      if(!confirm(`Delete ${p.name} from books/?`)) return;
      try{
        const d = await req('api/library/delete', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({file:p.file})});
        renderList(d.pdfs, st.running);
        st.toast && st.toast(`Removed ${p.name}`);
      }catch(e){ st.toast && st.toast(e.message) }
    };
    row.append(nm, mt, bg, del); box.appendChild(row);
  });
}

async function uploadFiles(files){
  const list = [...files].filter(f => /\.pdf$/i.test(f.name));
  if(!list.length){ $('#libUploadMsg').textContent = 'Please choose .pdf files.'; return }
  $('#libStart').disabled = true;
  for(let i = 0; i < list.length; i++){
    const f = list[i];
    $('#libUploadMsg').textContent = `Uploading ${f.name} (${i + 1}/${list.length})…`;
    try{
      const d = await req('api/library/upload?name=' + encodeURIComponent(f.name), {
        method: 'POST', headers: {'Content-Type': 'application/pdf'}, body: f
      });
      renderList(d.pdfs, st.running);
    }catch(e){
      $('#libUploadMsg').textContent = `Could not upload ${f.name}: ${e.message}`;
      $('#libStart').disabled = st.running;
      return;
    }
  }
  $('#libUploadMsg').textContent = `Uploaded ${list.length} PDF${list.length === 1 ? '' : 's'} to books/. Click “Catalog books” to process them.`;
  $('#libStart').disabled = st.running;
  poll();
}

async function poll(){
  clearTimeout(st.timer);
  let d;
  try{ d = await req('api/library/status?since=' + st.since) }
  catch(e){ st.timer = setTimeout(poll, 4000); return }
  const job = d.job || {}, L = d.library || {};
  const was = st.running;
  st.running = !!job.running;
  $('#libDot')?.classList.toggle('on', st.running);
  $('#libSummary').textContent = L.books ? `${L.books} book${L.books === 1 ? '' : 's'} · ${L.chunks} chunks · ${L.categories} categories` : 'No catalog yet';
  if(L.subject && !$('#libSubject').value) $('#libSubject').placeholder = L.subject;
  if(L.exam && !$('#libExam').value) $('#libExam').placeholder = L.exam;
  if(!st.catsLoaded || was){ renderCats(d.categories); renderQts(d.question_types); st.catsLoaded = true }
  renderList(d.pdfs, st.running);
  $('#libStart').disabled = st.running || !(d.pdfs && d.pdfs.length);
  $('#libStop').disabled = !st.running || job.stopping;
  if(!job.idle){
    $('#libLog').hidden = false;
    $('#libBarWrap').hidden = !st.running && !job.finished;
    const pct = job.total ? Math.min(100, job.done / job.total * 100) : (job.finished ? 100 : (st.running ? 15 : 0));
    $('#libBar').style.width = pct + '%';
    $('#libState').textContent = st.running
      ? (job.stopping ? 'Stopping…' : `${job.stage || 'Working'}…` + (job.total ? ` (${job.done}/${job.total})` : ''))
      : job.error ? 'Stopped with an error: ' + job.error
      : job.stopped ? 'Stopped — click Catalog books to resume.'
      : 'Finished! Close this dialog to refresh topics.';
    const log = $('#libLog'), stick = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
    (job.log || []).forEach(e => {
      const line = document.createElement('div'); line.className = e.kind || 'info';
      const t = document.createElement('span'); t.className = 't'; t.textContent = e.t;
      line.append(t, e.msg); log.appendChild(line); st.since = Math.max(st.since, e.i);
    });
    while(log.childNodes.length > 500) log.removeChild(log.firstChild);
    if(stick) log.scrollTop = log.scrollHeight;
  }
  if(st.running){
    st.timer = setTimeout(poll, 1500);
  } else if(was){
    st.dirty = true;
    st.toast && st.toast(job.error ? 'Cataloguing stopped with an error' : 'Book library updated');
    if(!$('#libDialog').open) location.reload();
  }
}

async function startCatalog(extra){
  const llm = st.getLLM ? st.getLLM() : {};
  try{
    $('#libLog').textContent = ''; st.since = 0;
    await req('api/library/catalog', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(Object.assign({
        base_url: llm.base_url || '', model: llm.model || '',
        categories: +$('#libCats').value || 12,
        workers: Math.max(1, Math.min(8, +$('#libWorkers').value || 1)),
        subject: $('#libSubject').value.trim() || null,
        exam: $('#libExam').value.trim() || null,
        recategorize: $('#libRecat').checked,
        extract_only: $('#libExtractOnly').checked,
        vision_ocr: $('#libVisionOcr').value || 'smart',
      }, extra || {})),
    });
    st.running = true; poll();
  }catch(e){ st.toast && st.toast(e.message) }
}

async function saveCategories(andResort){
  const cats = collectCats();
  if(!cats.length){ st.toast && st.toast('Add at least one category'); return }
  try{
    const d = await req('api/library/categories', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({categories: cats})});
    renderCats(d.categories);
    st.dirty = true;
    st.toast && st.toast(`Saved ${d.categories.length} categories`);
    if(andResort) startCatalog({reassign: true, recategorize: false, extract_only: false});
  }catch(e){ st.toast && st.toast(e.message) }
}

// ---------- Duplicate checker UI ----------
const dp = { kind: 'cards', pairs: [], choice: [], onDone: null };
async function scanDuplicates(){
  $('#dedupeSummary').textContent = 'Scanning bank files…';
  $('#dedupeList').innerHTML = '';
  $('#dedupeApply').disabled = true;
  const th = $('#dedupeTh').value;
  try{
    const d = await req(`api/dedupe/scan?kind=${dp.kind}` + (th ? `&threshold=${encodeURIComponent(th)}` : ''));
    $('#dedupeTh').value = d.threshold;
    dp.pairs = d.pairs || [];
    dp.choice = dp.pairs.map(() => '2');  // default: remove second (lower-ranked copy)
    $('#dedupeSummary').textContent = `${d.total} ${dp.kind} across ${d.files} file${d.files === 1 ? '' : 's'} · ${dp.pairs.length} duplicate pair${dp.pairs.length === 1 ? '' : 's'} at threshold ${d.threshold.toFixed(2)}. Backups are saved in backups/ before any removal.`;
    renderDedupe();
  }catch(e){ $('#dedupeSummary').textContent = 'Error: ' + e.message }
}
function renderDedupe(){
  const box = $('#dedupeList'); box.innerHTML = '';
  if(!dp.pairs.length){
    const e = document.createElement('div'); e.className = 'small'; e.style.padding = '16px 0';
    e.textContent = 'No duplicates found at this threshold.'; box.appendChild(e);
    $('#dedupeApply').disabled = true; return;
  }
  dp.pairs.forEach((p, idx) => {
    const ch = dp.choice[idx];
    const card = document.createElement('div'); card.className = 'dp-pair';
    const hd = document.createElement('div'); hd.className = 'small';
    hd.textContent = `Pair ${idx + 1} · similarity ${p.score.toFixed(2)}`;
    const cols = document.createElement('div'); cols.className = 'dp-cols';
    const mkSide = (item, num, cls) => {
      const s = document.createElement('div'); s.className = 'dp-side ' + cls;
      const m = document.createElement('div'); m.className = 'small';
      m.textContent = `#${num} · ${item.file} · ${item.topic} · L${item.level}` + (item.check ? ` · ${item.check}` : '');
      const q = document.createElement('div'); q.className = 'q'; q.textContent = item.title;
      const a = document.createElement('div'); a.className = 'a'; a.textContent = 'Answer: ' + item.answer;
      s.append(m, q, a); return s;
    };
    cols.append(mkSide(p.keep, 1, ch === '1' ? 'drop' : 'keep'), mkSide(p.drop, 2, ch === '2' ? 'drop' : 'keep'));
    const acts = document.createElement('div'); acts.className = 'dp-acts';
    [['2', 'Keep #1 (remove #2)'], ['1', 'Keep #2 (remove #1)'], ['b', 'Keep both']].forEach(([val, lbl]) => {
      const b = document.createElement('button'); b.textContent = lbl; if(ch === val) b.className = 'on';
      b.onclick = () => { dp.choice[idx] = val; renderDedupe() };
      acts.appendChild(b);
    });
    card.append(hd, cols, acts); box.appendChild(card);
  });
  const nDrop = dp.choice.filter(c => c === '1' || c === '2').length;
  $('#dedupeApply').disabled = !nDrop;
  $('#dedupeApply').textContent = nDrop ? `Remove ${nDrop} duplicate${nDrop === 1 ? '' : 's'} (saves backup)` : 'Nothing selected to remove';
}
async function applyDuplicates(){
  const drops = [];
  dp.pairs.forEach((p, idx) => {
    if(dp.choice[idx] === '2') drops.push({path: p.drop.path, i: p.drop.i});
    else if(dp.choice[idx] === '1') drops.push({path: p.keep.path, i: p.keep.i});
  });
  if(!drops.length) return;
  $('#dedupeApply').disabled = true;
  try{
    const r = await req('api/dedupe/apply', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({kind: dp.kind, drops})});
    st.toast && st.toast(`Removed ${r.removed} duplicate${r.removed === 1 ? '' : 's'} (backup saved)`);
    dp.onDone && dp.onDone();
    scanDuplicates();
  }catch(e){ st.toast && st.toast(e.message); $('#dedupeApply').disabled = false }
}

// ---------- Math rendering (KaTeX, loaded lazily when formulas are present) ----------
const KATEX_CDN = 'https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/';
let katexPromise = null;
function ensureKatex(){
  if(window.renderMathInElement) return Promise.resolve(true);
  if(katexPromise) return katexPromise;
  katexPromise = new Promise(resolve => {
    const css = document.createElement('link'); css.rel = 'stylesheet'; css.href = KATEX_CDN + 'katex.min.css'; document.head.appendChild(css);
    const s1 = document.createElement('script'); s1.src = KATEX_CDN + 'katex.min.js';
    s1.onload = () => {
      const s2 = document.createElement('script'); s2.src = KATEX_CDN + 'contrib/auto-render.min.js';
      s2.onload = () => resolve(true); s2.onerror = () => resolve(false); document.head.appendChild(s2);
    };
    s1.onerror = () => resolve(false);
    document.head.appendChild(s1);
  });
  return katexPromise;
}
function renderMath(root){
  if(!root || !/(\$|\\\(|\\\[)/.test(root.textContent || '')) return;
  ensureKatex().then(ok => {
    if(!ok || !window.renderMathInElement) return;
    try{
      window.renderMathInElement(root, {
        delimiters: [{left: '$$', right: '$$', display: true}, {left: '$', right: '$', display: false},
                     {left: '\\[', right: '\\]', display: true}, {left: '\\(', right: '\\)', display: false}],
        throwOnError: false,
      });
    }catch(e){}
  });
}

// ---------- Printable quiz sheet ----------
function printQuiz(qs, title){
  if(!qs || !qs.length) return;
  const esc = s => String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  const rich = s => esc(s).replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/\n/g, '<br>');
  const w = window.open('', '_blank');
  if(!w){ st.toast && st.toast('Pop-up blocked — allow pop-ups to print.'); return }
  const qHtml = qs.map((q, i) => `
    <div class="q">
      <div class="qhead"><b>${i + 1}.</b> <span class="meta">${esc(q.topic || '')}${q.level ? ' · L' + q.level : ''}</span></div>
      <div class="stem">${rich(q.stem)}</div>
      <ol type="A">${(q.choices || []).map(c => `<li>${esc(c.text)}</li>`).join('')}</ol>
    </div>`).join('');
  const keyHtml = qs.map((q, i) => {
    const ans = (q.choices || []).find(c => c.letter === q.answer);
    return `<div class="k"><b>${i + 1}. ${esc(q.answer)}${ans ? ' — ' + esc(ans.text) : ''}</b>`
      + (q.explanation ? `<div class="ex">${rich(q.explanation)}</div>` : '')
      + (q.objective ? `<div class="ob"><i>Objective:</i> ${rich(q.objective)}</div>` : '') + `</div>`;
  }).join('');
  w.document.write(`<!doctype html><html><head><meta charset="utf-8"><title>${esc(title || 'Practice Quiz')}</title>
    <style>body{font:13pt/1.45 Georgia,serif;max-width:740px;margin:24px auto;color:#111}
    h1{font-size:18pt;margin:0 0 14px;border-bottom:1.5px solid #333;padding-bottom:6px}
    .q{margin:0 0 18px;break-inside:avoid}.meta{font:9pt sans-serif;color:#555}
    .stem{margin:4px 0 6px}ol{margin:4px 0 0 22px;padding:0}li{margin:2px 0}
    .key{page-break-before:always}.k{margin:0 0 12px;break-inside:avoid;font-size:11pt}
    .ex{margin-top:3px}.ob{margin-top:3px;color:#444}
    @media print{button{display:none}}</style></head><body>
    <button onclick="window.print()" style="float:right;padding:6px 14px">Print / Save PDF</button>
    <h1>${esc(title || 'Practice Quiz')} (${qs.length} questions)</h1>${qHtml}
    <div class="key"><h1>Answer Key</h1>${keyHtml}</div></body></html>`);
  w.document.close();
  setTimeout(() => w.print(), 250);
}

function init(opts){
  opts = opts || {};
  st.getLLM = opts.getLLM; st.toast = opts.toast;
  const style = document.createElement('style'); style.textContent = CSS; document.head.appendChild(style);
  const wrap = document.createElement('div'); wrap.innerHTML = HTML;
  while(wrap.firstElementChild) document.body.appendChild(wrap.firstElementChild);
  const dlg = $('#libDialog'), drop = $('#libDrop'), inp = $('#libFile');
  inp.onchange = e => { if(e.target.files.length){ uploadFiles(e.target.files); inp.value = '' } };
  drop.ondragover = e => { e.preventDefault(); drop.classList.add('over') };
  drop.ondragleave = () => drop.classList.remove('over');
  drop.ondrop = e => { e.preventDefault(); drop.classList.remove('over'); if(e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files) };
  $('#libStart').onclick = () => startCatalog();
  $('#libStop').onclick = async () => { $('#libStop').disabled = true; try{ await req('api/library/stop', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'}) }catch(e){} poll() };
  $('#libAddCat').onclick = () => addCatRow();
  $('#libPasteOutline').onclick = () => { $('#libOutlineWrap').hidden = false; $('#libOutline').focus() };
  $('#libCancelOutline').onclick = () => { $('#libOutlineWrap').hidden = true };
  $('#libApplyOutline').onclick = () => {
    const lines = $('#libOutline').value.split('\n').map(l => l.trim().replace(/^[-*•\s]+/, '')).filter(l => l && !l.startsWith('#'));
    if(!lines.length) return;
    renderCats(lines.map(l => { const i = l.indexOf(':'); return i > 0 ? {name: l.slice(0, i).trim(), description: l.slice(i + 1).trim()} : {name: l, description: ''} }));
    $('#libOutlineWrap').hidden = true;
  };
  $('#libSaveCats').onclick = () => saveCategories(false);
  $('#libSaveResort').onclick = () => saveCategories(true);
  $('#libAddQt').onclick = () => addQtRow();
  $('#libSaveQts').onclick = async () => {
    try{
      const d = await req('api/library/qtypes', {method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({question_types: collectQts()})});
      renderQts(d.question_types);
      st.dirty = true;
      st.toast && st.toast(`Saved ${d.question_types.length} question type${d.question_types.length === 1 ? '' : 's'}`);
    }catch(e){ st.toast && st.toast(e.message) }
  };
  $('#libSaveMeta').onclick = async () => {
    try{
      const r = await req('api/library/meta', {method:'POST', headers:{'Content-Type':'application/json'},
        body:JSON.stringify({subject: $('#libSubject').value.trim(), exam: $('#libExam').value.trim()})});
      st.dirty = true;
      st.toast && st.toast(r.subject ? `Saved title: ${r.subject}` : 'Saved title & exam');
    }catch(e){ st.toast && st.toast(e.message) }
  };
  const close = () => { dlg.close(); if(st.dirty && !st.running){ st.dirty = false; location.reload() } };
  $('#libClose').onclick = close;
  dlg.addEventListener('cancel', () => { if(st.dirty && !st.running){ st.dirty = false; location.reload() } });
  $('#dedupeClose').onclick = () => $('#dedupeDialog').close();
  $('#dedupeRescan').onclick = scanDuplicates;
  $('#dedupeApply').onclick = applyDuplicates;
  poll();
}

function open(){ st.catsLoaded = false; $('#libDialog').showModal(); poll() }
function openDedupe(kind, onDone){
  dp.kind = kind; dp.onDone = onDone;
  $('#dedupeTitle').textContent = `Check duplicate ${kind}`;
  $('#dedupeTh').value = '';
  $('#dedupeDialog').showModal();
  scanDuplicates();
}
window.LibraryUI = { init, open };
window.DedupeUI = { open: openDedupe };
window.StudyMath = { render: renderMath };
window.PrintQuiz = printQuiz;
})();
"""


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Study Flashcards</title>
<style>
:root{
  --bg:#f5f6f8; --panel:#fff; --ink:#1d2330; --muted:#6b7280; --line:#e3e6eb;
  --accent:#2b6cb0; --accent-ink:#fff; --ok:#1f8a4c; --ok-bg:#e7f6ed; --bad:#c0392b; --bad-bg:#fbeaea;
  --chip:#eef2f7; --shadow:0 1px 2px rgba(0,0,0,.05),0 4px 14px rgba(0,0,0,.04);
}
@media (prefers-color-scheme: dark){
  :root{--bg:#14171c;--panel:#1d2128;--ink:#e7eaf0;--muted:#9aa3b2;--line:#2c323c;
  --accent:#5b9ee6;--accent-ink:#0b1220;--ok:#4cc184;--ok-bg:#16301f;--bad:#ef6f61;--bad-bg:#3a1c1a;--chip:#262c35;
  --shadow:none}
}
*{box-sizing:border-box}
body{margin:0;font:15px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--ink);padding-bottom:84px}
header{display:flex;align-items:center;gap:14px;padding:12px 20px;background:var(--panel);border-bottom:1px solid var(--line);position:sticky;top:0;z-index:5;flex-wrap:wrap}
header h1{font-size:18px;margin:0;font-weight:650;letter-spacing:-.01em}
.pill{display:inline-flex;align-items:center;gap:6px;font-size:13px;padding:4px 10px;border-radius:99px;background:var(--chip);color:var(--muted)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--bad)} .dot.ok{background:var(--ok)}
.spacer{flex:1}
button,select,input,textarea{font:inherit;color:inherit}
button{border:1px solid var(--line);background:var(--panel);padding:7px 12px;border-radius:8px;cursor:pointer}
button:hover{border-color:var(--accent)}
button.primary{background:var(--accent);color:var(--accent-ink);border-color:var(--accent);font-weight:600}
button:disabled{opacity:.5;cursor:not-allowed}
input,select,textarea{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:7px 10px}
input:focus,select:focus,textarea:focus,[contenteditable=true]:focus{outline:2px solid var(--accent);outline-offset:1px}
.layout{display:grid;grid-template-columns:330px 1fr;gap:18px;padding:18px 20px;max-width:1400px;margin:0 auto}
@media (max-width:860px){.layout{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;box-shadow:var(--shadow)}
aside .panel{position:sticky;top:76px}
h2{font-size:14px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:0 0 10px}
label.f{display:block;font-size:13px;color:var(--muted);margin:12px 0 4px}
input[type=range]{width:100%;padding:0;accent-color:var(--accent);border:none;background:none}
.diffnum{color:var(--ink);font-variant-numeric:tabular-nums}
.diffnum.hard b,.diffnum.hard span{color:var(--bad)}
.tag.lvl{font-variant-numeric:tabular-nums}.tag.lvl.hard{color:var(--bad)}
.chips{display:flex;flex-wrap:wrap;gap:6px;max-height:260px;overflow:auto;padding:2px}
.chip{font-size:13px;padding:5px 10px;border-radius:99px;background:var(--chip);border:1px solid transparent;cursor:pointer;user-select:none}
.chip.on{background:var(--accent);color:var(--accent-ink)}
.row{display:flex;gap:8px;align-items:center}
.row > *{flex:1}
.small{font-size:12px;color:var(--muted)}
.linkbtn{background:none;border:none;padding:0;color:var(--accent);cursor:pointer;font-size:12px}
.progress{height:6px;background:var(--chip);border-radius:99px;overflow:hidden;margin-top:10px;display:none}
.progress > div{height:100%;width:0;background:var(--accent);transition:width .3s}
#status{margin-top:8px;white-space:pre-wrap}
.toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
.tabs{display:flex;background:var(--chip);border-radius:9px;padding:3px}
.tabs button{border:none;background:none;padding:5px 11px;border-radius:7px;font-size:13px}
.tabs button.on{background:var(--panel);box-shadow:var(--shadow);font-weight:600}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:12px}
.card{background:var(--panel);border:1.5px solid var(--line);border-radius:12px;padding:14px;display:flex;flex-direction:column;gap:8px;box-shadow:var(--shadow);transition:border-color .15s,background .15s}
.card.accepted{border-color:var(--ok);background:linear-gradient(var(--ok-bg),var(--panel) 60%)}
.card.rejected{opacity:.55;border-style:dashed}
.card.focus{outline:2px solid var(--accent);outline-offset:2px}
.card .meta{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
.tag{font-size:11px;padding:2px 7px;border-radius:99px;background:var(--chip);color:var(--muted)}
.q{font-weight:600}
.a{border-top:1px solid var(--line);padding-top:8px}
.x{font-size:13px;color:var(--muted)}
[contenteditable=true]{background:var(--chip);border-radius:6px;padding:3px 6px}
.actions{display:flex;gap:6px;margin-top:auto;padding-top:6px}
.actions .acc{color:var(--ok)} .actions .rej{color:var(--bad)}
.card.accepted .acc{background:var(--ok);color:#fff;border-color:var(--ok)}
.card.rejected .rej{background:var(--bad);color:#fff;border-color:var(--bad)}
.empty{text-align:center;color:var(--muted);padding:60px 20px;border:2px dashed var(--line);border-radius:12px}
.bar{position:fixed;left:0;right:0;bottom:0;background:var(--panel);border-top:1px solid var(--line);padding:12px 20px;display:flex;gap:10px;align-items:center;z-index:10;box-shadow:0 -4px 16px rgba(0,0,0,.06);flex-wrap:wrap}
.bar .count{font-weight:650}
.bar input{width:200px}
dialog{border:1px solid var(--line);border-radius:12px;background:var(--panel);color:var(--ink);max-width:520px;width:92%}
dialog::backdrop{background:rgba(0,0,0,.35)}
kbd{font-size:11px;border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 4px;background:var(--chip)}
.toast{position:fixed;bottom:84px;left:50%;transform:translateX(-50%);background:var(--ink);color:var(--bg);padding:9px 16px;border-radius:8px;font-size:14px;opacity:0;transition:opacity .2s;pointer-events:none;z-index:20}
.toast.show{opacity:1}
.banner{display:flex;gap:12px;align-items:flex-start;max-width:1400px;margin:14px auto 0;padding:12px 16px;border:1.5px solid var(--bad);border-radius:10px;background:var(--panel);color:var(--ink);box-shadow:var(--shadow)}
.banner[hidden]{display:none}.banner b{color:var(--bad)}.banner code{background:var(--chip);padding:1px 5px;border-radius:4px}
.banner button{margin-left:auto;flex:none}
@media (max-width:1440px){.banner{margin:14px 20px 0}}
[hidden]{display:none !important}
.tag.ck-ok{background:var(--ok-bg);color:var(--ok);font-weight:600}
.tag.ck-bad{background:var(--bad-bg);color:var(--bad);font-weight:600}
.tag.ck-none{background:var(--chip);color:var(--muted)}
details.ev{font-size:12px;color:var(--muted);border-left:3px solid var(--line);padding:2px 0 2px 8px}
details.ev.bad{border-left-color:var(--bad);color:var(--ink)}
details.ev.ok{border-left-color:var(--ok)}
details.ev.none{border-left-color:var(--line)}
details.ev a{color:var(--accent)}
details.ev summary{cursor:pointer;color:var(--muted)}
details.ev q{font-style:italic}
.subopt{margin:4px 0 0 24px !important}
.range2{position:relative;height:46px;margin-top:2px;touch-action:none}
.range2 .track,.range2 .fill{position:absolute;top:11px;height:4px;border-radius:2px;pointer-events:none}
.range2 .track{left:9px;right:9px;background:var(--line)}
.range2 .fill{background:var(--accent)}
.range2 .fill.hard{background:linear-gradient(90deg,var(--accent) var(--hardstart,100%),var(--bad) var(--hardstart,100%))}
.range2 input[type=range]{position:absolute;left:0;top:0;width:100%;height:26px;margin:0;padding:0;background:none;border:none;pointer-events:none;-webkit-appearance:none;appearance:none;outline:none}
.range2 input[type=range]::-webkit-slider-runnable-track{height:26px;background:none;border:none}
.range2 input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;appearance:none;pointer-events:auto;width:18px;height:18px;margin-top:4px;border-radius:50%;background:var(--accent);border:2px solid var(--panel);box-shadow:0 0 0 1px var(--accent);cursor:grab}
.range2 input[type=range]::-moz-range-track{background:none;border:none}
.range2 input[type=range]::-moz-range-thumb{pointer-events:auto;width:14px;height:14px;border-radius:50%;background:var(--accent);border:2px solid var(--panel);box-shadow:0 0 0 1px var(--accent);cursor:grab}
.range2 input[type=range]:focus-visible::-webkit-slider-thumb{box-shadow:0 0 0 3px var(--accent)}
.range2 input[type=range]:focus-visible::-moz-range-thumb{box-shadow:0 0 0 3px var(--accent)}
.range2 .ticks{position:absolute;left:0;right:0;top:27px;height:16px;font-size:11px;color:var(--muted);pointer-events:none}
.range2 .ticks span{position:absolute;transform:translateX(-50%);font-variant-numeric:tabular-nums}
.range2 .ticks span.in{color:var(--ink);font-weight:650}
.range2 .ticks span.in.hard{color:var(--bad)}
.layout > *{min-width:0}
.card{min-width:0;overflow-wrap:anywhere}
@media (max-width:860px){.layout{padding:16px}.keys{display:none}aside .panel{position:static}}
@media (max-width:600px){header{padding:10px 16px;gap:10px}body{padding-bottom:170px}
  .bar{display:grid;grid-template-columns:1fr 1fr;padding:10px 16px;gap:8px}.bar .spacer,.bar label,#pendCount{display:none}
  .bar .count{grid-column:1/-1}.bar input{width:auto;min-width:0}.bar #exportBtn{grid-column:1/-1}.toast{bottom:190px;max-width:90vw}
  .cards{grid-template-columns:1fr}}
.views button{font-size:14px;padding:6px 14px}
#batchDot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-left:4px;vertical-align:middle;background:transparent}
#batchDot.on{background:var(--ok);animation:pulse 1.4s ease-in-out infinite}
@keyframes pulse{50%{opacity:.25}}
textarea{resize:vertical}
.bigbar{height:10px;background:var(--chip);border-radius:99px;overflow:hidden;margin:12px 0}
.bigbar > div{height:100%;width:0;background:var(--accent);transition:width .4s}
.stats4{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.stats4 > div{background:var(--chip);border-radius:10px;padding:10px 12px;display:flex;flex-direction:column}
.stats4 b{font-size:22px;font-variant-numeric:tabular-nums;line-height:1.2}
.stats4 span{font-size:12px;color:var(--muted)}
@media (max-width:600px){.stats4{grid-template-columns:repeat(2,1fr)}}
.log{font:12px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--chip);border-radius:8px;padding:10px 12px;height:280px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}
.log .t{color:var(--muted);margin-right:8px}.log .ok{color:var(--ok)}.log .warn{color:#b7791f}.log .error{color:var(--bad);font-weight:600}
@media (prefers-color-scheme: dark){.log .warn{color:#e0b04a}}
table.bt{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
.bt th,.bt td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
.bt th{color:var(--muted);font-weight:600;font-size:12px}
.bt th:first-child,.bt td:first-child{text-align:left;white-space:normal}
.bt .full{color:var(--ok);font-weight:600}.bt .part{color:#b7791f}.bt .none{color:var(--muted)}
.bt tfoot td{font-weight:650;border-bottom:none}
</style>
</head>
<body>
<header>
  <h1>📚 Study Flashcards</h1>
  <div class="tabs views" id="views" role="tablist">
    <button data-v="review" class="on" role="tab">Review</button>
    <button data-v="batch" role="tab" title="Pre-generate a card bank for the GitHub Pages site">Batch → bank<span id="batchDot"></span></button>
  </div>
  <span class="pill" id="llmPill"><span class="dot" id="llmDot"></span><span id="llmText">Connecting…</span></span>
  <select id="model" title="Model"></select>
  <div class="spacer"></div>
  <span class="small keys">Keys: <kbd>J</kbd>/<kbd>K</kbd> move · <kbd>A</kbd> accept · <kbd>R</kbd> reject · <kbd>E</kbd> edit</span>
  <button id="booksBtn" title="Add PDF books and build the library catalog">📚 Books<span id="libDot"></span></button>
  <button id="settingsBtn">⚙ Settings</button>
</header>

<div class="banner" id="banner" role="alert" hidden><div id="bannerText"></div><button class="primary" id="bannerBooks" style="margin-left:auto;flex:none">📚 Add &amp; catalog books</button><button id="bannerClose" style="margin-left:0;flex:none" aria-label="Dismiss">✕</button></div>

<div class="layout" id="reviewView">
  <aside>
    <div class="panel">
      <h2>Generate</h2>
      <div class="row" style="justify-content:space-between">
        <span class="small" id="topicCount">0 topics selected</span>
        <span style="flex:0;white-space:nowrap"><button class="linkbtn" id="allTopics">all</button> · <button class="linkbtn" id="noTopics">none</button></span>
      </div>
      <div class="chips" id="topics" style="margin-top:6px"></div>
      <div class="small" id="libInfo" style="margin-top:8px"></div>
      <div id="bookFilterWrap" hidden>
        <label class="f" for="bookFilter">Book filter</label>
        <select id="bookFilter" style="width:100%"><option value="">All books</option></select>
      </div>
      <label class="f">Custom topic (optional, searched for in the books)</label>
      <input id="custom" placeholder="e.g. a specific concept, method or rule">
      <label class="f">Cards per topic</label>
      <input id="count" type="number" min="1" max="40" value="8" style="width:100%">
      <label class="f" style="display:flex;justify-content:space-between;align-items:baseline;gap:8px">
        <span style="white-space:nowrap">Difficulty</span><span class="diffnum" id="diffVal"></span>
      </label>
      <div id="diffRange"></div>
      <div class="small" id="diffDesc" style="min-height:2.9em"></div>
      <label class="f">Focus</label>
      <select id="angle" style="width:100%"><option value="mixed">Mixed (varies per batch)</option></select>
      <label class="f" style="display:flex;gap:8px;align-items:center;color:var(--ink)">
        <input type="checkbox" id="useWeb" checked> Write cards from the books
      </label>
      <label class="f subopt" style="display:flex;gap:8px;align-items:center;color:var(--ink)" title="A second LLM pass compares each card with the pages it was written from">
        <input type="checkbox" id="verify" checked> Fact-check each card against its pages
      </label>
      <label class="f subopt" style="display:flex;gap:8px;align-items:center;color:var(--ink);margin-left:48px !important" title="For cards their own pages don't confirm: search every book for that specific fact, then check again">
        <input type="checkbox" id="deepCheck" checked> Search the other books for unconfirmed cards
      </label>
      <label class="f subopt" style="display:flex;gap:8px;align-items:center;color:var(--ink)">
        <input type="checkbox" id="autoReject" checked> Move contradicted and duplicate cards to Rejected
      </label>
      <div style="display:flex;gap:8px;margin-top:14px">
        <button class="primary" id="genBtn" style="flex:1">Generate cards</button>
        <button id="stopBtn" disabled>Stop</button>
      </div>
      <div class="progress" id="prog"><div></div></div>
      <div class="small" id="status"></div>
    </div>
  </aside>

  <main>
    <div class="toolbar">
      <div class="tabs" id="tabs">
        <button data-f="pending" class="on">Pending <span></span></button>
        <button data-f="accepted">Accepted <span></span></button>
        <button data-f="rejected">Rejected <span></span></button>
        <button data-f="all">All <span></span></button>
      </div>
      <select id="checkFilter" aria-label="Filter by fact-check result">
        <option value="">All checks</option>
        <option value="supported">✓ Supported</option>
        <option value="not_in_source">? Not in source</option>
        <option value="contradicted">✗ Contradicted</option>
        <option value="unchecked">Not checked</option>
        <option value="duplicate">≈ In bank</option>
      </select>
      <input id="search" placeholder="Search cards…" style="flex:1;min-width:160px">
      <button id="acceptVisible">✓ Accept all shown</button>
      <button id="clearRejected">🗑 Delete rejected</button>
    </div>
    <div class="cards" id="cards"></div>
  </main>
</div>

<div class="layout" id="batchView" hidden>
  <aside>
    <div class="panel">
      <h2>Build card bank</h2>
      <div class="small">Writes many cards from the books in the background and saves them to a CSV for the website.
        It keeps running if you close this page, and re-running only tops up what's missing.</div>
      <div class="row" style="justify-content:space-between;margin-top:12px">
        <span class="small" id="bTopicCount"></span>
        <span style="flex:0;white-space:nowrap"><button class="linkbtn" id="bAll">all</button> · <button class="linkbtn" id="bNone">none</button></span>
      </div>
      <div class="chips" id="bTopics" style="margin-top:6px"></div>
      <div id="bBookFilterWrap" hidden>
        <label class="f" for="bBookFilter">Book filter</label>
        <select id="bBookFilter" style="width:100%"><option value="">All books</option></select>
      </div>
      <label class="f" for="bCustom">Extra topics (one per line)</label>
      <textarea id="bCustom" rows="2" style="width:100%" placeholder="Searched for in the books"></textarea>
      <label class="f" style="display:flex;justify-content:space-between;align-items:baseline;gap:8px">
        <span style="white-space:nowrap">Difficulty range</span><span class="diffnum" id="bRangeVal"></span>
      </label>
      <div id="bRange"></div>
      <div class="small" id="bRangeDesc" style="min-height:2.9em"></div>
      <div class="row">
        <div><label class="f" for="bCount">Cards per topic per level</label><input id="bCount" type="number" min="1" max="1000" value="24" style="width:100%"></div>
        <div><label class="f" for="bBatch">Cards per LLM call</label><input id="bBatch" type="number" min="1" max="20" value="8" style="width:100%"></div>
      </div>
      <label class="f" style="display:flex;gap:8px;align-items:center;color:var(--ink)">
        <input type="checkbox" id="bWeb" checked> Write cards from the books
      </label>
      <label class="f subopt" style="display:flex;gap:8px;align-items:center;color:var(--ink)">
        <input type="checkbox" id="bVerify" checked> Fact-check each card against its pages
      </label>
      <label class="f subopt" style="display:flex;gap:8px;align-items:center;color:var(--ink);margin-left:48px !important">
        <input type="checkbox" id="bDeep" checked> Search the other books for unconfirmed cards
      </label>
      <label class="f subopt" style="display:flex;gap:8px;align-items:center;color:var(--ink)">
        <input type="checkbox" id="bDrop" checked> Leave contradicted cards out of the bank
      </label>
      <label class="f" for="bOut">Bank file (inside the app folder)</label>
      <input id="bOut" value="docs/cards/cards.csv" style="width:100%">
      <div class="small" id="bPlan" style="margin-top:10px"></div>
      <div style="display:flex;gap:8px;margin-top:12px">
        <button class="primary" id="bStart" style="flex:1">Start building</button>
        <button id="bStop" disabled>Stop</button>
      </div>
      <div class="small" style="margin-top:8px">Uses the LLM, model and temperature from the top bar and ⚙ Settings.</div>
    </div>
  </aside>

  <main>
    <div class="panel">
      <div class="row" style="justify-content:space-between"><h2 style="margin:0;flex:0;white-space:nowrap">Progress</h2><span class="small" id="bState" style="text-align:right">Idle</span></div>
      <div class="bigbar"><div id="bBar"></div></div>
      <div class="stats4">
        <div><b id="sAdded">–</b><span>added this run</span></div>
        <div><b id="sBank">–</b><span>cards in bank</span></div>
        <div><b id="sRate">–</b><span>cards / min</span></div>
        <div><b id="sEta">–</b><span>time left</span></div>
      </div>
      <div class="small" id="bNow" style="margin:10px 0 8px;min-height:1.4em"></div>
      <div class="log" id="bLog" aria-live="polite"><span class="t" id="bLogEmpty">No run yet. Pick topics and levels, then Start building.</span></div>
    </div>
    <div class="panel" style="margin-top:16px">
      <div class="row" style="justify-content:space-between"><h2 style="margin:0;flex:0;white-space:nowrap">Bank contents</h2><span style="flex:0;display:flex;gap:8px;align-items:center"><span class="small" id="bFile" style="text-align:right"></span><button id="bDedupe" style="padding:4px 10px;font-size:12px">Check duplicates</button></span></div>
      <div style="overflow:auto;margin-top:8px"><table class="bt" id="bTable"></table></div>
      <div class="small" id="bChecks" style="margin-top:8px"></div>
    </div>
  </main>
</div>

<div class="bar" id="bar">
  <span class="count" id="selCount">0 cards selected</span>
  <span class="small" id="pendCount"></span>
  <div class="spacer"></div>
  <label class="small">Deck</label>
  <input id="deck" value="Study cards">
  <select id="format">
    <option value="apkg">Anki package (.apkg)</option>
    <option value="txt">Anki text import (.txt)</option>
  </select>
  <button id="addBankBtn" title="Add accepted cards to docs/cards/cards.csv">＋ Add to bank</button>
  <button class="primary" id="exportBtn">⬇ Export all selected cards</button>
</div>

<dialog id="settings">
  <h2 style="margin-top:4px">Settings</h2>
  <label class="f">LLM server address</label>
  <div class="row"><input id="llmBase" placeholder="http://localhost:18982"><button id="connectBtn" style="flex:0">Connect</button></div>
  <div class="small" style="margin-top:6px">Point at any OpenAI-compatible server or Ollama (e.g. <code>http://localhost:11434</code>, <code>:8080</code>, <code>:1234</code>). Requests go through this Python server, so no CORS setup is needed.</div>
  <label class="f">Temperature</label>
  <input id="temp" type="number" step="0.1" min="0" max="2" value="0.7">
  <label class="f">Danger zone</label>
  <button id="wipe" style="color:var(--bad)">Delete all cards</button>
  <div style="text-align:right;margin-top:16px"><button class="primary" id="closeSettings">Done</button></div>
</dialog>

<div class="toast" id="toast"></div>

<script src="/library_ui.js"></script>
<script>
const $ = s => document.querySelector(s);
const S = { cards: [], filter: 'pending', q: '', focus: null, editing: null, cfg: null, stop: false, busy: false, view: 'review' };
const LS = 'study_flashcards_v1';

function save(){ try{ localStorage.setItem(LS, JSON.stringify({cards:S.cards, deck:$('#deck').value, base:$('#llmBase').value, model:$('#model').value, temp:$('#temp').value, diffLo: S.diff ? S.diff.get()[0] : undefined, diffHi: S.diff ? S.diff.get()[1] : undefined})) }catch(e){} }
function showDifficulty(){
  if(!S.diff) return;
  const [l, h] = S.diff.get(), v = $('#diffVal'), n = h - l + 1;
  v.textContent = '';
  const b = document.createElement('b'); b.textContent = l === h ? l : `${l}–${h}`;
  v.append(b, '/10 · ' + (l === h ? levelName(l) : `${levelName(l)} → ${levelName(h)}`));
  v.classList.toggle('hard', h >= 7);
  const per = Math.max(1, Math.min(40, +$('#count').value || 8));
  const d = (S.cfg && S.cfg.difficulty || []).find(x => x.level === l);
  let txt = n === 1 ? (d ? 'Written for ' + d.audience + '.' : '')
    : `Each topic's ${per} cards are spread across these ${n} levels`
      + (per >= n ? ` (${per % n ? Math.floor(per / n) + '–' + Math.ceil(per / n) : per / n} per level).` : ` (${per} of the ${n} levels, picked at random).`);
  if(h >= 7) txt += ' Levels 7+ are beyond exam level; check these cards carefully.';
  $('#diffDesc').textContent = txt;
}
$('#count').addEventListener('input', showDifficulty);
function load(){ try{ const d = JSON.parse(localStorage.getItem(LS) || '{}'); S.cards = d.cards || []; return d }catch(e){ return {} } }
function toast(msg){ const t=$('#toast'); t.textContent=msg; t.classList.add('show'); clearTimeout(t._h); t._h=setTimeout(()=>t.classList.remove('show'),2200) }
function showBanner(msg){
  const t = $('#bannerText'); t.textContent = '';
  const b = document.createElement('b'); b.textContent = 'No book library yet. '; t.append(b, msg);
  $('#banner').hidden = false;
}
function showLibrary(cfg){
  const L = cfg.library || {};
  if(!L.exists || !L.categories){ showBanner(L.exists ? 'The library has no categories yet: run python catalog_books.py to finish cataloguing.' : cfg.library_help); return }
  $('#libInfo').textContent = `Library: ${L.subject || 'books'} · ${L.books} book${L.books === 1 ? '' : 's'} · ${L.chunks} chunks · ${L.categories} categories`;
}
function topicTitle(t){ return (t.description ? t.description + '\n' : '') + `${t.chunks} chunk${t.chunks === 1 ? '' : 's'} of book text; ${t.used} used so far for these cards.` }
function uid(){ return Math.random().toString(36).slice(2,10)+Date.now().toString(36) }

async function api(path, body){
  const r = await fetch(path, body ? {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)} : {});
  if(!r.ok){ let m = 'HTTP '+r.status; try{ m = (await r.json()).error || m }catch(e){}; throw new Error(m) }
  return r;
}

function setLLM(base, ok, models, prefer){
  $('#llmBase').value = base || '';
  $('#llmDot').classList.toggle('ok', !!ok);
  $('#llmText').textContent = ok ? base.replace(/^https?:\/\//,'') : 'LLM not reachable — open Settings';
  const sel = $('#model'); sel.innerHTML = '';
  (models.length ? models : ['(default model)']).forEach(m => { const o=document.createElement('option'); o.value = models.length ? m : ''; o.textContent=m; sel.appendChild(o) });
  if(prefer && models.includes(prefer)) sel.value = prefer;
}

async function init(){
  const saved = load();
  if(saved.temp) $('#temp').value = saved.temp;
  const cfg = await (await api('/api/config')).json();
  $('#deck').value = saved.deck || (cfg.library && cfg.library.subject ? cfg.library.subject[0].toUpperCase() + cfg.library.subject.slice(1) : 'Study cards');
  S.cfg = cfg;
  const lo0 = +(saved.diffLo || saved.difficulty || cfg.default_difficulty || 5);
  const hi0 = Math.max(lo0, +(saved.diffHi || saved.difficulty || lo0));
  S.diff = rangeSlider($('#diffRange'), {lo: lo0, hi: hi0, onChange: () => { showDifficulty(); save() }});
  showDifficulty();
  if(saved.base && saved.base !== cfg.llm_base && !cfg.llm_ok){
    const r = await (await api('/api/connect', {base_url: saved.base})).json();
    setLLM(r.llm_base, r.llm_ok, r.models, saved.model);
  } else setLLM(cfg.llm_base, cfg.llm_ok, cfg.models, saved.model);
  const tp = $('#topics');
  cfg.topics.forEach((t,i) => { const c=document.createElement('span'); c.className='chip'+(i<3?' on':''); c.textContent=t.name; c.dataset.cat=t.cat; c.title=topicTitle(t); c.onclick=()=>{c.classList.toggle('on');topicCount()}; tp.appendChild(c) });
  showLibrary(cfg);
  if((cfg.books || []).length > 1){
    ['#bookFilter', '#bBookFilter'].forEach(sel => {
      const s = $(sel); cfg.books.forEach(b => { const o = document.createElement('option'); o.value = b.id; o.textContent = b.title; s.appendChild(o) });
    });
    $('#bookFilterWrap').hidden = false; $('#bBookFilterWrap').hidden = false;
  }
  cfg.angles.forEach(a => { const o=document.createElement('option'); o.value=a; o.textContent=a[0].toUpperCase()+a.slice(1); $('#angle').appendChild(o) });
  if(!cfg.apkg){ const o=$('#format option[value=apkg]'); o.disabled=true; o.textContent='.apkg (pip install genanki)'; $('#format').value='txt' }
  topicCount(); render();
  initBatch(cfg);
}
function topicCount(){ $('#topicCount').textContent = document.querySelectorAll('#topics .chip.on').length + ' topics selected' }
$('#allTopics').onclick = () => { document.querySelectorAll('#topics .chip').forEach(c=>c.classList.add('on')); topicCount() };
$('#noTopics').onclick = () => { document.querySelectorAll('#topics .chip').forEach(c=>c.classList.remove('on')); topicCount() };

// ---------- generation ----------
async function generate(){
  const jobs = [...document.querySelectorAll('#topics .chip.on')].map(c => ({topic:c.textContent, cat:c.dataset.cat}));
  const custom = $('#custom').value.trim();
  if(custom) jobs.push({topic:custom, cat:custom});
  if(!jobs.length) return toast('Pick at least one topic');
  const per = Math.max(1, Math.min(40, +$('#count').value || 8));
  const BATCH = 8;
  const batches = [];
  // spread each topic's cards evenly over the difficulty range (leftovers go to random levels)
  const [lo, hi] = S.diff.get(), levels = Array.from({length: hi - lo + 1}, (_, i) => lo + i);
  jobs.forEach(j => {
    const share = Object.fromEntries(levels.map(l => [l, Math.floor(per / levels.length)]));
    const extra = [...levels].sort(() => Math.random() - .5).slice(0, per % levels.length);
    extra.forEach(l => share[l]++);
    levels.forEach(l => { for(let left = share[l]; left > 0; left -= BATCH) batches.push({...j, level: l, n: Math.min(BATCH, left)}) });
  });

  S.busy = true; S.stop = false; $('#genBtn').disabled = true; $('#stopBtn').disabled = false;
  $('#prog').style.display = 'block'; let made = 0, errs = [], moved = 0, dupCount = 0; const checks = {};
  for(let i=0;i<batches.length && !S.stop;i++){
    const b = batches[i];
    $('#status').textContent = `Batch ${i+1}/${batches.length}: ${b.topic} (L${b.level})…`;
    $('#prog > div').style.width = (i/batches.length*100)+'%';
    try{
      const avoid = S.cards.filter(c => c.topic === b.topic).map(c => c.front);
      const res = await (await api('/api/generate', {
        base_url: $('#llmBase').value, model: $('#model').value, topic: b.topic, category: b.cat,
        count: b.n, difficulty: b.level, angle: $('#angle').value,
        use_books: $('#useWeb').checked, books: $('#bookFilter').value ? [$('#bookFilter').value] : null,
        verify: $('#useWeb').checked && $('#verify').checked,
        deep_check: $('#deepCheck').checked, temperature: +$('#temp').value, avoid })).json();
      res.cards.forEach(c => {
        const bad = ((c.check && c.check.verdict === 'contradicted') || c.duplicate) && $('#autoReject').checked;
        if(bad) moved++;
        if(c.duplicate) dupCount++;
        if(c.check) checks[c.check.verdict] = (checks[c.check.verdict] || 0) + 1;
        S.cards.push({...c, id:uid(), status: bad ? 'rejected' : 'pending'});
      });
      made += res.cards.length;
      if(res.note) errs.push(res.note);
      save(); render();
    }catch(e){ errs.push(b.topic+': '+e.message) }
  }
  $('#prog > div').style.width = '100%';
  setTimeout(()=>{ $('#prog').style.display='none' }, 600);
  const ck = Object.keys(checks).length ? `\nFact-check: ✓ ${checks.supported||0} supported · ? ${checks.not_in_source||0} not in source · ✗ ${checks.contradicted||0} contradicted`
    + (checks.unchecked ? ` · ${checks.unchecked} not checked` : '') + (moved ? ` (${moved} moved to Rejected)` : '') : '';
  $('#status').textContent = (S.stop?'Stopped. ':'Done. ') + `${made} new cards.` + ck
    + (dupCount ? `\n${dupCount} already in the bank (≈ duplicates)` + ($('#autoReject').checked ? ', moved to Rejected.' : '.') : '') + (errs.length ? '\n⚠ '+[...new Set(errs)].join('\n⚠ ') : '');
  S.busy = false; $('#genBtn').disabled = false; $('#stopBtn').disabled = true;
  if(made && S.filter !== 'pending' && S.filter !== 'all'){ S.filter='pending'; render() }
}
$('#genBtn').onclick = generate;
$('#stopBtn').onclick = () => { S.stop = true; $('#status').textContent = 'Stopping after current batch…' };

// ---------- rendering ----------
function visible(){
  const q = S.q.toLowerCase();
  const cf = $('#checkFilter').value;
  return S.cards.filter(c => (S.filter==='all' || c.status===S.filter) &&
    (!cf || (cf === 'duplicate' ? !!c.duplicate : (c.check ? c.check.verdict : 'unchecked') === cf)) &&
    (!q || (c.front+' '+c.back+' '+c.extra+' '+(c.tags||[]).join(' ')+' '+c.topic).toLowerCase().includes(q)));
}
function el(tag, cls, text){ const e=document.createElement(tag); if(cls) e.className=cls; if(text!=null) e.textContent=text; return e }

function render(){
  const counts = {pending:0, accepted:0, rejected:0, all:S.cards.length};
  S.cards.forEach(c => counts[c.status]++);
  document.querySelectorAll('#tabs button').forEach(b => { b.classList.toggle('on', b.dataset.f===S.filter); b.querySelector('span').textContent = counts[b.dataset.f] });
  $('#selCount').textContent = `${counts.accepted} card${counts.accepted===1?'':'s'} selected`;
  $('#pendCount').textContent = counts.pending ? `(${counts.pending} still pending review)` : '';
  $('#exportBtn').disabled = $('#addBankBtn').disabled = !counts.accepted;

  const box = $('#cards'); box.innerHTML = '';
  const list = visible();
  if(!list.length){
    const e = el('div','empty', S.cards.length ? 'No cards in this view.' : 'No cards yet. Pick some topics on the left and hit “Generate cards”.');
    e.style.gridColumn='1/-1'; box.appendChild(e); return;
  }
  list.forEach(c => {
    const editing = S.editing === c.id;
    const d = el('div', 'card '+c.status+(S.focus===c.id?' focus':'')); d.dataset.id = c.id;
    const meta = el('div','meta'); meta.appendChild(el('span','tag',c.topic));
    if(c.difficulty){ const lv = el('span','tag lvl'+(c.difficulty>=7?' hard':''),'Lvl '+c.difficulty); lv.title='Difficulty '+c.difficulty+'/10'; meta.appendChild(lv) }
    (c.tags||[]).filter(t=>!t.includes('::')).forEach(t => meta.appendChild(el('span','tag','#'+t)));
    const ck = checkBadge(c); if(ck) meta.appendChild(ck);
    if(c.duplicate){ const du = el('span','tag ck-bad','≈ In bank'); du.title = `Similar (${c.duplicate.score}) to a card in ${c.duplicate.file}: ${c.duplicate.text} → ${c.duplicate.answer}`; meta.appendChild(du) }
    d.appendChild(meta);
    const fields = [['front','q'],['back','a'],['extra','x']];
    fields.forEach(([k,cls]) => {
      if(!c[k] && !editing) return;
      const f = el('div', cls, c[k] || '');
      if(editing){ f.contentEditable = 'true'; f.dataset.k = k; if(k==='extra' && !c[k]) f.dataset.placeholder='extra';
        f.onblur = () => { const v = f.innerText.trim(); if(v !== (c[k]||'') && c.check && k !== 'extra'){ c.check.stale = true; c.tags = (c.tags||[]).filter(t => !t.startsWith('check::')) } c[k] = v; save() } }
      d.appendChild(f);
    });
    const ev = evidenceBox(c); if(ev) d.appendChild(ev);
    const act = el('div','actions');
    const a = el('button','acc', c.status==='accepted' ? '✓ Accepted' : '✓ Accept'); a.onclick = () => setStatus(c, c.status==='accepted'?'pending':'accepted');
    const r = el('button','rej', '✕ Reject'); r.onclick = () => setStatus(c, c.status==='rejected'?'pending':'rejected');
    const e = el('button','', editing ? 'Done' : '✎ Edit'); e.onclick = () => { S.editing = editing ? null : c.id; render(); if(!editing) box.querySelector(`[data-id="${c.id}"] [contenteditable]`)?.focus() };
    act.append(a, r, e); d.appendChild(act);
    d.onmousedown = ev => { if(S.focus!==c.id){ S.focus=c.id; document.querySelectorAll('.card.focus').forEach(x=>x.classList.remove('focus')); d.classList.add('focus') } };
    box.appendChild(d);
  });
  if(window.StudyMath) StudyMath.render(box);
}
function setStatus(c, st){ c.status = st; save(); render() }

// Fact-check badge and evidence (shared look with the GitHub Pages site)
const CHECK_LOOK = {
  supported:     ['✓ Book', 'ck-ok',  'Supported by the book'],
  not_in_source: ['? Not in source', 'ck-none', "None of the sources checked mention this. Verify it yourself."],
  contradicted:  ['✗ Contradicted', 'ck-bad', 'A source appears to contradict this card'],
  unchecked:     ['– Not checked', 'ck-none', 'This card was not fact-checked'],
};
function checkBadge(c){
  if(!c.check){
    if(!/ p+\. /.test(c.source||'')) return null;
    const w = el('span','tag','📖 From the book'); w.title = 'Written from ' + c.source.replace(/^LLM \+ /, '') + '. Not fact-checked.'; return w;
  }
  const ck = c.check, ref = ck.source_ref;
  let [label, cls, tip] = CHECK_LOOK[ck.verdict] || CHECK_LOOK.unchecked;
  if(ck.verdict === 'supported' && ref && ref.label) label = '✓ Book · ' + ref.label.replace(/^.*?, (p\. .*)$/, '$1');
  const b = el('span', 'tag ' + cls, label + (ck.stale ? ' (before edit)' : ''));
  b.title = (ck.stale ? 'Checked before you edited this card. ' : '') + tip + '.'
    + (ref && ck.verdict !== 'not_in_source' ? ' Source: ' + ref.label + '.' : '')
    + (ck.note ? ' ' + ck.note : '')
    + (ck.searched && ck.searched.length ? ' Searched: ' + ck.searched.join('; ') + '.' : '');
  return b;
}
function evidenceBox(c){
  const ck = c.check; if(!ck) return null;
  const ref = ck.source_ref, bad = ck.verdict === 'contradicted', ok = ck.verdict === 'supported';
  if(!ck.evidence && !(ck.searched && ck.searched.length)) return null;
  const d = el('details', 'ev ' + (bad ? 'bad' : ok ? 'ok' : 'none')); if(bad) d.open = true;
  const head = bad ? 'Why it was flagged' : ok ? 'Evidence' : ck.evidence ? "Closest passage (doesn't confirm the card)" : 'Sources searched';
  d.appendChild(el('summary', '', head + (ref && ck.evidence ? ' · ' + ref.label : '')));
  if(c.source && / p+\. /.test(c.source)){ const w = el('div', '', 'Written from ' + c.source.replace(/^LLM \+ /, '').replace(/ \| .*$/, '')); w.style.marginBottom = '4px'; d.appendChild(w) }
  const p = el('div');
  if(ck.evidence){ p.append(el('q', '', ck.evidence)); if(ck.note) p.append(' — ' + ck.note) }
  else if(ck.note) p.append(ck.note);
  if(ref && ref.url && ck.evidence){
    const a = el('a', '', ref.kind === 'book' ? ref.label : (ref.title || 'Open source')); a.href = ref.url; a.target = '_blank'; a.rel = 'noopener';
    const line = el('div'); line.style.marginTop = '4px'; line.append('Source: ', a); p.appendChild(line);
  }
  if(ck.searched && ck.searched.length){
    const s = el('div', '', (ck.evidence ? 'Also searched: ' : '') + ck.searched.join('; ')); s.style.marginTop = '4px'; p.appendChild(s);
  }
  d.appendChild(p); return d;
}

document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => { S.filter = b.dataset.f; render() });
$('#search').oninput = e => { S.q = e.target.value; render() };
$('#checkFilter').onchange = render;
const syncChecks = () => { const w = $('#useWeb').checked; $('#verify').disabled = !w; $('#deepCheck').disabled = !w || !$('#verify').checked };
$('#useWeb').onchange = syncChecks; $('#verify').onchange = syncChecks;
$('#acceptVisible').onclick = () => { const v = visible().filter(c=>c.status!=='accepted'); v.forEach(c=>c.status='accepted'); save(); render(); toast(`Accepted ${v.length} cards`) };
$('#clearRejected').onclick = () => { const n = S.cards.filter(c=>c.status==='rejected').length; if(!n) return toast('No rejected cards'); if(confirm(`Delete ${n} rejected cards?`)){ S.cards = S.cards.filter(c=>c.status!=='rejected'); save(); render() } };

// keyboard review
document.addEventListener('keydown', e => {
  if(S.view !== 'review' || e.target.isContentEditable || ['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName) || e.metaKey || e.ctrlKey) return;
  const list = visible(); if(!list.length) return;
  let i = list.findIndex(c => c.id === S.focus);
  const k = e.key.toLowerCase();
  if(k==='j' || k==='arrowdown'){ i = Math.min(list.length-1, i+1) }
  else if(k==='k' || k==='arrowup'){ i = Math.max(0, i-1) }
  else if((k==='a' || k==='r') && i>=0){
    const c = list[i]; const st = k==='a' ? 'accepted' : 'rejected';
    c.status = c.status===st ? 'pending' : st;
    const next = visible(); const ni = next.findIndex(x=>x.id===c.id);
    S.focus = ni>=0 ? (next[ni+1]||next[ni]).id : (next[i]||next[next.length-1]||{}).id;
    save(); render(); scrollFocus(); e.preventDefault(); return;
  }
  else if(k==='e' && i>=0){ S.editing = list[i].id; render(); document.querySelector(`[data-id="${S.editing}"] [contenteditable]`)?.focus(); e.preventDefault(); return }
  else return;
  if(i<0) i=0; S.focus = list[i].id; render(); scrollFocus(); e.preventDefault();
});
function scrollFocus(){ document.querySelector('.card.focus')?.scrollIntoView({block:'nearest', behavior:'smooth'}) }

// ---------- export ----------
$('#addBankBtn').onclick = async () => {
  const cards = S.cards.filter(c => c.status === 'accepted');
  if(!cards.length) return toast('Accept some cards first');
  try{
    const r = await (await api('/api/bank/add', {out: $('#bOut').value.trim(), cards})).json();
    toast(`Added ${r.added} to ${r.path} (now ${r.total})` + (r.skipped ? `; skipped ${r.skipped} already there` + (r.near_duplicates ? ` (${r.near_duplicates} near-duplicates)` : '') : ''));
    if(S.view === 'batch') refreshBank();
  }catch(e){ toast('Could not add: ' + e.message) }
};
$('#exportBtn').onclick = async () => {
  const cards = S.cards.filter(c => c.status === 'accepted');
  if(!cards.length) return toast('Accept some cards first');
  try{
    const r = await api('/api/export', {cards, deck: $('#deck').value, format: $('#format').value});
    const blob = await r.blob(); const name = r.headers.get('X-Filename') || 'cards.apkg';
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(()=>URL.revokeObjectURL(a.href), 4000);
    toast(`Exported ${cards.length} cards → ${name}`);
  }catch(e){ toast('Export failed: '+e.message) }
};
$('#deck').onchange = save;

// ---------- batch: build the card bank ----------
const B = { since: 0, timer: null, stats: null, running: false, tick: 0, lastTotal: -1 };
// Two-handle range slider (difficulty min..max)
function rangeSlider(box, {min = 1, max = 10, lo, hi, hardFrom = 7, onChange}){
  box.classList.add('range2'); box.innerHTML = '';
  const mk = (tag, cls) => { const e = document.createElement(tag); if(cls) e.className = cls; return e };
  const track = mk('div', 'track'), fill = mk('div', 'fill'), ticks = mk('div', 'ticks');
  const a = mk('input'), b = mk('input');
  [a, b].forEach((x, i) => { x.type = 'range'; x.min = min; x.max = max; x.step = 1; x.setAttribute('aria-label', i ? 'Highest difficulty' : 'Lowest difficulty') });
  a.value = lo; b.value = hi;
  const pos = v => `calc(9px + ${(v - min) / (max - min)} * (100% - 18px))`;
  for(let n = min; n <= max; n++){ const t = mk('span', n >= hardFrom ? 'hard' : ''); t.textContent = n; t.style.left = pos(n); ticks.appendChild(t) }
  box.append(track, fill, a, b, ticks);
  function paint(){
    const l = +a.value, h = +b.value, span = h - l;
    fill.style.left = pos(l);
    fill.style.width = `calc(${span / (max - min)} * (100% - 18px))`;
    fill.classList.toggle('hard', h >= hardFrom);
    fill.style.setProperty('--hardstart', span ? Math.max(0, Math.min(100, (hardFrom - 0.5 - l) / span * 100)) + '%' : '0%');
    // when the handles overlap, keep the one that can still move on top
    a.style.zIndex = (l === h && l > (min + max) / 2) ? 3 : 1; b.style.zIndex = 2;
    [...ticks.children].forEach((t, i) => t.classList.toggle('in', i + min >= l && i + min <= h));
    a.setAttribute('aria-valuetext', `from level ${l}`); b.setAttribute('aria-valuetext', `to level ${h}`);
  }
  const fire = () => { paint(); onChange && onChange(+a.value, +b.value) };
  a.oninput = () => { if(+a.value > +b.value) a.value = b.value; fire() };
  b.oninput = () => { if(+b.value < +a.value) b.value = a.value; fire() };
  paint();
  return { get: () => [+a.value, +b.value], set(l, h){ a.value = l; b.value = h; paint() } };
}
const levelName = n => ((S.cfg && S.cfg.difficulty || []).find(d => d.level === +n) || {}).name || '';
const BLS = LS + '_batch';

function setView(v){
  S.view = v;
  $('#reviewView').hidden = v !== 'review';
  $('#batchView').hidden = v !== 'batch';
  $('#bar').hidden = v !== 'review';
  document.body.style.paddingBottom = v === 'review' ? '' : '20px';
  document.querySelectorAll('#views button').forEach(b => { b.classList.toggle('on', b.dataset.v === v); b.setAttribute('aria-selected', b.dataset.v === v) });
  $('.keys').style.visibility = v === 'review' ? '' : 'hidden';
  if(v === 'batch'){ refreshBank(); pollBatch() }
  try{ localStorage.setItem(LS + '_view', v) }catch(e){}
}
document.querySelectorAll('#views button').forEach(b => b.onclick = () => setView(b.dataset.v));

function chip(text, on, onToggle){
  const c = document.createElement('span'); c.className = 'chip' + (on ? ' on' : ''); c.textContent = text; c.tabIndex = 0;
  c.setAttribute('role', 'checkbox'); c.setAttribute('aria-checked', !!on);
  const tog = () => { c.classList.toggle('on'); c.setAttribute('aria-checked', c.classList.contains('on')); onToggle() };
  c.onclick = tog; c.onkeydown = e => { if(e.key === ' ' || e.key === 'Enter'){ e.preventDefault(); tog() } };
  return c;
}
function initBatch(cfg){
  let saved = {}; try{ saved = JSON.parse(localStorage.getItem(BLS) || '{}') }catch(e){}
  const changed = () => { saveBatch(); plan() };
  cfg.topics.forEach(t => {
    const c = chip(t.name, saved.topics ? saved.topics.includes(t.name) : true, changed);
    c.dataset.name = t.name; c.dataset.cat = t.cat; c.title = topicTitle(t); $('#bTopics').appendChild(c);
  });
  const dl = cfg.bank_default_levels || [3, 4, 5, 6];
  B.range = rangeSlider($('#bRange'), {lo: saved.lo || Math.min(...dl), hi: saved.hi || Math.max(...dl),
    onChange: () => { showRange(); changed() }});
  showRange();
  if(saved.custom) $('#bCustom').value = saved.custom;
  if(saved.count) $('#bCount').value = saved.count;
  if(saved.batch) $('#bBatch').value = saved.batch;
  if(saved.web === false) $('#bWeb').checked = false;
  if(saved.verify === false) $('#bVerify').checked = false;
  if(saved.drop === false) $('#bDrop').checked = false;
  if(saved.deep === false) $('#bDeep').checked = false;
  const syncWeb = () => { $('#bVerify').disabled = !$('#bWeb').checked; $('#bDrop').disabled = $('#bDeep').disabled = !$('#bWeb').checked || !$('#bVerify').checked };
  syncWeb(); ['#bWeb', '#bVerify'].forEach(id => $(id).addEventListener('change', syncWeb));
  $('#bOut').value = (saved.out && saved.out !== 'docs/cards.csv' ? saved.out : '') || cfg.default_bank || 'docs/cards/cards.csv';
  ['#bCustom', '#bCount', '#bBatch', '#bWeb', '#bVerify', '#bDrop', '#bDeep'].forEach(id => { $(id).oninput = changed; $(id).onchange = changed });
  $('#bOut').onchange = () => { saveBatch(); refreshBank() };
  $('#bAll').onclick = () => { document.querySelectorAll('#bTopics .chip').forEach(c => { c.classList.add('on'); c.setAttribute('aria-checked', true) }); changed() };
  $('#bNone').onclick = () => { document.querySelectorAll('#bTopics .chip').forEach(c => { c.classList.remove('on'); c.setAttribute('aria-checked', false) }); changed() };
  $('#bStart').onclick = startBatch;
  $('#bStop').onclick = async () => { $('#bStop').disabled = true; try{ await api('/api/batch/stop', {}) }catch(e){ toast(e.message) } pollBatch() };
  let view = 'review'; try{ view = localStorage.getItem(LS + '_view') || 'review' }catch(e){}
  setView(view === 'batch' ? 'batch' : 'review');
  if(view !== 'batch') pollBatch();   // notice a build that is still running from earlier
}
function showRange(){
  const [l, h] = B.range.get();
  $('#bRangeVal').innerHTML = '';
  const b = document.createElement('b'); b.textContent = l === h ? `${l}` : `${l}–${h}`;
  $('#bRangeVal').append(b, '/10 · ' + (l === h ? levelName(l) : `${levelName(l)} → ${levelName(h)}`));
  $('#bRangeVal').classList.toggle('hard', h >= 7);
  const n = h - l + 1;
  $('#bRangeDesc').textContent = `${n} level${n === 1 ? '' : 's'}; each gets its own set of cards.`
    + (h >= 7 ? ' Levels 7+ are beyond exam level; check these cards carefully.' : '');
}
function saveBatch(){
  try{ localStorage.setItem(BLS, JSON.stringify({
    topics: [...document.querySelectorAll('#bTopics .chip.on')].map(c => c.dataset.name),
    lo: B.range.get()[0], hi: B.range.get()[1],
    custom: $('#bCustom').value, count: $('#bCount').value, batch: $('#bBatch').value, web: $('#bWeb').checked,
    verify: $('#bVerify').checked, drop: $('#bDrop').checked, deep: $('#bDeep').checked, out: $('#bOut').value })) }catch(e){}
}
function batchOpts(){
  const topics = [...document.querySelectorAll('#bTopics .chip.on')].map(c => ({name: c.dataset.name, cat: c.dataset.cat}));
  $('#bCustom').value.split('\n').map(x => x.trim()).filter(Boolean).forEach(x => { if(!topics.some(t => t.name === x)) topics.push({name: x, cat: x}) });
  return {
    topics, levels: (([l, h]) => Array.from({length: h - l + 1}, (_, i) => l + i))(B.range.get()),
    count: Math.max(1, +$('#bCount').value || 24), batch: Math.max(1, Math.min(20, +$('#bBatch').value || 8)),
    use_books: $('#bWeb').checked, books: $('#bBookFilter').value ? [$('#bBookFilter').value] : null,
    verify: $('#bWeb').checked && $('#bVerify').checked,
    drop_contradicted: $('#bDrop').checked, deep_check: $('#bDeep').checked, out: $('#bOut').value.trim(),
    base_url: $('#llmBase').value, model: $('#model').value, temperature: +$('#temp').value,
  };
}
function plan(){
  const o = batchOpts(), stats = (B.stats && B.stats.stats) || {};
  $('#bTopicCount').textContent = document.querySelectorAll('#bTopics .chip.on').length + ' topics selected';
  let need = 0, calls = 0;
  o.topics.forEach(t => o.levels.forEach(l => { const miss = Math.max(0, o.count - ((stats[t.name] || {})[l] || 0)); need += miss; calls += Math.ceil(miss / o.batch) }));
  const target = o.topics.length * o.levels.length * o.count;
  $('#bPlan').textContent = !o.topics.length || !o.levels.length ? 'Pick at least one topic and one level.'
    : `${o.topics.length} topic${o.topics.length === 1 ? '' : 's'} × ${o.levels.length} level${o.levels.length === 1 ? '' : 's'} × ${o.count} = ${target.toLocaleString()} cards. `
      + (need ? `Needs ${need.toLocaleString()} more (~${o.verify ? calls * 2 : calls} LLM calls${o.verify ? ', including fact-checks' : ''}`
        + (o.verify && o.deep_check ? ', plus about one more per card that needs an extra lookup' : '') + ').' : 'The bank already has all of these.');
  $('#bStart').disabled = B.running || !need;
  renderBankTable();
}
async function refreshBank(){
  try{
    B.stats = await (await api('/api/bank?out=' + encodeURIComponent($('#bOut').value.trim()))).json();
    $('#sBank').textContent = B.stats.total.toLocaleString();
  }catch(e){ B.stats = null; $('#bFile').textContent = e.message }
  plan();
}
function renderBankTable(){
  const st = B.stats, tbl = $('#bTable'); tbl.innerHTML = '';
  if(!st) return;
  $('#bFile').textContent = `${st.path} · ${st.total.toLocaleString()} cards` + (st.exists ? '' : ' (will be created)');
  const o = batchOpts(), levels = [...new Set([...o.levels, ...st.levels])].sort((x, y) => x - y);
  const names = [...new Set([...o.topics.map(t => t.name), ...Object.keys(st.stats)])];
  const sel = new Set(o.topics.map(t => t.name));
  const head = tbl.createTHead().insertRow();
  const inRange = new Set(o.levels);
  ['Topic', ...levels, 'Total'].forEach((h, i) => {
    const th = document.createElement('th');
    th.textContent = typeof h === 'number' ? 'L' + h : h;
    if(typeof h === 'number'){ th.title = `Level ${h}: ${levelName(h)}`; if(!inRange.has(h)) th.style.opacity = .55; if(h >= 7) th.style.color = 'var(--bad)' }
    head.appendChild(th);
  });
  const body = tbl.createTBody(), tot = levels.map(() => 0);
  names.forEach(n => {
    const r = body.insertRow(), counts = levels.map(l => (st.stats[n] || {})[l] || 0);
    r.insertCell().textContent = n;
    if(!sel.has(n)) r.style.opacity = .55;
    counts.forEach((v, i) => {
      tot[i] += v; const td = r.insertCell(); td.textContent = v;
      td.className = v >= o.count ? 'full' : v ? 'part' : 'none';
    });
    r.insertCell().textContent = counts.reduce((a, b) => a + b, 0);
  });
  const ch = st.checks || {};
  $('#bChecks').textContent = st.total ? `Fact-check results in this bank: ✓ ${ch.supported || 0} supported · ? ${ch.not_in_source || 0} not in source · ✗ ${ch.contradicted || 0} contradicted · ${ch.unchecked || 0} not checked` : '';
  const f = tbl.createTFoot().insertRow(); f.insertCell().textContent = 'Total';
  tot.forEach(v => f.insertCell().textContent = v.toLocaleString());
  f.insertCell().textContent = tot.reduce((a, b) => a + b, 0).toLocaleString();
}
async function startBatch(){
  const o = batchOpts();
  if(!o.topics.length || !o.levels.length) return toast('Pick at least one topic and one level');
  try{
    await api('/api/batch/start', o);
    B.since = 0; $('#bLog').textContent = ''; B.running = true; plan(); pollBatch();
  }catch(e){ toast(e.message) }
}
function fmtTime(s){
  if(s == null) return '–';
  if(s < 60) return '<1 min';
  const m = Math.round(s / 60); return m < 60 ? m + ' min' : Math.floor(m / 60) + ' h ' + (m % 60) + ' min';
}
async function pollBatch(){
  clearTimeout(B.timer);
  let st;
  try{ st = await (await api('/api/batch/status?since=' + B.since)).json() }
  catch(e){ B.timer = setTimeout(pollBatch, 4000); return }
  const wasRunning = B.running;
  renderBatch(st);
  if(st.running){
    B.timer = setTimeout(pollBatch, 1500);
    if(S.view === 'batch' && (++B.tick % 3 === 0 || st.bank_total !== B.lastTotal)){ B.lastTotal = st.bank_total; refreshBank() }
  } else if(wasRunning){
    refreshBank();
    toast(st.error ? 'Bank build stopped with an error' : `Bank build ${st.stopped ? 'stopped' : 'finished'}: ${st.added} cards added`);
  }
}
function renderBatch(st){
  B.running = !!st.running;
  $('#batchDot').classList.toggle('on', B.running);
  $('#bStop').disabled = !st.running || st.stopping;
  if(st.idle){ $('#bState').textContent = 'Idle'; plan(); return }
  $('#bState').textContent = st.running ? (st.stopping ? 'Stopping…' : `Running · ${st.out}`)
    : st.error ? 'Stopped with an error' : st.stopped ? 'Stopped' : 'Finished';
  $('#bBar').style.width = (st.needed ? Math.min(100, st.added / st.needed * 100) : (st.finished ? 100 : 0)) + '%';
  $('#sAdded').textContent = st.needed ? `${st.added} / ${st.needed}` : st.added;
  $('#sBank').textContent = (st.bank_total || 0).toLocaleString();
  $('#sRate').textContent = st.rate ? (st.rate >= 10 ? Math.round(st.rate) : st.rate.toFixed(1)) : '–';
  $('#sEta').textContent = st.running ? fmtTime(st.eta_s) : (st.finished ? 'done' : '–');
  const ck = st.checks || {}, nck = Object.values(ck).reduce((a, b) => a + b, 0);
  $('#bNow').textContent = (st.current ? `Now: ${st.current.topic} [${st.current.label || st.current.level}] · pair ${st.current.index} of ${st.pairs_total}` : '')
    + (nck ? `${st.current ? ' · ' : ''}This run: ✓ ${ck.supported || 0} · ? ${ck.not_in_source || 0} · ✗ ${ck.contradicted || 0}` + (st.dropped ? ` (${st.dropped} left out)` : '') : '');
  const log = $('#bLog'), stick = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
  if((st.log || []).length) $('#bLogEmpty')?.remove();
  (st.log || []).forEach(e => {
    const line = document.createElement('div'); line.className = e.kind;
    const t = document.createElement('span'); t.className = 't'; t.textContent = e.t;
    line.append(t, e.msg); log.appendChild(line); B.since = Math.max(B.since, e.i);
  });
  while(log.childNodes.length > 600) log.removeChild(log.firstChild);
  if(stick) log.scrollTop = log.scrollHeight;
  plan();
}

// ---------- settings ----------
$('#settingsBtn').onclick = () => $('#settings').showModal();
$('#closeSettings').onclick = () => { save(); $('#settings').close() };
$('#connectBtn').onclick = async () => {
  $('#llmText').textContent = 'Connecting…';
  const r = await (await api('/api/connect', {base_url: $('#llmBase').value})).json();
  setLLM(r.llm_base, r.llm_ok, r.models); save();
  toast(r.llm_ok ? `Connected (${r.models.length} models)` : 'Could not reach that address');
};
$('#model').onchange = save;
$('#wipe').onclick = () => { if(confirm('Delete ALL cards (including accepted)?')){ S.cards=[]; save(); render(); $('#settings').close() } };

$('#bDedupe').onclick = () => DedupeUI.open('cards', refreshBank);
$('#bannerClose').onclick = () => { $('#banner').hidden = true };
LibraryUI.init({ getLLM: () => ({ base_url: $('#llmBase').value, model: $('#model').value }), toast });
$('#booksBtn').onclick = () => LibraryUI.open();
$('#bannerBooks').onclick = () => LibraryUI.open();
init().catch(e => { $('#llmText').textContent = 'Error: '+e.message });
</script>
</body>
</html>
"""



def print_library_status():
    s = LIB.stats()
    if not s["exists"]:
        print("Library: none yet - put PDFs in books/ and run `python catalog_books.py` first")
        return
    print(f"Library: {s['books']} books, {s['chunks']} chunks, {s['categories']} categories"
          f" ({s['subject'] or 'subject not named'}; catalog updated {s['updated']})")
    if s["categorised"] < s["chunks"]:
        print(f"  note: only {s['categorised']} of {s['chunks']} chunks are sorted into categories; run catalog_books.py to finish")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "bank":
        return bank_cli(sys.argv[2:])
    ap = argparse.ArgumentParser(description="Flashcards from your PDF books (web app). Run catalog_books.py first. "
                                 "Use `study_flashcards.py bank --help` to build the card bank from the command line.")
    ap.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0 = whole LAN)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--llm", default=None, help="LLM base URL (default: auto-detect localhost:18982)")
    ap.add_argument("--think", action="store_true", help="allow the model's thinking mode (off by default)")
    args = ap.parse_args()
    Handler.default_llm = normalize_base(args.llm) if args.llm else None
    llm.THINKING = args.think

    migrate_legacy_bank()
    refresh_manifests()
    found = detect_llm(Handler.default_llm)
    print(f"LLM: {found or 'not reachable yet (set it in the UI Settings)'}")
    print(f"Thinking mode: {'on' if llm.THINKING else 'off'}")
    print_library_status()
    print(f".apkg export: {'enabled' if genanki else 'disabled (pip install genanki) - .txt export still works'}")
    print(f"Open http://localhost:{args.port}  (or http://<this-machine-ip>:{args.port} on your LAN)")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
