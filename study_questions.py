#!/usr/bin/env python3
"""
Study Question Bank Builder (from your PDF books)
-------------------------------------------------
Writes exam-style single-best-answer questions (a scenario or question, five answer choices, an
explanation for every choice and a learning objective) from the books in your PDF library with a local LLM,
fact-checks them against the book pages like the flashcards, and builds the question bank
(docs/questions/questions.csv) for the website (docs/questions.html).

Lives next to study_flashcards.py and reuses its LLM, library and fact-check code. Run catalog_books.py
first, so there is a library to write from.

Run:
    python study_questions.py                  # serves on http://0.0.0.0:8001
    python study_questions.py --port 9001
    python study_questions.py --llm http://localhost:11434

The "Review" tab generates questions you can answer, accept / reject / edit and add to the bank;
the "Batch -> bank" tab pre-generates a large bank. From the command line:
    python study_questions.py bank --levels 3-6 --count 12
    python study_questions.py bank --help

Requirements: Python 3.8+ (and pypdf, for catalog_books.py).
"""

import argparse
import csv
import io
import json
import os
import random
import re
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

APP_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, APP_DIR)
try:
    import study_flashcards as rf
except ImportError as _ex:  # pragma: no cover
    sys.exit("study_questions.py needs study_flashcards.py, library.py and llm.py in the same folder "
             f"(it shares their LLM, library and fact-check code): {_ex}")

import llm  # noqa: E402
import study_dedupe  # near-duplicate check (same folder)  # noqa: E402

LIB = rf.LIB

# Question types (the second category, next to the topic): key, label, what to ask, typical lead-in.
QTYPES = [
    ("concept", "Concepts & definitions", "the principle, term, quantity or phenomenon being described",
     "Which of the following best describes ...?"),
    ("calculation", "Calculations", "a numeric result worked out from data given in the question (the choices are numbers "
     "with units; wrong ones come from typical mistakes such as a wrong unit, a wrong formula or a skipped step; the "
     "explanation shows the worked solution)", "Which of the following is closest to ...?"),
    ("application", "Applied scenarios", "the most appropriate action, choice or decision in a practical situation",
     "Which of the following is the most appropriate next step?"),
    ("methods", "Methods & instruments", "choosing or interpreting a method, instrument, test or measurement",
     "Which of the following is the most appropriate method for this measurement?"),
    ("standards", "Standards & requirements", "a rule, standard, limit, requirement or recommended practice that applies",
     "Which of the following is required in this situation?"),
    ("analysis", "Analysis & troubleshooting", "interpreting data or results, or the most likely cause of a problem",
     "Which of the following most likely explains these results?"),
]
QTYPE_KEYS = [k for k, *_ in QTYPES]
QTYPE_INFO = {k: (label, what, lead) for k, label, what, lead in QTYPES}

# Same 1-10 scale as the flashcards (names and audiences come from study_flashcards.DIFFICULTY_SCALE);
# this is what a question at each level looks like.
Q_FOCUS = {
    1: "A short, direct question (1-3 sentences) on a core definition or principle. One reasoning step.",
    2: "A short scenario or direct question (40-80 words) on basic principles or a one-step calculation.",
    3: "A scenario (60-110 words) where recognising the principle is followed by one more step (apply a formula, "
       "choose a method, interpret a result).",
    4: "A practical workplace scenario (80-130 words) with data: routine procedures, choosing instruments or methods, "
       "interpreting common measurements, basic rules and limits.",
    5: "A realistic scenario (90-150 words) with data: two-step reasoning, standard methods and their limitations; the "
       "distractors include common mistakes.",
    6: "A certification-exam-style scenario (100-170 words): specific values, standards and multi-step calculations; the "
       "distractors are close look-alikes and the results of typical errors.",
    7: "A senior-specialist scenario (110-180 words): less common situations, exceptions, precise requirements; every "
       "distractor should look reasonable to a generalist.",
    8: "An expert scenario (120-190 words): exact values from tables, edge cases, special situations, the reasoning "
       "behind standards.",
    9: "A subspecialist scenario (120-200 words): niche topics, deep theory, telling apart closely related concepts.",
    10: "A stumper (120-220 words): a rare but verifiable fact from the reference text, reached through several clues "
        "or a multi-step calculation; most practitioners should miss it, but the answer must still be unambiguous.",
}

LETTERS = "ABCDE"
DEFAULT_BANK = "docs/questions/questions.csv"
LEGACY_BANK = "docs/questions.csv"
BANK_DEFAULT_LEVELS = [3, 4, 5, 6]
BANK_FIELDS = (["id", "topic", "level", "qtype", "stem"] + [f"choice_{l}" for l in LETTERS.lower()]
               + ["answer", "explanation"] + [f"why_{l}" for l in LETTERS.lower()]
               + ["objective", "tags", "source", "created", "check", "evidence", "check_source", "check_url",
                  "key_check", "key_pick", "key_note", "section"])


# ----------------------------------------------------------------------------
# Parsing the model's questions
# ----------------------------------------------------------------------------
def _truthy(v):
    return v is True or str(v).strip().lower() in ("true", "yes", "1", "correct", "y")


def _strip_letter(s):
    return re.sub(r"^\s*\(?[A-Fa-f][\).:]\s+", "", str(s or "")).strip()


def _natural_key(text):
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", text.lower()) if t]


def parse_questions(raw, why=None):
    """Model reply -> list of questions with choices sorted alphabetically and lettered A-E.
    If `why` is a dict, it counts the reasons questions were dropped (for the log)."""
    why = why if why is not None else {}
    data = rf.json_items(raw)
    if not data:
        why["no readable JSON in the reply"] = 1
    out = []
    for o in data:
        if not isinstance(o, dict):
            continue
        stem = str(o.get("stem") or o.get("vignette") or o.get("question") or "").strip()
        lead = str(o.get("lead_in") or o.get("leadin") or "").strip()
        if lead and lead not in stem:
            stem = (stem + " " + lead).strip()
        raw_choices = o.get("choices") or o.get("options") or []
        answer_hint = str(o.get("answer") or o.get("correct") or "").strip()
        if isinstance(raw_choices, dict):  # {"A": "...", "B": "..."}
            raw_choices = [{"letter": k, "text": v} for k, v in raw_choices.items()]
        choices = []
        for i, ch in enumerate(raw_choices):
            if isinstance(ch, dict):
                t = _strip_letter(ch.get("text") or ch.get("choice") or ch.get("option") or "")
                letter = str(ch.get("letter") or LETTERS[i] if i < len(LETTERS) else "").strip().upper()[:1]
                choices.append({"text": t, "correct": _truthy(ch.get("correct")), "why": str(ch.get("why") or ch.get("explanation") or "").strip(),
                                "orig": letter})
            elif isinstance(ch, str):
                choices.append({"text": _strip_letter(ch), "correct": False, "why": "", "orig": LETTERS[i] if i < len(LETTERS) else ""})
        choices = [c for c in choices if c["text"]]
        if sum(c["correct"] for c in choices) != 1 and answer_hint:  # none or several marked: use the answer letter/text
            h = _strip_letter(answer_hint)
            hit = next((c for c in choices if (len(answer_hint) == 1 and c["orig"] == answer_hint.upper())
                        or rf.norm_text(c["text"]) == rf.norm_text(h)), None)
            if hit:
                for c in choices:
                    c["correct"] = c is hit
        whys = o.get("why") or o.get("distractors")
        if isinstance(whys, dict):  # {"A": "why A is wrong", ...}
            for c in choices:
                c["why"] = c["why"] or str(whys.get(c["orig"]) or whys.get(c["text"]) or "").strip()
        texts = [rf.norm_text(c["text"]) for c in choices]
        n_ok = sum(c["correct"] for c in choices)
        problem = ("no stem" if not stem else f"{len(choices)} answer choices instead of 5" if len(choices) not in (4, 5)
                   else "no choice marked correct" if n_ok == 0 else f"{n_ok} choices marked correct" if n_ok > 1
                   else "two choices with the same text" if len(set(texts)) != len(texts) else None)
        if problem:
            why[problem] = why.get(problem, 0) + 1
            continue
        choices.sort(key=lambda c: _natural_key(c["text"]))
        lettered, answer = [], ""
        for letter, c in zip(LETTERS, choices):
            lettered.append({"letter": letter, "text": c["text"], "why": "" if c["correct"] else c["why"]})
            if c["correct"]:
                answer = letter
        tags = o.get("tags") or []
        if isinstance(tags, str):
            tags = re.split(r"[,\s]+", tags)
        out.append({
            "stem": stem, "choices": lettered, "answer": answer,
            "explanation": str(o.get("explanation") or "").strip(),
            "objective": str(o.get("objective") or o.get("educational_objective") or "").strip(),
            "qtype": str(o.get("qtype") or o.get("type") or "").strip().lower(),
            "tags": [re.sub(r"\s+", "_", str(t).strip().lower()) for t in tags if str(t).strip()][:3],
        })
    return out


FAILED_DIR = os.path.join(APP_DIR, "failed_replies")


def save_failed_reply(raw, topic, why):
    """Keep the last 50 replies that gave no usable questions, so you can see what the model wrote."""
    try:
        os.makedirs(FAILED_DIR, exist_ok=True)
        name = time.strftime("%Y%m%d-%H%M%S") + "-" + re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")[:30] + ".txt"
        with open(os.path.join(FAILED_DIR, name), "w", encoding="utf-8") as fh:
            fh.write(f"topic: {topic}\nproblems: {json.dumps(why)}\n\n{raw or ''}")
        for old in sorted(os.listdir(FAILED_DIR))[:-50]:
            os.remove(os.path.join(FAILED_DIR, old))
        return rf.show_path(os.path.join(FAILED_DIR, name))
    except OSError:
        return None


def answer_text(q):
    return next((c["text"] for c in q["choices"] if c["letter"] == q["answer"]), "")


def gives_away(q):
    """A concept question whose stem already names the answer."""
    if q["qtype"] != "concept":
        return False
    a = rf.norm_text(answer_text(q))
    return len(a) >= 8 and f" {a} " in f" {rf.norm_text(q['stem'])} "


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------
def fact_check(base, model, qs, articles, topic, deep=True, max_tokens=8192, source_label=None):
    """The flashcards' two-pass fact-check, applied to each question's answer and learning objective:
    (1) the book pages the question was written from, (2) for anything unconfirmed, a search of every book."""
    proxies = [{"front": q["stem"], "back": f"{answer_text(q)}. Learning objective: {q['objective']}",
                "extra": q["explanation"]} for q in qs]
    rf.check_cards(base, model, proxies, articles, max_tokens=max_tokens, source_label=source_label)
    note = None
    if deep:
        try:
            rf.deep_check_cards(base, model, proxies, topic, max_tokens=max_tokens, exclude=rf.article_pages(articles))
        except Exception as ex:
            note = f"Library search failed ({str(ex).splitlines()[0][:120]})."
    for q, p in zip(qs, proxies):
        q["check"] = p.get("check") or {"verdict": "unchecked", "note": "No verdict.", "sources": []}
    return note


def blind_solve(base, model, qs, max_tokens=8192):
    """Answer-key check: the model answers each question without seeing the key. A different answer marks
    the question 'disputed' (ambiguous question, two defensible answers, or a wrong key)."""
    blocks = []
    for i, q in enumerate(qs, 1):
        blocks.append(f"Question {i}:\n{q['stem']}\n" + "\n".join(f"{c['letter']}. {c['text']}" for c in q["choices"]))
    raw = rf.chat(base, model, [
        {"role": "system", "content": f"You are an expert in {rf.subject()} taking a certification exam. Output ONLY valid JSON."},
        {"role": "user", "content": "\n".join([
            "Answer each question with the single best answer.", "", "\n\n".join(blocks), "",
            'Return ONLY a JSON array, e.g. [{"q": 1, "answer": "C", "reason": "one sentence"}]'])},
    ], temperature=0.0, max_tokens=max_tokens)
    got = {}
    for r in rf._json_array(raw):
        try:
            got[int(r.get("q") or r.get("question"))] = r
        except Exception:
            pass
    for i, q in enumerate(qs, 1):
        r = got.get(i) or {}
        ans = str(r.get("answer") or "").strip()
        letters = [c["letter"] for c in q["choices"]]
        m = re.match(r"^\s*\(?([A-E])(?:[\).:\s]|$)", ans, re.I)
        pick = m.group(1).upper() if m else ""
        if pick not in letters and ans:
            h = rf.norm_text(_strip_letter(ans))
            pick = next((c["letter"] for c in q["choices"] if rf.norm_text(c["text"]) == h), "")
        if pick not in letters:
            q["key_check"] = {"verdict": "unchecked", "note": "The re-solve gave no usable answer."}
        elif pick == q["answer"]:
            q["key_check"] = {"verdict": "agrees", "pick": pick}
        else:
            txt = next(c["text"] for c in q["choices"] if c["letter"] == pick)
            reason = str(r.get("reason") or "").strip()
            q["key_check"] = {"verdict": "disputed", "pick": pick,
                              "note": f"answering without the key, the model chose {pick} ({txt})" + (f": {reason}" if reason else ".")}


# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------
def generate_questions(req):
    base = req.get("base_url") or rf.detect_llm()
    if not base:
        raise RuntimeError("No LLM reachable. Check the LLM address in Settings.")
    model = req.get("model")
    max_tokens = int(req.get("max_tokens") or 8192)
    topic = req.get("topic") or rf.subject()
    count = max(1, min(int(req.get("count") or 4), 8))
    level = rf.difficulty_level(req.get("difficulty"))
    level_name, audience, _ = rf.difficulty(level)
    types = [t for t in (req.get("qtypes") or []) if t in QTYPE_KEYS] or list(QTYPE_KEYS)
    try:
        offset = int(req.get("type_offset"))
    except (TypeError, ValueError):
        offset = random.randrange(len(types))
    plan = [types[(offset + i) % len(types)] for i in range(count)]
    avoid = [a for a in req.get("avoid", []) if a][-30:]
    use_books = req.get("use_books", req.get("use_web", True))
    g, web_note = rf.book_grounding(req, topic, "questions")
    context = g["context"] if g else ""
    articles = g["articles"] if g else []
    subj = rf.subject()

    user = [
        f"Write {count} single-best-answer multiple-choice questions about: {rf.topic_line(topic, g)}.",
        f"Difficulty: level {level} of 10 ({level_name}). Write for {audience}.",
        f"At this level: {Q_FOCUS[level]}",
        "Question types, in this order:",
        *[f"{i}. {t}: ask for {QTYPE_INFO[t][1]} (lead-in like \"{QTYPE_INFO[t][2]}\")" for i, t in enumerate(plan, 1)],
        "",
        "Each question is like a professional certification exam question:",
        '- "stem": a realistic scenario (who, where, what is happening, with the data needed: measurements, values and '
        "units), or for basic levels a direct question. End with ONE lead-in question as the last sentence. Never name "
        "the answer in the stem, and don't give it away with a buzzword the question is meant to test. Never refer to "
        "'the text', 'the passage' or 'the chapter': the question must stand on its own.",
        '- "choices": exactly 5 options, each {"text": "...", "correct": true or false, "why": "..."}. Exactly one is correct. '
        "Option texts are short (1-8 words) and all the same kind of thing (all values, all methods, all terms...). Every "
        'wrong option is a plausible consideration. No "all/none of the above", no "EXCEPT" questions.',
        '- "why": for each wrong option, 1-2 sentences on why it is wrong here (what would point to it instead, or which '
        'mistake leads to it). Use "" for the correct option.',
        '- "explanation": two short paragraphs explaining why the correct answer is right, tied to the details in the stem '
        "(for calculations, the worked solution with units). Refer to options by name, never by letter (the options will "
        "be re-lettered). You may put 2-4 key terms in **bold**. Separate the paragraphs with \\n\\n (JSON strings cannot "
        "contain real line breaks).",
        '- "objective": the learning objective: 1-2 sentences stating the general point being tested (not about "this scenario").',
        '- "qtype": the question type given above.',
        '- "tags": 1-3 short lowercase tags.',
        "- Vary the settings, people and situations between questions.",
    ]
    if context:
        user += ["- The correct answer and the learning objective must be facts stated in the reference text below (the "
                 "scenario can be invented). If it doesn't support a question of the requested type, use another type."]
    else:
        user += ["- Only use facts you are certain of. If you are unsure of a detail, write a different question."]
    if level >= 7:
        user += ["- Each question must be genuinely hard for the audience above, but still have exactly one defensible answer."]
    if avoid:
        user.append("Do NOT write questions that test these learning objectives again:\n- " + "\n- ".join(avoid))
    if context:
        user.append(f"Reference text ({g['about']}):\n<<<\n{context}\n>>>")
    user.append('Return ONLY a JSON array, e.g. [{"qtype": "application", "stem": "A technician ... Which of the following '
                'is the most appropriate next step?", "choices": [{"text": "...", "correct": false, "why": "..."}, ...], '
                '"explanation": "...", "objective": "...", "tags": ["..."]}]')

    raw = rf.chat(base, model, [
        {"role": "system", "content": f"You are an expert in {subj} and an experienced exam author who writes high-quality, "
                                      "factually precise single-best-answer questions from textbooks. You output ONLY valid JSON."},
        {"role": "user", "content": "\n".join(user)},
    ], temperature=float(req.get("temperature", 0.7)), max_tokens=max_tokens)

    why = {}
    parsed = parse_questions(raw, why)
    seen = {rf.norm_text(a) for a in avoid} | {rf.norm_text(s) for s in req.get("avoid_stems", []) if s}
    out, leaks = [], 0
    topic_tag = "study::" + re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")
    for i, q in enumerate(parsed):
        if q["qtype"] not in QTYPE_KEYS:
            q["qtype"] = plan[min(i, len(plan) - 1)]
        k = rf.norm_text(q["stem"])
        if not k or k in seen or (q["objective"] and rf.norm_text(q["objective"]) in seen):
            continue
        if gives_away(q):
            leaks += 1
            continue
        seen.add(k)
        q.update({"id": rf.card_id(q["stem"]), "topic": topic, "level": level,
                  "source": ("LLM + " + g["source"]) if g else "LLM", "section": g["chunk"] if g else "",
                  "tags": sorted(set(q["tags"] + [topic_tag, f"difficulty::{level}", f"qtype::{q['qtype']}"]))})
        out.append(q)
    if not out and parsed:
        raise RuntimeError(f"All {len(parsed)} questions the model wrote repeated existing ones"
                           + (" or named the answer in the stem" if leaks else "") + ".")
    if not out:
        saved = save_failed_reply(raw, topic, why)
        reasons = "; ".join(f"{k} ({v})" if v > 1 else k for k, v in why.items()) or "unknown"
        raise RuntimeError(f"No usable questions in the model's reply: {reasons}." + (f" Reply saved to {saved}" if saved else ""))

    notes = [web_note] if web_note else []
    if leaks:
        notes.append(f"Left out {leaks} question{'s' if leaks != 1 else ''} whose stem named the answer.")
    if use_books and req.get("verify", True):
        if articles:
            try:
                n = fact_check(base, model, out, articles, topic, deep=req.get("deep_check", True), max_tokens=max_tokens,
                               source_label=g["source"])
                if n:
                    notes.append(n)
            except Exception as ex:
                msg = f"Fact-check failed ({str(ex).splitlines()[0][:120]}); questions are unchecked."
                notes.append(msg)
                for q in out:
                    q["check"] = {"verdict": "unchecked", "note": msg, "sources": [g["source"]]}
        else:
            for q in out:
                q["check"] = {"verdict": "unchecked", "note": "The library had no text to check against.", "sources": []}
    if req.get("blind", True):
        try:
            blind_solve(base, model, out, max_tokens=max_tokens)
        except Exception as ex:
            notes.append(f"Answer-key check failed ({str(ex).splitlines()[0][:120]}).")
    counts, keys = {}, {}
    for q in out:
        v = (q.get("check") or {}).get("verdict")
        if v:
            counts[v] = counts.get(v, 0) + 1
            if v in rf.VERDICT_TAG:
                q["tags"] = sorted(set(q["tags"] + [rf.VERDICT_TAG[v]]))
        kv = (q.get("key_check") or {}).get("verdict")
        if kv:
            keys[kv] = keys.get(kv, 0) + 1
            if kv == "disputed":
                q["tags"] = sorted(set(q["tags"] + ["key::disputed"]))
    return {"questions": out, "note": "; ".join(notes) or None, "web_error": None, "base_url": base,
            "check_counts": counts, "key_counts": keys}


# ----------------------------------------------------------------------------
# Question bank (docs/questions/*.csv)
# ----------------------------------------------------------------------------
def bank_path(p, restrict=True):
    p = (p or DEFAULT_BANK).strip()
    full = os.path.abspath(p if os.path.isabs(p) or not restrict else os.path.join(APP_DIR, p))
    if not full.lower().endswith(".csv"):
        raise ValueError("The bank file must be a .csv file.")
    if restrict and os.path.commonpath([full, APP_DIR]) != APP_DIR:
        raise ValueError("The bank file must be inside the app's folder (e.g. docs/questions/questions.csv).")
    return full


def q_to_row(q):
    r = {"id": q.get("id") or rf.card_id(q["stem"]), "topic": q.get("topic", ""), "level": str(rf.difficulty_level(q.get("level"))),
         "qtype": q.get("qtype", ""), "stem": q["stem"], "answer": q.get("answer", ""),
         "explanation": q.get("explanation", ""), "objective": q.get("objective", ""),
         "tags": " ".join(t for t in (q.get("tags") or []) if not t.startswith(("check::", "key::"))),
         "source": q.get("source", "LLM"), "created": q.get("created") or time.strftime("%Y-%m-%d")}
    for c in q.get("choices") or []:
        l = str(c.get("letter", "")).lower()
        if l and l in LETTERS.lower():
            r[f"choice_{l}"] = c.get("text", "")
            r[f"why_{l}"] = c.get("why", "")
    ck = q.get("check") or {}
    v = "" if ck.get("stale") else (ck.get("verdict") or "")
    r["check"] = v
    if v:
        ev = ck.get("evidence", "")
        r["evidence"] = ev + (" | " + ck["note"] if v == "contradicted" and ck.get("note") else "")
        ref = ck.get("source_ref") or {}
        if v in ("supported", "contradicted") or ck.get("closest"):
            r["check_source"], r["check_url"] = ref.get("label", ""), rf.bank_url(ref)
    r["section"] = q.get("section", "")
    kc = q.get("key_check") or {}
    if not kc.get("stale") and kc.get("verdict"):
        r["key_check"], r["key_pick"] = kc["verdict"], kc.get("pick", "")
        r["key_note"] = kc.get("note", "") if kc["verdict"] == "disputed" else ""
    tags = r["tags"].split()
    if v in rf.VERDICT_TAG:
        tags.append(rf.VERDICT_TAG[v])
    if r.get("key_check") == "disputed":
        tags.append("key::disputed")
    r["tags"] = " ".join(sorted(set(tags)))
    return r


BANK_FILE_LOCK = threading.RLock()


def load_bank(path):
    with BANK_FILE_LOCK:
        if not os.path.exists(path):
            return []
        with open(path, newline="", encoding="utf-8") as fh:
            rows = [dict(r) for r in csv.DictReader(fh)]
    for r in rows:
        r["level"] = str(rf.bank_level(r.get("level")))
    return rows


def save_bank(path, rows):
    with BANK_FILE_LOCK:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        rows = sorted(rows, key=lambda r: (r.get("topic", ""), int(r.get("level") or 5), r.get("qtype", "")))
        tmp = path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=BANK_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, path)
        rf.write_manifest(path)


def rows_csv(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=BANK_FIELDS, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode("utf-8")


def bank_summary(path):
    rows = load_bank(path)
    stats, qtypes, checks, keys = {}, {}, {}, {}
    for r in rows:
        stats.setdefault(r.get("topic", ""), {}).setdefault(r["level"], 0)
        stats[r["topic"]][r["level"]] += 1
        qtypes[r.get("qtype") or "?"] = qtypes.get(r.get("qtype") or "?", 0) + 1
        v = r.get("check") or "unchecked"
        checks[v] = checks.get(v, 0) + 1
        k = r.get("key_check") or "unchecked"
        keys[k] = keys.get(k, 0) + 1
    return {"path": rf.show_path(path), "exists": os.path.exists(path), "total": len(rows), "stats": stats,
            "levels": sorted({int(r["level"]) for r in rows}), "qtypes": qtypes, "checks": checks, "keys": keys}


def add_to_bank(path, questions):
    with BANK_FILE_LOCK:
        job = BATCH["job"]
        if job and job.running and os.path.abspath(job.o["out"]) == os.path.abspath(path):
            raise RuntimeError("A bank build is writing to this file right now. Try again when it has finished.")
        rows = load_bank(path)
        seen = {rf.norm_text(r["stem"]) for r in rows}
        folder = os.path.dirname(os.path.abspath(path))
        idx = (study_dedupe.folder_index(folder, "questions", skip_path=path) if os.path.basename(folder) == "questions"
               else study_dedupe.DupIndex("questions"))
        for r in rows:
            idx.add(r)
        added = near = 0
        for q in questions:
            if not q.get("stem") or rf.norm_text(q["stem"]) in seen:
                continue
            if idx.find(q):
                near += 1
                continue
            seen.add(rf.norm_text(q["stem"]))
            idx.add(q)
            rows.append(q_to_row(q))
            added += 1
        if added:
            save_bank(path, rows)
        return {"added": added, "skipped": len(questions) - added, "near_duplicates": near, "total": len(rows),
                "path": rf.show_path(path)}


class QuestionBankBuild(rf.BankBuild):
    """Tops every (topic, level) pair up to `count` questions, rotating through the chosen question types.
    Saves after every LLM batch, so it can be stopped and resumed at any time."""

    def __init__(self, opts, echo=False):
        super().__init__(opts, echo)
        self.keys = {}

    def status(self, since=0):
        s = super().status(since)
        s["keys"] = self.keys
        return s

    def _run(self):
        o, stop = self.o, self.stop_event
        base = rf.detect_llm(o.get("base_url"))
        if not base:
            raise RuntimeError("Could not reach an LLM. Start it, or set its address in Settings / with --llm.")
        model = o.get("model") or (rf.list_models(base) or [None])[0]
        self.say(f"LLM: {base}   model: {model or '(server default)'}   thinking: {'on' if llm.THINKING else 'off'}")
        self.say("Question types: " + ", ".join(QTYPE_INFO[t][0] for t in o["qtypes"]))
        rf.say_library(self.say, o["use_books"], o, "questions")
        self.say("Answer-key check: " + (("on" + (", disputed questions left out" if o.get("drop_disputed", True) else ""))
                                         if o.get("blind", True) else "off"))
        path = o["out"]
        with BANK_FILE_LOCK:
            rows = load_bank(path)
        seen = {rf.norm_text(r["stem"]) for r in rows}
        self.bank_total = len(rows)
        self.say(f"Bank: {rf.show_path(path)} ({len(rows)} existing questions)")
        dup_idx = None
        if o.get("dedupe", True):   # near-duplicates of anything in the bank folder (all topics), see study_dedupe.py
            folder = os.path.dirname(os.path.abspath(path))
            dup_idx = (study_dedupe.folder_index(folder, "questions", skip_path=path) if os.path.basename(folder) == "questions"
                       else study_dedupe.DupIndex("questions"))
            for r in rows:
                dup_idx.add(r)
            self.say(f"Duplicate check: on (similarity >= {dup_idx.threshold:.2f}, against {len(dup_idx.items)} questions)")
        self.dups = 0
        jobs = []
        for name, cat in o["topics"]:
            for lvl in o["levels"]:
                have = sum(1 for r in rows if r["topic"] == name and r["level"] == str(lvl))
                if have < o["count"]:
                    jobs.append((name, cat, lvl, have))
        self.pairs_total, self.needed = len(jobs), sum(o["count"] - h for *_, h in jobs)
        if not jobs:
            self.say(f"Nothing to do: every selected topic/level already has {o['count']} questions.", "ok")
            return
        self.say(f"Levels: {', '.join(rf.level_label(l) for l in o['levels'])}")
        self.say(f"{len(jobs)} topic/level pairs need {self.needed} more questions.")
        notes_seen, type_offset = set(), random.randrange(len(o["qtypes"]))
        try:
            for ji, (name, cat, lvl, have) in enumerate(jobs, 1):
                if stop.is_set():
                    break
                self.current = {"topic": name, "level": lvl, "label": rf.level_label(lvl), "index": ji}
                stalls = 0
                while have < o["count"] and stalls < 3 and not stop.is_set():
                    n = min(o["batch"], o["count"] - have)
                    topic_rows = [r for r in rows if r["topic"] == name]
                    res = None
                    for attempt in range(o.get("retries", 2) + 1):
                        if stop.is_set():
                            break
                        try:
                            res = generate_questions({
                                "base_url": base, "model": model, "topic": name, "category": cat, "count": n,
                                "difficulty": lvl, "qtypes": o["qtypes"], "type_offset": type_offset,
                                "use_books": o["use_books"], "books": o.get("books") or None,
                                "verify": o.get("verify", True), "deep_check": o.get("deep_check", True),
                                "blind": o.get("blind", True), "temperature": o.get("temperature", 0.7),
                                "avoid": study_dedupe.avoid_sample([r["objective"] for r in topic_rows if r.get("objective")], 30),
                                "avoid_stems": [r["stem"] for r in topic_rows],
                                "max_tokens": o.get("max_tokens", 8192)})
                            break
                        except Exception as ex:
                            self.say(f"  {name} [L{lvl}] attempt {attempt + 1} failed: {str(ex).splitlines()[0][:160]}", "warn")
                    type_offset += n
                    if not res:
                        stalls += 1
                        continue
                    new, dropped, counts, kcounts, dups = 0, 0, {}, {}, 0
                    for q in res["questions"]:
                        if have + new >= o["count"]:
                            break
                        k = rf.norm_text(q["stem"])
                        if k in seen:
                            dups += 1
                            continue
                        seen.add(k)
                        if dup_idx is not None and dup_idx.find(q):
                            dups += 1
                            continue
                        v = (q.get("check") or {}).get("verdict")
                        kv = (q.get("key_check") or {}).get("verdict")
                        if v:
                            counts[v] = counts.get(v, 0) + 1
                            self.checks[v] = self.checks.get(v, 0) + 1
                        if kv:
                            kcounts[kv] = kcounts.get(kv, 0) + 1
                            self.keys[kv] = self.keys.get(kv, 0) + 1
                        if (v == "contradicted" and o.get("drop_contradicted", True)) or \
                           (kv == "disputed" and o.get("drop_disputed", True)):
                            dropped += 1
                            continue
                        q["created"] = time.strftime("%Y-%m-%d")
                        if dup_idx is not None:
                            dup_idx.add(q)
                        rows.append(q_to_row(q))
                        new += 1
                    have += new
                    self.added += new
                    self.dropped += dropped
                    stalls = stalls + 1 if new == 0 else 0
                    with BANK_FILE_LOCK:
                        save_bank(path, rows)
                    self.bank_total = len(rows)
                    parts = []
                    if counts:
                        parts.append(f"check: {counts.get('supported', 0)} supported, {counts.get('not_in_source', 0)} not in source, "
                                     f"{counts.get('contradicted', 0)} contradicted")
                    if kcounts:
                        parts.append(f"key: {kcounts.get('agrees', 0)} agree, {kcounts.get('disputed', 0)} disputed")
                    self.dups += dups
                    if dups:
                        parts.append(f"{dups} duplicate{'s' if dups != 1 else ''} skipped")
                    self.say(f"[{ji}/{len(jobs)}] {name} [L{lvl}] +{new} -> {have}/{o['count']}"
                             + (("   " + "; ".join(parts)) if parts else "") + (f" ({dropped} left out)" if dropped else ""), "ok")
                    if res.get("note") and res["note"] not in notes_seen:
                        notes_seen.add(res["note"])
                        self.say("  note: " + res["note"], "warn")
                if stalls >= 3 and have < o["count"] and not stop.is_set():
                    self.say(f"  Moving on from {name} [L{lvl}] at {have}/{o['count']}: the last 3 batches added nothing new "
                             "(the model kept repeating existing questions, or its replies were unusable).", "warn")
                self.pairs_done = ji
        except KeyboardInterrupt:
            stop.set()
        with BANK_FILE_LOCK:
            save_bank(path, rows)
        self.bank_total = len(rows)
        self.say(("Stopped. " if stop.is_set() else "Done. ")
                 + f"Added {self.added} questions; the bank now has {len(rows)} ({rf.show_path(path)})."
                 + (f" Left out {self.dropped} contradicted or disputed questions." if self.dropped else "")
                 + (f" Skipped {self.dups} duplicates." if self.dups else ""), "ok")


BATCH = {"job": None}
BATCH_LOCK = threading.Lock()


def _clamp(v, lo, hi, default):
    try:
        return max(lo, min(hi, int(v)))
    except (TypeError, ValueError):
        return default


def start_batch(req):
    topics = rf.parse_topics(req.get("topics"))
    raw = req.get("levels") or []
    levels = rf.parse_levels(",".join(str(x) for x in raw) if isinstance(raw, list) else raw)
    qtypes = [t for t in req.get("qtypes") or [] if t in QTYPE_KEYS]
    if not topics:
        raise ValueError("Pick at least one topic.")
    if not levels:
        raise ValueError("Pick at least one level.")
    if not qtypes:
        raise ValueError("Pick at least one question type.")
    opts = {
        "topics": topics, "levels": levels, "qtypes": qtypes,
        "count": _clamp(req.get("count"), 1, 1000, 12), "batch": _clamp(req.get("batch"), 1, 8, 4),
        "use_books": bool(req.get("use_books", req.get("use_web", True))), "books": req.get("books") or None,
        "out": bank_path(req.get("out")),
        "verify": bool(req.get("verify", True)), "drop_contradicted": bool(req.get("drop_contradicted", True)),
        "deep_check": bool(req.get("deep_check", True)), "blind": bool(req.get("blind", True)),
        "drop_disputed": bool(req.get("drop_disputed", True)), "dedupe": bool(req.get("dedupe", True)),
        "base_url": rf.normalize_base(req.get("base_url")) or None, "model": req.get("model") or None,
        "temperature": float(req.get("temperature") or 0.7), "max_tokens": 8192, "retries": 2,
    }
    with BATCH_LOCK:
        job = BATCH["job"]
        if job and job.running:
            raise RuntimeError("A bank build is already running.")
        job = QuestionBankBuild(opts)
        BATCH["job"] = job
        threading.Thread(target=job.run, name="qbank-build", daemon=True).start()
    return {"ok": True}


def bank_cli(argv):
    ap = argparse.ArgumentParser(
        prog="study_questions.py bank",
        description="Build or top up the question bank (docs/questions/questions.csv) for the GitHub Pages site. "
                    "Safe to stop with Ctrl+C and re-run: it only adds what's missing.")
    ap.add_argument("--out", default=os.path.join(APP_DIR, "docs", "questions", "questions.csv"),
                    help="CSV to write/extend (default docs/questions/questions.csv; the site reads every .csv in docs/questions/)")
    ap.add_argument("--count", type=int, default=12, help="target questions per topic per level (default 12)")
    ap.add_argument("--levels", default="3-6", help="difficulty levels 1-10: a range (3-8) or a list (3,5,6); default 3-6")
    ap.add_argument("--topics", help="only categories whose name or id contains one of these (comma list; default: all)")
    ap.add_argument("--custom", action="append", help="extra topic, written from pages found by searching the library (repeatable)")
    ap.add_argument("--types", default=",".join(QTYPE_KEYS),
                    help="question types (comma list) from: " + ", ".join(QTYPE_KEYS) + " (default: all)")
    ap.add_argument("--batch", type=int, default=4, help="questions requested per LLM call (default 4, max 8)")
    ap.add_argument("--llm", help="LLM base URL (default: auto-detect localhost:18982)")
    ap.add_argument("--model", help="model name (default: first model the server lists)")
    ap.add_argument("--think", action="store_true", help="allow the model's thinking mode (off by default)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=8192, help="reply length limit per LLM call (default 8192)")
    ap.add_argument("--no-books", "--no-web", dest="no_books", action="store_true",
                    help="write from the model's own knowledge instead of the books (also skips the fact-check)")
    ap.add_argument("--no-check", action="store_true", help="don't fact-check questions against the book pages")
    ap.add_argument("--no-extra-lookups", action="store_true", help="skip the second look (a search of the rest of the library)")
    ap.add_argument("--keep-contradicted", action="store_true", help="keep questions the fact-check says a source contradicts")
    ap.add_argument("--no-key-check", action="store_true", help="don't re-solve questions blind to check the answer key")
    ap.add_argument("--keep-disputed", action="store_true", help="keep questions whose blind re-solve picked another answer")
    ap.add_argument("--no-dedupe", action="store_true", help="don't skip near-duplicates of questions already in the bank folder")
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args(argv)
    rf.migrate_legacy_bank(LEGACY_BANK, DEFAULT_BANK)
    rf.refresh_manifests()

    llm.THINKING = args.think
    try:
        levels = rf.parse_levels(args.levels)
    except ValueError as ex:
        sys.exit(str(ex))
    qtypes = [t.strip().lower() for t in args.types.split(",") if t.strip()]
    bad = [t for t in qtypes if t not in QTYPE_KEYS]
    if bad or not qtypes:
        sys.exit(f"Unknown question type(s) {', '.join(bad)}. Choose from: {', '.join(QTYPE_KEYS)}")
    topics = rf.cli_topics(args.topics, args.custom)
    job = QuestionBankBuild({
        "topics": topics, "levels": levels, "qtypes": qtypes, "count": args.count, "batch": max(1, min(8, args.batch)),
        "use_books": not args.no_books, "out": bank_path(args.out, restrict=False),
        "verify": not args.no_check, "drop_contradicted": not args.keep_contradicted,
        "deep_check": not args.no_extra_lookups, "blind": not args.no_key_check, "drop_disputed": not args.keep_disputed,
        "dedupe": not args.no_dedupe,
        "base_url": rf.normalize_base(args.llm) if args.llm else None, "model": args.model,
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
STATIC = {"/qcard.js": ("docs/qcard.js", "text/javascript; charset=utf-8"),
          "/qcard.css": ("docs/qcard.css", "text/css; charset=utf-8")}


class Handler(BaseHTTPRequestHandler):
    server_version = "StudyQuestions/1.0"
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

    _send_pdf = rf.Handler._send_pdf   # pdf/<book>#page=N links in the evidence
    _library_get = rf.Handler._library_get
    _library_post = rf.Handler._library_post

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        route, query = url.path, urllib.parse.parse_qs(url.query)
        if route in ("/", "/index.html"):
            return self._send(200, INDEX_HTML, "text/html; charset=utf-8")
        if self._library_get(route, query):
            return
        if route in STATIC:
            rel, ctype = STATIC[route]
            try:
                with open(os.path.join(APP_DIR, rel), "rb") as fh:
                    return self._send(200, fh.read(), ctype)
            except OSError:
                return self._send(404, f"{rel} is missing next to study_questions.py", "text/plain")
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
            base = rf.detect_llm(self.default_llm)
            return self._send(200, {
                "llm_base": base or (self.default_llm or rf.LLM_CANDIDATES[0]), "llm_ok": bool(base),
                "models": rf.list_models(base) if base else [],
                "topics": rf.topic_list("questions"),
                "books": rf.book_list(),
                "qtypes": [{"key": k, "label": l} for k, l, *_ in QTYPES],
                "difficulty": [{"level": k, "name": v[0], "audience": rf.difficulty(k)[1]} for k, v in rf.DIFFICULTY_SCALE.items()],
                "library": LIB.stats(), "library_help": rf.NO_LIBRARY_HELP,
                "default_difficulty": rf.DEFAULT_DIFFICULTY, "bank_default_levels": BANK_DEFAULT_LEVELS,
                "default_bank": DEFAULT_BANK,
            })
        self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            if self._library_post():
                return
            req = self._body()
            if self.path == "/api/connect":
                base = rf.normalize_base(req.get("base_url"))
                ok = rf.ping(base)
                return self._send(200, {"llm_base": base, "llm_ok": ok, "models": rf.list_models(base) if ok else []})
            if self.path == "/api/generate":
                res = generate_questions(req)
                rf.mark_duplicates(res["questions"], "questions")
                return self._send(200, res)
            if self.path == "/api/batch/start":
                try:
                    return self._send(200, start_batch(req))
                except (ValueError, RuntimeError) as ex:
                    return self._send(409, {"error": str(ex)})
            if self.path == "/api/batch/stop":
                if BATCH["job"]:
                    BATCH["job"].stop()
                return self._send(200, {"ok": True})
            if self.path == "/api/bank/add":
                try:
                    return self._send(200, add_to_bank(bank_path(req.get("out")), req.get("questions") or []))
                except (ValueError, RuntimeError) as ex:
                    return self._send(409, {"error": str(ex)})
            if self.path == "/api/export_csv":
                rows = [q_to_row(q) for q in req.get("questions") or [] if q.get("stem")]
                return self._send(200, rows_csv(rows), "text/csv; charset=utf-8",
                                  {"Content-Disposition": 'attachment; filename="questions.csv"'})
            if self.path == "/api/export_anki":
                cards = []
                for q in req.get("questions") or []:
                    if not q.get("stem"):
                        continue
                    choices = "\n".join(f"{c.get('letter', '')}. {c.get('text', '')}" for c in (q.get("choices") or []))
                    ans_txt = answer_text(q)
                    front = f"{q['stem']}\n\n{choices}" if choices else q["stem"]
                    back = f"{q.get('answer', '')}. {ans_txt}".strip()
                    if q.get("explanation"):
                        back += "\n\n" + q["explanation"]
                    cards.append({
                        "front": front, "back": back, "extra": q.get("objective", ""),
                        "source": q.get("source", ""), "tags": q.get("tags") or [],
                    })
                deck = (req.get("deck") or (rf.deck_name() + " (Questions)")).strip()
                fmt = req.get("format") or ("apkg" if rf.genanki is not None else "txt")
                safe = re.sub(r"[^A-Za-z0-9_-]+", "_", deck) or "questions"
                if fmt == "apkg" and rf.genanki is not None:
                    data, ext, ctype = rf.export_apkg(cards, deck), "apkg", "application/octet-stream"
                else:
                    data, ext, ctype = rf.export_txt(cards, deck), "txt", "text/plain; charset=utf-8"
                return self._send(200, data, ctype, {
                    "Content-Disposition": f'attachment; filename="{safe}.{ext}"',
                    "X-Filename": f"{safe}.{ext}",
                })
            self._send(404, {"error": "not found"})
        except Exception as ex:
            self._send(500, {"error": str(ex)})


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Study Questions</title>
<link rel="stylesheet" href="/qcard.css">
<style>
:root{
  --bg:#f5f6f8; --panel:#fff; --ink:#1d2330; --muted:#6b7280; --line:#e3e6eb;
  --accent:#2b6cb0; --accent-ink:#fff; --ok:#1f8a4c; --ok-bg:#e7f6ed; --bad:#c0392b; --bad-bg:#fbeaea;
  --chip:#eef2f7; --shadow:0 1px 2px rgba(0,0,0,.05),0 4px 14px rgba(0,0,0,.04);
}
@media (prefers-color-scheme: dark){
  :root{--bg:#14171c;--panel:#1d2128;--ink:#e7eaf0;--muted:#9aa3b2;--line:#2c323c;
  --accent:#5b9ee6;--accent-ink:#0b1220;--ok:#4cc184;--ok-bg:#16301f;--bad:#ef6f61;--bad-bg:#3a1c1a;--chip:#262c35;--shadow:none}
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
input,select,textarea{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:7px 10px;min-width:0}
input:focus,select:focus,textarea:focus,button:focus-visible{outline:2px solid var(--accent);outline-offset:1px}
.layout{display:grid;grid-template-columns:330px minmax(0,1fr);gap:18px;padding:18px 20px;max-width:1400px;margin:0 auto}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px;box-shadow:var(--shadow)}
aside .panel{position:sticky;top:76px;max-height:calc(100vh - 170px);overflow:auto}
h2{font-size:14px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:0 0 10px}
label.f{display:block;font-size:13px;color:var(--muted);margin:12px 0 4px}
label.ck{display:flex;gap:8px;align-items:center;color:var(--ink)}
.subopt{margin:4px 0 0 24px !important}.subopt2{margin:4px 0 0 48px !important}
.diffnum{color:var(--ink);font-variant-numeric:tabular-nums}.diffnum.hard b{color:var(--bad)}
.chips{display:flex;flex-wrap:wrap;gap:6px;max-height:240px;overflow:auto;padding:2px}
.chip{font-size:13px;padding:5px 10px;border-radius:99px;background:var(--chip);border:1px solid transparent;cursor:pointer;user-select:none}
.chip.on{background:var(--accent);color:var(--accent-ink)}
.row{display:flex;gap:8px;align-items:center}
.row > *{flex:1}
.small{font-size:12px;color:var(--muted)}
.linkbtn{background:none;border:none;padding:0;color:var(--accent);cursor:pointer;font-size:12px}
.progress{height:6px;background:var(--chip);border-radius:99px;overflow:hidden;margin-top:10px;display:none}
.progress > div{height:100%;width:0;background:var(--accent);transition:width .3s}
#status{margin-top:8px;white-space:pre-wrap}
.toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin-bottom:12px;max-width:920px}
.tabs{display:flex;background:var(--chip);border-radius:9px;padding:3px;flex-wrap:wrap}
.tabs button{border:none;background:none;padding:5px 11px;border-radius:7px;font-size:13px}
.tabs button.on{background:var(--panel);box-shadow:var(--shadow);font-weight:600}
.views button{font-size:14px;padding:6px 14px}
.empty{text-align:center;color:var(--muted);padding:60px 20px;border:2px dashed var(--line);border-radius:12px;max-width:920px}
.bar{position:fixed;left:0;right:0;bottom:0;background:var(--panel);border-top:1px solid var(--line);padding:12px 20px;display:flex;gap:10px;align-items:center;z-index:10;box-shadow:0 -4px 16px rgba(0,0,0,.06);flex-wrap:wrap}
.bar .count{font-weight:650}
.bar input{width:200px}
dialog{border:1px solid var(--line);border-radius:12px;background:var(--panel);color:var(--ink);max-width:520px;width:92%}
dialog::backdrop{background:rgba(0,0,0,.35)}
kbd{font-size:11px;border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 4px;background:var(--chip)}
.toast{position:fixed;bottom:84px;left:50%;transform:translateX(-50%);background:var(--ink);color:var(--bg);padding:9px 16px;border-radius:8px;font-size:14px;opacity:0;transition:opacity .2s;pointer-events:none;z-index:20;max-width:90vw}
.toast.show{opacity:1}
.banner{display:flex;gap:12px;align-items:flex-start;max-width:1400px;margin:14px auto 0;padding:12px 16px;border:1.5px solid var(--bad);border-radius:10px;background:var(--panel);box-shadow:var(--shadow)}
.banner b{color:var(--bad)}.banner button{margin-left:auto;flex:none}
@media (max-width:1440px){.banner{margin:14px 20px 0}}
[hidden]{display:none !important}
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
.range2 .ticks{position:absolute;left:0;right:0;top:27px;height:16px;font-size:11px;color:var(--muted);pointer-events:none}
.range2 .ticks span{position:absolute;transform:translateX(-50%);font-variant-numeric:tabular-nums}
.range2 .ticks span.in{color:var(--ink);font-weight:650}
.range2 .ticks span.in.hard{color:var(--bad)}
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
.log{font:12px/1.55 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--chip);border-radius:8px;padding:10px 12px;height:280px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}
.log .t{color:var(--muted);margin-right:8px}.log .ok{color:var(--ok)}.log .warn{color:#b7791f}.log .error{color:var(--bad);font-weight:600}
table.bt{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
.bt th,.bt td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
.bt th{color:var(--muted);font-weight:600;font-size:12px}
.bt th:first-child,.bt td:first-child{text-align:left;white-space:normal}
.bt .full{color:var(--ok);font-weight:600}.bt .part{color:#b7791f}.bt .none{color:var(--muted)}
.bt tfoot td{font-weight:650;border-bottom:none}
@media (max-width:1180px){.keys{display:none}}
@media (max-width:860px){.layout{grid-template-columns:1fr;padding:16px}aside .panel{position:static;max-height:none}}
@media (max-width:600px){header{padding:10px 16px;gap:10px}body{padding-bottom:170px}
  .bar{display:grid;grid-template-columns:1fr 1fr;padding:10px 16px;gap:8px}.bar .spacer,.bar label{display:none}
  .bar .count,.bar input{grid-column:1/-1}.bar input{width:auto}.toast{bottom:190px}.stats4{grid-template-columns:repeat(2,1fr)}}
</style>
</head>
<body>
<header>
  <h1>📚 Study Questions</h1>
  <div class="tabs views" id="views" role="tablist">
    <button data-v="review" class="on" role="tab">Review</button>
    <button data-v="batch" role="tab" title="Pre-generate a question bank for the GitHub Pages site">Batch → bank<span id="batchDot"></span></button>
  </div>
  <span class="pill"><span class="dot" id="llmDot"></span><span id="llmText">Connecting…</span></span>
  <select id="model" title="Model"></select>
  <div class="spacer"></div>
  <span class="small keys" title="J/K move · Space open · 1-5 choose · Enter submit · A accept · R reject · E edit">Keys: <kbd>J</kbd>/<kbd>K</kbd> <kbd>Space</kbd> <kbd>1</kbd>–<kbd>5</kbd> <kbd>Enter</kbd> · <kbd>A</kbd> accept · <kbd>R</kbd> reject · <kbd>E</kbd> edit</span>
  <button id="booksBtn" title="Add PDF books and build the library catalog">📚 Books<span id="libDot"></span></button>
  <button id="settingsBtn">⚙ Settings</button>
</header>

<div class="banner" id="banner" role="alert" hidden><div id="bannerText"></div><button class="primary" id="bannerBooks" style="margin-left:auto;flex:none">📚 Add &amp; catalog books</button><button id="bannerClose" style="margin-left:0;flex:none" aria-label="Dismiss">✕</button></div>

<div class="layout" id="reviewView">
  <aside>
    <div class="panel">
      <h2>Generate</h2>
      <div class="row" style="justify-content:space-between">
        <span class="small" id="topicCount"></span>
        <span style="flex:0;white-space:nowrap"><button class="linkbtn" id="allTopics">all</button> · <button class="linkbtn" id="noTopics">none</button></span>
      </div>
      <div class="chips" id="topics" style="margin-top:6px"></div>
      <div class="small" id="libInfo" style="margin-top:8px"></div>
      <div id="bookFilterWrap" hidden>
        <label class="f" for="bookFilter">Book filter</label>
        <select id="bookFilter" style="width:100%"><option value="">All books</option></select>
      </div>
      <label class="f" for="custom">Custom topic (optional, searched for in the books)</label>
      <input id="custom" placeholder="e.g. a specific concept, method or rule" style="width:100%">
      <div class="row" style="justify-content:space-between;margin-top:12px">
        <span class="small" id="typeCount"></span>
        <span style="flex:0;white-space:nowrap"><button class="linkbtn" id="allTypes">all</button> · <button class="linkbtn" id="noTypes">none</button></span>
      </div>
      <div class="chips" id="types" style="margin-top:6px"></div>
      <label class="f" for="count">Questions per topic</label>
      <input id="count" type="number" min="1" max="20" value="4" style="width:100%">
      <label class="f" style="display:flex;justify-content:space-between;align-items:baseline;gap:8px">
        <span style="white-space:nowrap">Difficulty</span><span class="diffnum" id="diffVal"></span>
      </label>
      <div id="diffRange"></div>
      <div class="small" id="diffDesc" style="min-height:2.9em"></div>
      <label class="f ck"><input type="checkbox" id="useWeb" checked> Write questions from the books</label>
      <label class="f ck subopt" title="A second LLM pass compares each question's answer and learning objective with the pages it was written from"><input type="checkbox" id="verify" checked> Fact-check each answer against its pages</label>
      <label class="f ck subopt2" title="For questions their own pages don't confirm: search every book for the specific fact, then check again"><input type="checkbox" id="deepCheck" checked> Search the other books for unconfirmed ones</label>
      <label class="f ck" title="The model answers each question without seeing the key. A different answer means the question may be ambiguous or the key wrong."><input type="checkbox" id="blind" checked> Check the answer key (re-solve blind)</label>
      <label class="f ck"><input type="checkbox" id="autoReject" checked> Move contradicted, disputed and duplicate questions to Rejected</label>
      <div style="display:flex;gap:8px;margin-top:14px">
        <button class="primary" id="genBtn" style="flex:1">Generate questions</button>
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
      <select id="checkFilter" aria-label="Filter by check result">
        <option value="">All checks</option>
        <option value="supported">✓ Supported</option>
        <option value="not_in_source">? Not in source</option>
        <option value="contradicted">✗ Contradicted</option>
        <option value="unchecked">Not checked</option>
        <option value="disputed">⚠ Key disputed</option>
        <option value="duplicate">≈ In bank</option>
      </select>
      <input id="search" placeholder="Search questions…" style="flex:1;min-width:150px">
      <button id="expandAll" title="Open or close every question shown">Open all</button>
      <button id="acceptVisible">✓ Accept all shown</button>
      <button id="clearRejected">🗑 Delete rejected</button>
    </div>
    <div class="qlist" id="qlist"></div>
  </main>
</div>

<div class="layout" id="batchView" hidden>
  <aside>
    <div class="panel">
      <h2>Build question bank</h2>
      <div class="small">Writes many questions from the books in the background and saves them to a CSV for the website.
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
      <div class="row" style="justify-content:space-between;margin-top:12px">
        <span class="small" id="bTypeCount"></span>
        <span style="flex:0;white-space:nowrap"><button class="linkbtn" id="bAllTypes">all</button> · <button class="linkbtn" id="bNoTypes">none</button></span>
      </div>
      <div class="chips" id="bTypes" style="margin-top:6px"></div>
      <label class="f" style="display:flex;justify-content:space-between;align-items:baseline;gap:8px">
        <span style="white-space:nowrap">Difficulty range</span><span class="diffnum" id="bRangeVal"></span>
      </label>
      <div id="bRange"></div>
      <div class="small" id="bRangeDesc" style="min-height:2.9em"></div>
      <div class="row">
        <div><label class="f" for="bCount">Questions per topic per level</label><input id="bCount" type="number" min="1" max="1000" value="12" style="width:100%"></div>
        <div><label class="f" for="bBatch">Per LLM call</label><input id="bBatch" type="number" min="1" max="8" value="4" style="width:100%"></div>
      </div>
      <label class="f ck"><input type="checkbox" id="bWeb" checked> Write questions from the books</label>
      <label class="f ck subopt"><input type="checkbox" id="bVerify" checked> Fact-check each answer against its pages</label>
      <label class="f ck subopt2"><input type="checkbox" id="bDeep" checked> Search the other books for unconfirmed ones</label>
      <label class="f ck subopt"><input type="checkbox" id="bDrop" checked> Leave contradicted questions out</label>
      <label class="f ck"><input type="checkbox" id="bBlind" checked> Check the answer key (re-solve blind)</label>
      <label class="f ck subopt"><input type="checkbox" id="bDropDisputed" checked> Leave disputed questions out</label>
      <label class="f" for="bOut">Bank file (inside the app folder)</label>
      <input id="bOut" value="docs/questions/questions.csv" style="width:100%">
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
        <div><b id="sBank">–</b><span>questions in bank</span></div>
        <div><b id="sRate">–</b><span>questions / min</span></div>
        <div><b id="sEta">–</b><span>time left</span></div>
      </div>
      <div class="small" id="bNow" style="margin:10px 0 8px;min-height:1.4em"></div>
      <div class="log" id="bLog" aria-live="polite"><span class="t" id="bLogEmpty">No run yet. Pick topics, types and levels, then Start building.</span></div>
    </div>
    <div class="panel" style="margin-top:16px">
      <div class="row" style="justify-content:space-between"><h2 style="margin:0;flex:0;white-space:nowrap">Bank contents</h2><span style="flex:0;display:flex;gap:8px;align-items:center"><span class="small" id="bFile" style="text-align:right"></span><button id="bDedupe" style="padding:4px 10px;font-size:12px">Check duplicates</button></span></div>
      <div style="overflow:auto;margin-top:8px"><table class="bt" id="bTable"></table></div>
      <div class="small" id="bTypesSummary" style="margin-top:8px"></div>
      <div class="small" id="bChecks" style="margin-top:4px"></div>
    </div>
  </main>
</div>

<div class="bar" id="bar">
  <span class="count" id="selCount">0 questions accepted</span>
  <div class="spacer"></div>
  <label class="small" for="addOut">Bank</label>
  <input id="addOut" value="docs/questions/questions.csv" title="Bank file inside the app folder">
  <button class="primary" id="addBtn">＋ Add accepted to bank</button>
  <button id="ankiBtn" title="Export accepted questions to Anki">⬇ Anki</button>
  <button id="printBtn" title="Open a printable quiz sheet + answer key">🖨 Print quiz</button>
  <button id="csvBtn">⬇ Download (.csv)</button>
</div>

<dialog id="settings">
  <h2 style="margin-top:4px">Settings</h2>
  <label class="f" for="llmBase">LLM server address</label>
  <div class="row"><input id="llmBase" placeholder="http://localhost:18982"><button id="connectBtn" style="flex:0">Connect</button></div>
  <div class="small" style="margin-top:6px">Point at any OpenAI-compatible server or Ollama (e.g. <code>http://localhost:11434</code>, <code>:8080</code>, <code>:1234</code>).</div>
  <label class="f" for="temp">Temperature</label>
  <input id="temp" type="number" step="0.1" min="0" max="2" value="0.7">
  <label class="f">Danger zone</label>
  <button id="wipe" style="color:var(--bad)">Delete all questions in this tab</button>
  <div style="text-align:right;margin-top:16px"><button class="primary" id="closeSettings">Done</button></div>
</dialog>

<div class="toast" id="toast" role="status"></div>

<script src="/qcard.js"></script>
<script src="/library_ui.js"></script>
<script>
const $ = s => document.querySelector(s);
const el = QCard.el;
const LS = 'study_questions_v1';
const S = { qs: [], filter: 'pending', q: '', focus: null, editing: null, cfg: null, stop: false, view: 'review', typeOffset: 0 };

function save(){ try{ localStorage.setItem(LS, JSON.stringify({qs: S.qs, base: $('#llmBase').value, model: $('#model').value,
  diffLo: S.diff ? S.diff.get()[0] : undefined, diffHi: S.diff ? S.diff.get()[1] : undefined, count: $('#count').value,
  topics: [...document.querySelectorAll('#topics .chip.on')].map(c => c.dataset.name),
  types: [...document.querySelectorAll('#types .chip.on')].map(c => c.dataset.key), addOut: $('#addOut').value,
  temp: $('#temp').value})) }catch(e){} }
function load(){ try{ return JSON.parse(localStorage.getItem(LS) || '{}') }catch(e){ return {} } }
function toast(msg){ const t = $('#toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('show'), 2600) }
function showBanner(msg){
  const t = $('#bannerText'); t.textContent = '';
  t.append(el('b', '', 'No book library yet. '), msg);
  $('#banner').hidden = false;
}
function showLibrary(cfg){
  const L = cfg.library || {};
  if(!L.exists || !L.categories){ showBanner(L.exists ? 'The library has no categories yet: run python catalog_books.py to finish cataloguing.' : cfg.library_help); return }
  $('#libInfo').textContent = `Library: ${L.subject || 'books'} · ${L.books} book${L.books === 1 ? '' : 's'} · ${L.chunks} chunks · ${L.categories} categories`;
}
function topicTitle(t){ return (t.description ? t.description + '\n' : '') + `${t.chunks} chunk${t.chunks === 1 ? '' : 's'} of book text; ${t.used} used so far for questions.` }
async function api(path, body){
  const r = await fetch(path, body ? {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)} : {});
  if(!r.ok){ let m = 'HTTP ' + r.status; try{ m = (await r.json()).error || m }catch(e){} throw new Error(m) }
  return r;
}
function setLLM(base, ok, models, prefer){
  $('#llmBase').value = base || '';
  $('#llmDot').classList.toggle('ok', !!ok);
  $('#llmText').textContent = ok ? base.replace(/^https?:\/\//, '') : 'LLM not reachable — open Settings';
  const sel = $('#model'); sel.innerHTML = '';
  (models.length ? models : ['(default model)']).forEach(m => { const o = document.createElement('option'); o.value = models.length ? m : ''; o.textContent = m; sel.appendChild(o) });
  if(prefer && models.includes(prefer)) sel.value = prefer;
}
function chip(text, on, onToggle){
  const c = el('span', 'chip' + (on ? ' on' : ''), text); c.tabIndex = 0;
  c.setAttribute('role', 'checkbox'); c.setAttribute('aria-checked', !!on);
  const tog = () => { c.classList.toggle('on'); c.setAttribute('aria-checked', c.classList.contains('on')); onToggle() };
  c.onclick = tog; c.onkeydown = e => { if(e.key === ' ' || e.key === 'Enter'){ e.preventDefault(); tog() } };
  return c;
}
function setAll(box, on, after){ document.querySelectorAll(box + ' .chip').forEach(c => { c.classList.toggle('on', on); c.setAttribute('aria-checked', on) }); after() }
const levelName = n => ((S.cfg && S.cfg.difficulty || []).find(d => d.level === +n) || {}).name || '';

// Two-handle range slider (difficulty min..max), same as the flashcard app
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
function rangeLabel(target, l, h){
  target.textContent = '';
  target.append(el('b', '', l === h ? `${l}` : `${l}–${h}`), '/10 · ' + (l === h ? levelName(l) : `${levelName(l)} → ${levelName(h)}`));
  target.classList.toggle('hard', h >= 7);
}
function showDifficulty(){
  const [l, h] = S.diff.get(), n = h - l + 1, per = Math.max(1, Math.min(20, +$('#count').value || 4));
  rangeLabel($('#diffVal'), l, h);
  const d = (S.cfg.difficulty || []).find(x => x.level === l);
  let txt = n === 1 ? (d ? 'Written for ' + d.audience + '.' : '')
    : `Each topic's ${per} questions are spread across these ${n} levels` + (per >= n ? '.' : ` (${per} of the ${n} levels, picked at random).`);
  if(h >= 7) txt += ' Levels 7+ are beyond exam level; check these carefully.';
  $('#diffDesc').textContent = txt;
}

async function init(){
  const saved = load();
  S.qs = (saved.qs || []).map(q => ({...q, ui: q.ui || {}}));
  if(saved.temp) $('#temp').value = saved.temp;
  if(saved.count) $('#count').value = saved.count;
  if(saved.addOut && saved.addOut !== 'docs/questions.csv') $('#addOut').value = saved.addOut;
  const cfg = await (await api('/api/config')).json();
  S.cfg = cfg;
  const lo0 = +(saved.diffLo || cfg.default_difficulty || 5), hi0 = Math.max(lo0, +(saved.diffHi || lo0));
  S.diff = rangeSlider($('#diffRange'), {lo: lo0, hi: hi0, onChange: () => { showDifficulty(); save() }});
  showDifficulty();
  if(saved.base && saved.base !== cfg.llm_base && !cfg.llm_ok){
    const r = await (await api('/api/connect', {base_url: saved.base})).json();
    setLLM(r.llm_base, r.llm_ok, r.models, saved.model);
  } else setLLM(cfg.llm_base, cfg.llm_ok, cfg.models, saved.model);
  const counted = () => { topicCount(); save() };
  cfg.topics.forEach((t, i) => { const c = chip(t.name, saved.topics ? saved.topics.includes(t.name) : i < 2, counted); c.dataset.name = t.name; c.dataset.cat = t.cat; c.title = topicTitle(t); $('#topics').appendChild(c) });
  showLibrary(cfg);
  if((cfg.books || []).length > 1){
    ['#bookFilter', '#bBookFilter'].forEach(sel => {
      const s = $(sel); cfg.books.forEach(b => { const o = document.createElement('option'); o.value = b.id; o.textContent = b.title; s.appendChild(o) });
    });
    $('#bookFilterWrap').hidden = false; $('#bBookFilterWrap').hidden = false;
  }
  cfg.qtypes.forEach(t => { const c = chip(t.label, saved.types ? saved.types.includes(t.key) : true, counted); c.dataset.key = t.key; $('#types').appendChild(c) });
  $('#allTopics').onclick = () => setAll('#topics', true, counted); $('#noTopics').onclick = () => setAll('#topics', false, counted);
  $('#allTypes').onclick = () => setAll('#types', true, counted); $('#noTypes').onclick = () => setAll('#types', false, counted);
  topicCount(); render();
  initBatch(cfg);
}
function topicCount(){
  const n = document.querySelectorAll('#topics .chip.on').length, t = document.querySelectorAll('#types .chip.on').length;
  $('#topicCount').textContent = `${n} topic${n === 1 ? '' : 's'} selected`;
  $('#typeCount').textContent = `${t} question type${t === 1 ? '' : 's'}`;
}
$('#count').addEventListener('input', () => { showDifficulty(); save() });

// ---------- generation ----------
async function generate(){
  const jobs = [...document.querySelectorAll('#topics .chip.on')].map(c => ({topic: c.dataset.name, cat: c.dataset.cat}));
  const custom = $('#custom').value.trim(); if(custom) jobs.push({topic: custom, cat: custom});
  const qtypes = [...document.querySelectorAll('#types .chip.on')].map(c => c.dataset.key);
  if(!jobs.length) return toast('Pick at least one topic');
  if(!qtypes.length) return toast('Pick at least one question type');
  const per = Math.max(1, Math.min(20, +$('#count').value || 4)), BATCH = 4, batches = [];
  const [lo, hi] = S.diff.get(), levels = Array.from({length: hi - lo + 1}, (_, i) => lo + i);
  jobs.forEach(j => {
    const share = Object.fromEntries(levels.map(l => [l, Math.floor(per / levels.length)]));
    [...levels].sort(() => Math.random() - .5).slice(0, per % levels.length).forEach(l => share[l]++);
    levels.forEach(l => { for(let left = share[l]; left > 0; left -= BATCH) batches.push({...j, level: l, n: Math.min(BATCH, left)}) });
  });
  S.stop = false; $('#genBtn').disabled = true; $('#stopBtn').disabled = false; $('#prog').style.display = 'block';
  let made = 0, moved = 0, dupCount = 0; const errs = [], checks = {}, keys = {};
  for(let i = 0; i < batches.length && !S.stop; i++){
    const b = batches[i];
    $('#status').textContent = `Batch ${i + 1}/${batches.length}: ${b.topic} (L${b.level})… writing, then checking`;
    $('#prog > div').style.width = (i / batches.length * 100) + '%';
    try{
      const mine = S.qs.filter(q => q.topic === b.topic);
      const res = await (await api('/api/generate', {
        base_url: $('#llmBase').value, model: $('#model').value, topic: b.topic, category: b.cat, count: b.n,
        difficulty: b.level, qtypes, type_offset: S.typeOffset, use_books: $('#useWeb').checked,
        books: $('#bookFilter').value ? [$('#bookFilter').value] : null,
        verify: $('#useWeb').checked && $('#verify').checked, deep_check: $('#deepCheck').checked, blind: $('#blind').checked,
        temperature: +$('#temp').value, avoid: mine.map(q => q.objective).filter(Boolean), avoid_stems: mine.map(q => q.stem) })).json();
      S.typeOffset += b.n;
      res.questions.forEach(q => {
        const v = q.check && q.check.verdict, kv = q.key_check && q.key_check.verdict;
        if(v) checks[v] = (checks[v] || 0) + 1;
        if(kv) keys[kv] = (keys[kv] || 0) + 1;
        if(q.duplicate) dupCount++;
        const bad = (v === 'contradicted' || kv === 'disputed' || q.duplicate) && $('#autoReject').checked;
        if(bad) moved++;
        S.qs.push({...q, status: bad ? 'rejected' : 'pending', ui: {}});
      });
      made += res.questions.length;
      if(res.note) errs.push(res.note);
      save(); render();
    }catch(e){ errs.push(b.topic + ': ' + e.message) }
  }
  $('#prog > div').style.width = '100%'; setTimeout(() => { $('#prog').style.display = 'none' }, 600);
  const ck = Object.keys(checks).length ? `\nFact-check: ✓ ${checks.supported || 0} · ? ${checks.not_in_source || 0} · ✗ ${checks.contradicted || 0}` + (checks.unchecked ? ` · ${checks.unchecked} not checked` : '') : '';
  const kk = Object.keys(keys).length ? `\nAnswer key: ${keys.agrees || 0} confirmed · ${keys.disputed || 0} disputed` : '';
  $('#status').textContent = (S.stop ? 'Stopped. ' : 'Done. ') + `${made} new question${made === 1 ? '' : 's'}.` + ck + kk
    + (dupCount ? `\n${dupCount} already in the bank (≈ duplicates).` : '') + (moved ? `\n${moved} moved to Rejected.` : '') + (errs.length ? '\n⚠ ' + [...new Set(errs)].join('\n⚠ ') : '');
  $('#genBtn').disabled = false; $('#stopBtn').disabled = true;
  if(made && S.filter !== 'pending' && S.filter !== 'all'){ S.filter = 'pending'; render() }
}
$('#genBtn').onclick = generate;
$('#stopBtn').onclick = () => { S.stop = true; $('#status').textContent = 'Stopping after the current batch…' };

// ---------- rendering ----------
function verdictOf(q){ return q.check ? q.check.verdict : 'unchecked' }
function visible(){
  const s = S.q.toLowerCase(), cf = $('#checkFilter').value;
  return S.qs.filter(q => (S.filter === 'all' || q.status === S.filter)
    && (!cf || (cf === 'disputed' ? (q.key_check && q.key_check.verdict === 'disputed') : cf === 'duplicate' ? !!q.duplicate : verdictOf(q) === cf))
    && (!s || [q.stem, q.topic, q.objective, q.explanation, ...q.choices.map(c => c.text)].join(' ').toLowerCase().includes(s)));
}
function cardFor(q){
  if(S.editing === q.id) return editorFor(q);
  const n = QCard.render(q, q.ui, {
    cls: q.status + (S.focus === q.id ? ' focus' : ''),
    onOpen: () => { q.ui.open = true; S.focus = q.id; refresh(q) },
    onChoose: l => { q.ui.chosen = l; S.focus = q.id; refresh(q) },
    onSubmit: () => { if(q.ui.chosen){ q.ui.submitted = true; save(); refresh(q) } },
    onReveal: () => { q.ui.revealed = true; save(); refresh(q) },
    actions: a => {
      const acc = el('button', 'acc', q.status === 'accepted' ? '✓ Accepted' : '✓ Accept'); acc.onclick = () => setStatus(q, q.status === 'accepted' ? 'pending' : 'accepted');
      const rej = el('button', 'rej', '✕ Reject'); rej.onclick = () => setStatus(q, q.status === 'rejected' ? 'pending' : 'rejected');
      const ed = el('button', '', '✎ Edit'); ed.onclick = () => { S.editing = q.id; refresh(q) };
      a.append(acc, rej, ed);
      if(q.ui.open){ const r = el('button', '', q.ui.submitted || q.ui.revealed ? '↺ Try again' : '▴ Close'); r.onclick = () => { q.ui = q.ui.submitted || q.ui.revealed ? {open: true} : {}; save(); refresh(q) }; a.append(r) }
    },
  });
  n.onmousedown = () => { if(S.focus !== q.id){ S.focus = q.id; document.querySelectorAll('.qcard.focus').forEach(x => x.classList.remove('focus')); n.classList.add('focus') } };
  return n;
}
function refresh(q){
  const old = document.querySelector(`.qcard[data-id="${CSS.escape(q.id)}"]`);
  if(old){ const n = cardFor(q); old.replaceWith(n); if(window.StudyMath) StudyMath.render(n) } else render();
}
function render(){
  const counts = {pending: 0, accepted: 0, rejected: 0, all: S.qs.length};
  S.qs.forEach(q => counts[q.status]++);
  document.querySelectorAll('#tabs button').forEach(b => { b.classList.toggle('on', b.dataset.f === S.filter); b.querySelector('span').textContent = counts[b.dataset.f] });
  $('#selCount').textContent = `${counts.accepted} question${counts.accepted === 1 ? '' : 's'} accepted`;
  $('#addBtn').disabled = $('#csvBtn').disabled = $('#ankiBtn').disabled = $('#printBtn').disabled = !counts.accepted;
  const box = $('#qlist'); box.innerHTML = '';
  const list = visible();
  if(!list.length){ box.appendChild(el('div', 'empty', S.qs.length ? 'No questions in this view.' : 'No questions yet. Pick topics and question types on the left and hit “Generate questions”.')); return }
  list.forEach(q => box.appendChild(cardFor(q)));
  if(window.StudyMath) StudyMath.render(box);
}
function setStatus(q, st){ q.status = st; save(); render() }

// ---------- editing ----------
function editorFor(q){
  const d = el('div', 'qcard open focus'); d.dataset.id = q.id;
  const f = el('div', 'edit');
  const ta = (val, rows) => { const t = el('textarea'); t.rows = rows; t.value = val || ''; return t };
  const stem = ta(q.stem, 7);
  f.append(el('div', 'lab', 'Question stem (scenario and lead-in)'), stem, el('div', 'lab', 'Choices: pick the correct one, then the text and why it is wrong'));
  const rows = q.choices.map(c => {
    const r = el('div', 'erow'); const lab = el('label');
    const radio = el('input'); radio.type = 'radio'; radio.name = 'ans-' + q.id; radio.checked = c.letter === q.answer;
    lab.append(radio, c.letter + '.');
    const box = el('div'); const t = el('input'); t.type = 'text'; t.value = c.text;
    const why = ta(c.why, 2); why.placeholder = 'Why this choice is wrong (leave empty for the correct one)';
    box.append(t, why); box.style.display = 'grid'; box.style.gap = '4px';
    r.append(lab, box); f.append(r);
    return {c, radio, t, why};
  });
  const expl = ta(q.explanation, 5), obj = ta(q.objective, 2);
  f.append(el('div', 'lab', 'Explanation (**bold** works)'), expl, el('div', 'lab', 'Educational objective'), obj);
  const act = el('div', 'actions');
  const ok = el('button', 'primary', 'Save'), cancel = el('button', '', 'Cancel');
  cancel.onclick = () => { S.editing = null; refresh(q) };
  ok.onclick = () => {
    const before = JSON.stringify([q.stem, q.answer, q.choices.map(c => c.text), q.objective]);
    q.stem = stem.value.trim();
    rows.forEach(({c, radio, t, why}) => { c.text = t.value.trim(); c.why = why.value.trim(); if(radio.checked) q.answer = c.letter });
    q.explanation = expl.value.trim(); q.objective = obj.value.trim();
    const changed = before !== JSON.stringify([q.stem, q.answer, q.choices.map(c => c.text), q.objective]);
    if(changed){ if(q.check) q.check.stale = true; if(q.key_check) q.key_check.stale = true; q.tags = (q.tags || []).filter(t => !/^(check|key)::/.test(t)) }
    q.ui = {}; S.editing = null; save(); refresh(q);
  };
  act.append(ok, cancel); f.append(act); d.append(f);
  setTimeout(() => stem.focus(), 0);
  return d;
}

document.querySelectorAll('#tabs button').forEach(b => b.onclick = () => { S.filter = b.dataset.f; render() });
$('#search').oninput = e => { S.q = e.target.value; render() };
$('#checkFilter').onchange = render;
$('#expandAll').onclick = () => { const v = visible(), open = v.some(q => !q.ui.open); v.forEach(q => { if(open) q.ui.open = true; else q.ui = {} }); $('#expandAll').textContent = open ? 'Close all' : 'Open all'; render() };
$('#acceptVisible').onclick = () => { const v = visible().filter(q => q.status !== 'accepted'); v.forEach(q => q.status = 'accepted'); save(); render(); toast(`Accepted ${v.length} questions`) };
$('#clearRejected').onclick = () => { const n = S.qs.filter(q => q.status === 'rejected').length; if(!n) return toast('No rejected questions'); if(confirm(`Delete ${n} rejected questions?`)){ S.qs = S.qs.filter(q => q.status !== 'rejected'); save(); render() } };
const syncChecks = () => { const w = $('#useWeb').checked; $('#verify').disabled = !w; $('#deepCheck').disabled = !w || !$('#verify').checked };
$('#useWeb').onchange = syncChecks; $('#verify').onchange = syncChecks;

// keyboard
document.addEventListener('keydown', e => {
  if(S.view !== 'review' || S.editing || ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName) || e.metaKey || e.ctrlKey || e.altKey) return;
  if(e.target.tagName === 'BUTTON' && (e.key === 'Enter' || e.key === ' ')) return;
  const list = visible(); if(!list.length) return;
  let i = list.findIndex(q => q.id === S.focus); const q = list[i], k = e.key.toLowerCase();
  if(k === 'j' || k === 'arrowdown'){ i = Math.min(list.length - 1, i + 1) }
  else if(k === 'k' || k === 'arrowup'){ i = Math.max(0, i - 1) }
  else if(!q) return;
  else if(k === ' ' && !q.ui.open){ q.ui.open = true; refresh(q); e.preventDefault(); return }
  else if(/^[1-5]$/.test(k) && !(q.ui.submitted || q.ui.revealed)){ const c = q.choices[+k - 1]; if(c){ q.ui.open = true; q.ui.chosen = c.letter; refresh(q) } e.preventDefault(); return }
  else if(k === 'enter' && q.ui.open && q.ui.chosen && !q.ui.submitted){ q.ui.submitted = true; save(); refresh(q); e.preventDefault(); return }
  else if(k === 'a' || k === 'r'){
    const st = k === 'a' ? 'accepted' : 'rejected'; q.status = q.status === st ? 'pending' : st;
    const next = visible(), ni = next.findIndex(x => x.id === q.id);
    S.focus = ni >= 0 ? (next[ni + 1] || next[ni]).id : (next[i] || next[next.length - 1] || {}).id;
    save(); render(); scrollFocus(); e.preventDefault(); return;
  }
  else if(k === 'e'){ S.editing = q.id; refresh(q); e.preventDefault(); return }
  else return;
  if(i < 0) i = 0; S.focus = list[i].id;
  document.querySelectorAll('.qcard.focus').forEach(x => x.classList.remove('focus'));
  document.querySelector(`.qcard[data-id="${CSS.escape(S.focus)}"]`)?.classList.add('focus');
  scrollFocus(); e.preventDefault();
});
function scrollFocus(){ document.querySelector('.qcard.focus')?.scrollIntoView({block: 'nearest', behavior: 'smooth'}) }

// ---------- accepted questions -> bank / CSV ----------
const accepted = () => S.qs.filter(q => q.status === 'accepted').map(({ui, status, ...q}) => q);
$('#addBtn').onclick = async () => {
  const qs = accepted(); if(!qs.length) return toast('Accept some questions first');
  try{
    const r = await (await api('/api/bank/add', {out: $('#addOut').value.trim(), questions: qs})).json();
    toast(`Added ${r.added} to ${r.path} (now ${r.total})` + (r.skipped ? `; skipped ${r.skipped} already there` + (r.near_duplicates ? ` (${r.near_duplicates} near-duplicates)` : '') : ''));
    if(S.view === 'batch') refreshBank();
  }catch(e){ toast('Could not add: ' + e.message) }
};
$('#ankiBtn').onclick = async () => {
  const qs = accepted(); if(!qs.length) return toast('Accept some questions first');
  try{
    const r = await api('/api/export_anki', {questions: qs});
    const blob = await r.blob(); const name = r.headers.get('X-Filename') || 'questions.txt';
    const a = el('a'); a.href = URL.createObjectURL(blob); a.download = name; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000); toast(`Exported ${qs.length} questions → ${name}`);
  }catch(e){ toast('Anki export failed: ' + e.message) }
};
$('#printBtn').onclick = () => {
  const qs = accepted(); if(!qs.length) return toast('Accept some questions first');
  PrintQuiz(qs, (S.cfg && S.cfg.library && S.cfg.library.subject ? S.cfg.library.subject + ' Quiz' : 'Practice Quiz'));
};
$('#csvBtn').onclick = async () => {
  const qs = accepted(); if(!qs.length) return toast('Accept some questions first');
  try{
    const blob = await (await api('/api/export_csv', {questions: qs})).blob();
    const a = el('a'); a.href = URL.createObjectURL(blob); a.download = 'questions.csv'; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000); toast(`Downloaded ${qs.length} questions`);
  }catch(e){ toast('Download failed: ' + e.message) }
};
$('#addOut').onchange = save;

// ---------- batch: build the question bank ----------
const B = { since: 0, timer: null, stats: null, running: false, tick: 0, lastTotal: -1 };
const BLS = LS + '_batch';
function setView(v){
  S.view = v;
  $('#reviewView').hidden = v !== 'review'; $('#batchView').hidden = v !== 'batch'; $('#bar').hidden = v !== 'review';
  document.body.style.paddingBottom = v === 'review' ? '' : '20px';
  document.querySelectorAll('#views button').forEach(b => { b.classList.toggle('on', b.dataset.v === v); b.setAttribute('aria-selected', b.dataset.v === v) });
  $('.keys').style.visibility = v === 'review' ? '' : 'hidden';
  if(v === 'batch'){ refreshBank(); pollBatch() }
  try{ localStorage.setItem(LS + '_view', v) }catch(e){}
}
document.querySelectorAll('#views button').forEach(b => b.onclick = () => setView(b.dataset.v));

function initBatch(cfg){
  let saved = {}; try{ saved = JSON.parse(localStorage.getItem(BLS) || '{}') }catch(e){}
  const changed = () => { saveBatch(); plan() };
  cfg.topics.forEach(t => { const c = chip(t.name, saved.topics ? saved.topics.includes(t.name) : true, changed); c.dataset.name = t.name; c.dataset.cat = t.cat; c.title = topicTitle(t); $('#bTopics').appendChild(c) });
  cfg.qtypes.forEach(t => { const c = chip(t.label, saved.types ? saved.types.includes(t.key) : true, changed); c.dataset.key = t.key; $('#bTypes').appendChild(c) });
  const dl = cfg.bank_default_levels || [3, 4, 5, 6];
  B.range = rangeSlider($('#bRange'), {lo: saved.lo || Math.min(...dl), hi: saved.hi || Math.max(...dl), onChange: () => { showRange(); changed() }});
  showRange();
  if(saved.custom) $('#bCustom').value = saved.custom;
  if(saved.count) $('#bCount').value = saved.count;
  if(saved.batch) $('#bBatch').value = saved.batch;
  [['web', '#bWeb'], ['verify', '#bVerify'], ['drop', '#bDrop'], ['deep', '#bDeep'], ['blind', '#bBlind'], ['dropDisputed', '#bDropDisputed']]
    .forEach(([k, id]) => { if(saved[k] === false) $(id).checked = false });
  const sync = () => { const w = $('#bWeb').checked, v = w && $('#bVerify').checked;
    $('#bVerify').disabled = !w; $('#bDrop').disabled = $('#bDeep').disabled = !v; $('#bDropDisputed').disabled = !$('#bBlind').checked };
  sync(); ['#bWeb', '#bVerify', '#bBlind'].forEach(id => $(id).addEventListener('change', sync));
  $('#bOut').value = (saved.out && saved.out !== 'docs/questions.csv' ? saved.out : '') || cfg.default_bank || 'docs/questions/questions.csv';
  ['#bCustom', '#bCount', '#bBatch', '#bWeb', '#bVerify', '#bDrop', '#bDeep', '#bBlind', '#bDropDisputed'].forEach(id => { $(id).addEventListener('input', changed); $(id).addEventListener('change', changed) });
  $('#bOut').onchange = () => { saveBatch(); refreshBank() };
  $('#bAll').onclick = () => setAll('#bTopics', true, changed); $('#bNone').onclick = () => setAll('#bTopics', false, changed);
  $('#bAllTypes').onclick = () => setAll('#bTypes', true, changed); $('#bNoTypes').onclick = () => setAll('#bTypes', false, changed);
  $('#bStart').onclick = startBatch;
  $('#bStop').onclick = async () => { $('#bStop').disabled = true; try{ await api('/api/batch/stop', {}) }catch(e){ toast(e.message) } pollBatch() };
  let view = 'review'; try{ view = localStorage.getItem(LS + '_view') || 'review' }catch(e){}
  setView(view === 'batch' ? 'batch' : 'review');
  if(view !== 'batch') pollBatch();
}
function showRange(){
  const [l, h] = B.range.get(), n = h - l + 1;
  rangeLabel($('#bRangeVal'), l, h);
  $('#bRangeDesc').textContent = `${n} level${n === 1 ? '' : 's'}; each gets its own set of questions.` + (h >= 7 ? ' Levels 7+ are beyond exam level; check these carefully.' : '');
}
function saveBatch(){
  try{ localStorage.setItem(BLS, JSON.stringify({
    topics: [...document.querySelectorAll('#bTopics .chip.on')].map(c => c.dataset.name),
    types: [...document.querySelectorAll('#bTypes .chip.on')].map(c => c.dataset.key),
    lo: B.range.get()[0], hi: B.range.get()[1], custom: $('#bCustom').value, count: $('#bCount').value, batch: $('#bBatch').value,
    web: $('#bWeb').checked, verify: $('#bVerify').checked, drop: $('#bDrop').checked, deep: $('#bDeep').checked,
    blind: $('#bBlind').checked, dropDisputed: $('#bDropDisputed').checked, out: $('#bOut').value })) }catch(e){}
}
function batchOpts(){
  const topics = [...document.querySelectorAll('#bTopics .chip.on')].map(c => ({name: c.dataset.name, cat: c.dataset.cat}));
  $('#bCustom').value.split('\n').map(x => x.trim()).filter(Boolean).forEach(x => { if(!topics.some(t => t.name === x)) topics.push({name: x, cat: x}) });
  return {
    topics, qtypes: [...document.querySelectorAll('#bTypes .chip.on')].map(c => c.dataset.key),
    levels: (([l, h]) => Array.from({length: h - l + 1}, (_, i) => l + i))(B.range.get()),
    count: Math.max(1, +$('#bCount').value || 12), batch: Math.max(1, Math.min(8, +$('#bBatch').value || 4)),
    use_books: $('#bWeb').checked, books: $('#bBookFilter').value ? [$('#bBookFilter').value] : null,
    verify: $('#bWeb').checked && $('#bVerify').checked, drop_contradicted: $('#bDrop').checked,
    deep_check: $('#bDeep').checked, blind: $('#bBlind').checked, drop_disputed: $('#bDropDisputed').checked,
    out: $('#bOut').value.trim(), base_url: $('#llmBase').value, model: $('#model').value, temperature: +$('#temp').value,
  };
}
function plan(){
  const o = batchOpts(), stats = (B.stats && B.stats.stats) || {};
  const nt = document.querySelectorAll('#bTopics .chip.on').length, ny = o.qtypes.length;
  $('#bTopicCount').textContent = `${nt} topic${nt === 1 ? '' : 's'} selected`;
  $('#bTypeCount').textContent = `${ny} question type${ny === 1 ? '' : 's'} (rotated through)`;
  let need = 0, calls = 0;
  o.topics.forEach(t => o.levels.forEach(l => { const miss = Math.max(0, o.count - ((stats[t.name] || {})[l] || 0)); need += miss; calls += Math.ceil(miss / o.batch) }));
  const target = o.topics.length * o.levels.length * o.count, per = 1 + (o.verify ? 1 : 0) + (o.blind ? 1 : 0);
  $('#bPlan').textContent = !o.topics.length || !o.levels.length || !ny ? 'Pick at least one topic, question type and level.'
    : `${o.topics.length} topic${o.topics.length === 1 ? '' : 's'} × ${o.levels.length} level${o.levels.length === 1 ? '' : 's'} × ${o.count} = ${target.toLocaleString()} questions. `
      + (need ? `Needs ${need.toLocaleString()} more (~${(calls * per).toLocaleString()} LLM calls` + (per > 1 ? ', including checks' : '')
        + (o.verify && o.deep_check ? ', plus about one more per question that needs an extra lookup' : '') + ').' : 'The bank already has all of these.');
  $('#bStart').disabled = B.running || !need || !ny;
  renderBankTable();
}
async function refreshBank(){
  try{ B.stats = await (await api('/api/bank?out=' + encodeURIComponent($('#bOut').value.trim()))).json(); $('#sBank').textContent = B.stats.total.toLocaleString() }
  catch(e){ B.stats = null; $('#bFile').textContent = e.message }
  plan();
}
function renderBankTable(){
  const st = B.stats, tbl = $('#bTable'); tbl.innerHTML = '';
  if(!st) return;
  $('#bFile').textContent = `${st.path} · ${st.total.toLocaleString()} questions` + (st.exists ? '' : ' (will be created)');
  const o = batchOpts(), levels = [...new Set([...o.levels, ...st.levels])].sort((x, y) => x - y);
  const names = [...new Set([...o.topics.map(t => t.name), ...Object.keys(st.stats)])], sel = new Set(o.topics.map(t => t.name)), inRange = new Set(o.levels);
  const head = tbl.createTHead().insertRow();
  ['Topic', ...levels, 'Total'].forEach(h => {
    const th = document.createElement('th'); th.textContent = typeof h === 'number' ? 'L' + h : h;
    if(typeof h === 'number'){ th.title = `Level ${h}: ${levelName(h)}`; if(!inRange.has(h)) th.style.opacity = .55; if(h >= 7) th.style.color = 'var(--bad)' }
    head.appendChild(th);
  });
  const body = tbl.createTBody(), tot = levels.map(() => 0);
  names.forEach(n => {
    const r = body.insertRow(), counts = levels.map(l => (st.stats[n] || {})[l] || 0);
    r.insertCell().textContent = n; if(!sel.has(n)) r.style.opacity = .55;
    counts.forEach((v, i) => { tot[i] += v; const td = r.insertCell(); td.textContent = v; td.className = v >= o.count ? 'full' : v ? 'part' : 'none' });
    r.insertCell().textContent = counts.reduce((a, b) => a + b, 0);
  });
  const f = tbl.createTFoot().insertRow(); f.insertCell().textContent = 'Total';
  tot.forEach(v => f.insertCell().textContent = v.toLocaleString());
  f.insertCell().textContent = tot.reduce((a, b) => a + b, 0).toLocaleString();
  const label = Object.fromEntries((S.cfg.qtypes || []).map(t => [t.key, t.label]));
  const qt = Object.entries(st.qtypes || {}).sort((a, b) => b[1] - a[1]).map(([k, v]) => `${label[k] || k} ${v}`).join(' · ');
  $('#bTypesSummary').textContent = st.total ? 'By type: ' + qt : '';
  const ch = st.checks || {}, ky = st.keys || {};
  $('#bChecks').textContent = st.total ? `Fact-check: ✓ ${ch.supported || 0} supported · ? ${ch.not_in_source || 0} not in source · ✗ ${ch.contradicted || 0} contradicted · ${ch.unchecked || 0} not checked. `
    + `Answer key: ${ky.agrees || 0} confirmed · ${ky.disputed || 0} disputed · ${ky.unchecked || 0} not checked.` : '';
}
async function startBatch(){
  const o = batchOpts();
  if(!o.topics.length || !o.levels.length || !o.qtypes.length) return toast('Pick at least one topic, question type and level');
  try{ await api('/api/batch/start', o); B.since = 0; $('#bLog').textContent = ''; B.running = true; plan(); pollBatch() }
  catch(e){ toast(e.message) }
}
function fmtTime(s){ if(s == null) return '–'; if(s < 60) return '<1 min'; const m = Math.round(s / 60); return m < 60 ? m + ' min' : Math.floor(m / 60) + ' h ' + (m % 60) + ' min' }
async function pollBatch(){
  clearTimeout(B.timer);
  let st;
  try{ st = await (await api('/api/batch/status?since=' + B.since)).json() }catch(e){ B.timer = setTimeout(pollBatch, 4000); return }
  const was = B.running;
  renderBatch(st);
  if(st.running){
    B.timer = setTimeout(pollBatch, 1500);
    if(S.view === 'batch' && (++B.tick % 3 === 0 || st.bank_total !== B.lastTotal)){ B.lastTotal = st.bank_total; refreshBank() }
  } else if(was){ refreshBank(); toast(st.error ? 'Bank build stopped with an error' : `Bank build ${st.stopped ? 'stopped' : 'finished'}: ${st.added} questions added`) }
}
function renderBatch(st){
  B.running = !!st.running;
  $('#batchDot').classList.toggle('on', B.running);
  $('#bStop').disabled = !st.running || st.stopping;
  if(st.idle){ $('#bState').textContent = 'Idle'; plan(); return }
  $('#bState').textContent = st.running ? (st.stopping ? 'Stopping…' : `Running · ${st.out}`) : st.error ? 'Stopped with an error' : st.stopped ? 'Stopped' : 'Finished';
  $('#bBar').style.width = (st.needed ? Math.min(100, st.added / st.needed * 100) : (st.finished ? 100 : 0)) + '%';
  $('#sAdded').textContent = st.needed ? `${st.added} / ${st.needed}` : st.added;
  $('#sBank').textContent = (st.bank_total || 0).toLocaleString();
  $('#sRate').textContent = st.rate ? (st.rate >= 10 ? Math.round(st.rate) : st.rate.toFixed(1)) : '–';
  $('#sEta').textContent = st.running ? fmtTime(st.eta_s) : (st.finished ? 'done' : '–');
  const ck = st.checks || {}, ky = st.keys || {}, nck = Object.values(ck).reduce((a, b) => a + b, 0) + Object.values(ky).reduce((a, b) => a + b, 0);
  $('#bNow').textContent = (st.current ? `Now: ${st.current.topic} [${st.current.label || st.current.level}] · pair ${st.current.index} of ${st.pairs_total}` : '')
    + (nck ? `${st.current ? ' · ' : ''}This run: ✓ ${ck.supported || 0} · ? ${ck.not_in_source || 0} · ✗ ${ck.contradicted || 0} · key ⚠ ${ky.disputed || 0}` + (st.dropped ? ` (${st.dropped} left out)` : '') : '');
  const log = $('#bLog'), stick = log.scrollTop + log.clientHeight >= log.scrollHeight - 30;
  if((st.log || []).length) $('#bLogEmpty')?.remove();
  (st.log || []).forEach(e => { const line = el('div', e.kind); line.append(el('span', 't', e.t), e.msg); log.appendChild(line); B.since = Math.max(B.since, e.i) });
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
$('#wipe').onclick = () => { if(confirm('Delete ALL questions in the Review tab (including accepted)? The bank file is not affected.')){ S.qs = []; save(); render(); $('#settings').close() } };
$('#bDedupe').onclick = () => DedupeUI.open('questions', refreshBank);
$('#bannerClose').onclick = () => { $('#banner').hidden = true };
LibraryUI.init({ getLLM: () => ({ base_url: $('#llmBase').value, model: $('#model').value }), toast });
$('#booksBtn').onclick = () => LibraryUI.open();
$('#bannerBooks').onclick = () => LibraryUI.open();
init().catch(e => { $('#llmText').textContent = 'Error: ' + e.message });
</script>
</body>
</html>
"""


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "bank":
        return bank_cli(sys.argv[2:])
    ap = argparse.ArgumentParser(description="Exam-style questions from your PDF books (web app). Run catalog_books.py first. "
                                 "Use `study_questions.py bank --help` to build the bank from the command line.")
    ap.add_argument("--host", default="0.0.0.0", help="bind address (default 0.0.0.0 = whole LAN)")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--llm", default=None, help="LLM base URL (default: auto-detect localhost:18982)")
    ap.add_argument("--think", action="store_true", help="allow the model's thinking mode (off by default)")
    args = ap.parse_args()
    Handler.default_llm = rf.normalize_base(args.llm) if args.llm else None
    llm.THINKING = args.think
    rf.migrate_legacy_bank(LEGACY_BANK, DEFAULT_BANK)
    rf.refresh_manifests()
    found = rf.detect_llm(Handler.default_llm)
    print(f"LLM: {found or 'not reachable yet (set it in the UI Settings)'}")
    print(f"Thinking mode: {'on' if llm.THINKING else 'off'}")
    rf.print_library_status()
    print(f"Open http://localhost:{args.port}  (or http://<this-machine-ip>:{args.port} on your LAN)")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
