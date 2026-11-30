#!/usr/bin/env python3
"""
Duplicate checker
-----------------
Finds cards and questions that say the same thing in different words, across every bank file in
docs/cards/ and docs/questions/ (all topics and levels), and optionally removes them.

    python study_dedupe.py                          # report only: nothing is changed
    python study_dedupe.py --interactive            # go through each pair and decide which to keep
    python study_dedupe.py --apply                  # remove duplicates automatically (keeps the best copy)
    python study_dedupe.py --kind questions --threshold 0.8
    python study_dedupe.py --help

Before any bank file is changed, a copy is saved in backups/. The report is also written to
dedupe_report.txt.

How similarity works (no LLM needed): each item is reduced to its meaningful words (common words and
quiz phrasing like "which of the following" are ignored, plurals are folded) and compared two ways, by
shared words and by shared 3-letter pieces (which catches small spelling and word-form differences).
  * cards:     55% question + 45% answer   (same question with a different answer is NOT a duplicate)
  * questions: 45% learning objective + 35% correct answer + 20% scenario
Abbreviations the books use (collected by catalog_books.py) are expanded first. Scores run from 0
(nothing shared) to 1 (identical). Pairs at or above the threshold (cards 0.55, questions 0.40 by default)
are duplicates. Calibrated on hand-made pairs: real rewordings scored 0.52-0.92 (cards) and 0.41-0.64
(questions); different facts on the same topic scored up to 0.51 and 0.26. Word matching can't tell every
pair apart (two different facts that share most of their words can score high), so the report shows each
score; --threshold adjusts it.

The same check is used by study_flashcards.py and study_questions.py while building banks, so new
items that duplicate anything already in the bank folder are skipped.

Requirements: Python 3.8+ standard library only.
"""

import argparse
import csv
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict

APP_DIR = os.path.dirname(os.path.abspath(__file__))
THRESHOLDS = {"cards": 0.55, "questions": 0.40}
LETTERS = "abcde"

# Words that carry no meaning for "is this the same fact": plain English plus exam phrasing.
_STOP = set("""
a an and are as at be been being but by can could did do does for from had has have how if in into is it its
may might more most much must no not of on or our over should so such than that the their them then there these
they this those to under up was were what when where whether which while who whom whose why will with would
following likely best describe describes described explain explains explaining true correct statement regarding
person people year years old man woman male female worker technician engineer scenario situation presents comes
shows show showing reveals revealed finding findings characteristic characteristically value given
typical typically classic classically commonly common usually often associated association seen
""".split())


# Abbreviations, expanded so "ALARA" and "as low as reasonably achievable" count as the same words. They come
# from the library catalog (catalog_books.py collects the abbreviations the books use); add your own here.
ABBREV = {}
_ABBREV_MTIME = object()


def _load_abbreviations():
    global _ABBREV_MTIME
    try:
        import library
        cat = library.LIB.catalog()
        if library.LIB._mtime == _ABBREV_MTIME:
            return
        _ABBREV_MTIME = library.LIB._mtime
        for k, v in (cat.get("abbreviations") or {}).items():
            k = k.lower()
            if k not in ABBREV and re.fullmatch(r"[a-z0-9]+", k) and not k.isdigit():
                ABBREV[k] = re.sub(r"[^a-z0-9 ]+", " ", v.lower()).strip()
    except Exception:
        pass


_load_abbreviations()


def _stem(w):
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def tokens(text):
    """Meaningful words of a text, lightly normalised (plurals folded, stop words dropped)."""
    text = (text or "").lower().replace("-", " ")
    out = []
    for w in re.findall(r"[a-z0-9]+", text):
        for x in ABBREV.get(w, w).split():
            if x not in _STOP and (len(x) > 1 or x.isdigit()):
                out.append(_stem(x))
    return out


def _grams(toks):
    s = " ".join(toks)
    return {s[i:i + 3] for i in range(len(s) - 2)} if len(s) >= 3 else ({s} if s else set())


class Text:
    """A piece of text prepared for comparison."""
    __slots__ = ("toks", "grams")

    def __init__(self, text):
        t = tokens(text)
        self.toks, self.grams = set(t), _grams(t)


def sim(a, b):
    """0..1: half word overlap (Jaccard), half 3-letter-piece overlap (Dice)."""
    if not (a.toks or a.grams) or not (b.toks or b.grams):
        return 0.0
    jac = len(a.toks & b.toks) / len(a.toks | b.toks) if (a.toks or b.toks) else 0.0
    dice = 2 * len(a.grams & b.grams) / (len(a.grams) + len(b.grams)) if (a.grams or b.grams) else 0.0
    return 0.5 * jac + 0.5 * dice


# ----------------------------------------------------------------------------
# Items: a card or question reduced to the parts that matter for duplicates
# ----------------------------------------------------------------------------
def kind_of(row):
    return "questions" if "stem" in row else "cards"


def answer_text(item):
    """Correct answer text of a question, from a bank row (answer letter + choice_x) or a generated question."""
    if item.get("choices"):
        return next((c.get("text", "") for c in item["choices"] if c.get("letter") == item.get("answer")), "")
    letter = str(item.get("answer") or "").strip().lower()
    return item.get(f"choice_{letter}", "") if letter in LETTERS else ""


class Item:
    __slots__ = ("kind", "parts", "keys", "ref")

    def __init__(self, kind, data, ref=None):
        self.kind, self.ref = kind, ref
        if kind == "cards":
            self.parts = (Text(data.get("front", "")), Text(data.get("back", "")))
        else:
            self.parts = (Text(data.get("objective", "")), Text(answer_text(data)), Text(data.get("stem", "")))
        # words used to find candidate pairs quickly: question + answer for cards, objective + answer for questions
        self.keys = self.parts[0].toks | self.parts[1].toks


WEIGHTS = {"cards": (0.55, 0.45), "questions": (0.45, 0.35, 0.20)}


def score(a, b):
    w = WEIGHTS[a.kind]
    if a.kind == "questions" and not (a.parts[0].toks and b.parts[0].toks):   # no objective: lean on the vignette
        w = (0.0, 0.40, 0.60)
    return sum(wi * sim(x, y) for wi, x, y in zip(w, a.parts, b.parts))


class DupIndex:
    """Items of one kind, searchable for near-duplicates. Candidates must share key words, so a bank of
    thousands is checked in seconds instead of comparing every pair."""

    def __init__(self, kind, threshold=None):
        _load_abbreviations()
        self.kind = kind
        self.threshold = THRESHOLDS[kind] if threshold is None else threshold
        self.items = []
        self.index = defaultdict(list)
        self.df = Counter()

    def add(self, data, ref=None):
        it = data if isinstance(data, Item) else Item(self.kind, data, ref)
        self.items.append(it)
        for t in it.keys:
            self.index[t].append(len(self.items) - 1)
            self.df[t] += 1
        return it

    def _candidates(self, it):
        n = len(self.items)
        common = max(50, n // 5)           # words in >20% of items say little about duplication
        shared = Counter()
        for t in it.keys:
            if self.df[t] <= common:
                for i in self.index.get(t, ()):
                    shared[i] += 1
        need = 1 if len(it.keys) <= 3 else 2
        return [i for i, c in shared.items() if c >= need]

    def matches(self, data, threshold=None, exclude=None):
        """[(score, Item)] at or above the threshold, best first."""
        it = data if isinstance(data, Item) else Item(self.kind, data)
        th = self.threshold if threshold is None else threshold
        out = []
        for i in self._candidates(it):
            other = self.items[i]
            if other is it or (exclude is not None and i in exclude):
                continue
            s = score(it, other)
            if s >= th:
                out.append((s, other))
        return sorted(out, key=lambda x: -x[0])

    def find(self, data, threshold=None):
        m = self.matches(data, threshold)
        return m[0] if m else None


# ----------------------------------------------------------------------------
# Banks on disk
# ----------------------------------------------------------------------------
def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        r = csv.DictReader(fh)
        return list(r.fieldnames or []), [dict(x) for x in r]


def folder_files(folder):
    try:
        return sorted(os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(".csv"))
    except OSError:
        return []


def bank_folder(kind):
    return os.path.join(APP_DIR, "docs", kind)


def folder_index(folder, kind, threshold=None, skip_path=None):
    """A DupIndex of every row in every CSV of a bank folder (optionally leaving one file out)."""
    idx = DupIndex(kind, threshold)
    for path in folder_files(folder):
        if skip_path and os.path.abspath(path) == os.path.abspath(skip_path):
            continue
        try:
            _, rows = read_csv(path)
        except (OSError, csv.Error):
            continue
        for r in rows:
            if kind_of(r) == kind:
                idx.add(r, ref={"file": os.path.basename(path), "row": r})
    return idx


_CACHE = {}


def cached_folder_index(folder, kind):
    """folder_index, rebuilt only when a file in the folder changes (for the Review tabs)."""
    files = folder_files(folder)
    sig = tuple((f, os.path.getmtime(f), os.path.getsize(f)) for f in files)
    hit = _CACHE.get((folder, kind))
    if hit and hit[0] == sig:
        return hit[1]
    idx = folder_index(folder, kind)
    _CACHE[(folder, kind)] = (sig, idx)
    return idx


def describe(ref, kind):
    r = ref["row"]
    return (r.get("front") if kind == "cards" else r.get("stem", ""))[:160]


def avoid_sample(items, n, recent=None):
    """What to show the model as 'already written': the newest half plus a random spread of the older ones,
    so items from early in a big bank aren't forgotten."""
    items = [x for x in items if x]
    if len(items) <= n:
        return items
    recent = n // 2 if recent is None else recent
    old, new = items[:-recent], items[-recent:]
    return random.sample(old, n - recent) + new


# ----------------------------------------------------------------------------
# Cleanup program
# ----------------------------------------------------------------------------
_CHECK_RANK = {"supported": 0, "not_in_source": 1, "": 2, "unchecked": 2, "contradicted": 3}
_KEY_RANK = {"agrees": 0, "": 1, "unchecked": 1, "disputed": 2}


def quality(row):
    """Lower is better: fact-checked first, then a confirmed answer key, then the older item."""
    return (_CHECK_RANK.get(row.get("check", ""), 2), _KEY_RANK.get(row.get("key_check", ""), 1), row.get("created", ""))


def show(ref, kind, label):
    r = ref["row"]
    lines = [f"  {label} [{ref['file']} · {r.get('topic', '')} · L{r.get('level', '')} · check: {r.get('check') or '-'}"
             + (f" · key: {r.get('key_check') or '-'}" if kind == "questions" else "") + "]"]
    if kind == "cards":
        lines += [f"     Q: {r.get('front', '')}", f"     A: {r.get('back', '')}"]
    else:
        stem = r.get("stem", "")
        lines += [f"     {stem[:300]}{'…' if len(stem) > 300 else ''}", f"     Answer: {answer_text(r)}",
                  f"     Objective: {r.get('objective', '')}"]
    return "\n".join(lines)


def find_pairs(kind, threshold, files):
    """All duplicate pairs (score, keep_ref, drop_ref) in the given files, plus every item."""
    idx = DupIndex(kind, threshold)
    for path in files:
        _, rows = read_csv(path)
        for i, r in enumerate(rows):
            if kind_of(r) == kind:
                idx.add(r, ref={"file": os.path.basename(path), "path": path, "i": i, "row": r})
    # best items first; each later item that duplicates an earlier (better) one is paired with it
    order = sorted(range(len(idx.items)), key=lambda i: quality(idx.items[i].ref["row"]))
    pos = {i: p for p, i in enumerate(order)}
    pairs = []
    for p, i in enumerate(order):
        it = idx.items[i]
        best = None
        for j in idx._candidates(it):
            if j == i or pos[j] >= p:
                continue
            s = score(it, idx.items[j])
            if s >= threshold and (best is None or s > best[0]):
                best = (s, idx.items[j])
        if best:
            pairs.append((best[0], best[1].ref, it.ref))
    return pairs, idx.items


def backup(path):
    os.makedirs(os.path.join(APP_DIR, "backups"), exist_ok=True)
    base = os.path.join(APP_DIR, "backups", f"{os.path.splitext(os.path.basename(path))[0]}-{time.strftime('%Y%m%d-%H%M%S')}")
    dest, n = base + ".csv", 1
    while os.path.exists(dest):          # never overwrite an earlier backup
        n += 1
        dest = f"{base}-{n}.csv"
    shutil.copy2(path, dest)
    return dest


def remove_rows(drops):
    """drops: {path: set(row indexes)}. Backs each file up, rewrites it, updates index.json."""
    for path, gone in drops.items():
        if not gone:
            continue
        fields, rows = read_csv(path)
        b = backup(path)
        keep = [r for i, r in enumerate(rows) if i not in gone]
        tmp = path + ".tmp"
        with open(tmp, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(keep)
        os.replace(tmp, path)
        print(f"  {os.path.relpath(path, APP_DIR)}: removed {len(gone)}, {len(keep)} left (backup: {os.path.relpath(b, APP_DIR)})")
        try:
            sys.path.insert(0, APP_DIR)
            import study_flashcards
            study_flashcards.write_manifest(path)
        except Exception:
            pass


def ask(prompt, options):
    while True:
        try:
            a = input(prompt).strip().lower()
        except EOFError:
            return "q"
        if a in options:
            return a


def main(argv=None):
    ap = argparse.ArgumentParser(description="Find (and optionally remove) duplicate cards and questions across every "
                                 "bank file in docs/cards/ and docs/questions/. Without --apply or --interactive "
                                 "nothing is changed.")
    ap.add_argument("--kind", choices=["cards", "questions", "both"], default="both", help="what to check (default both)")
    ap.add_argument("--threshold", type=float, help="similarity 0-1 that counts as a duplicate "
                    f"(default cards {THRESHOLDS['cards']}, questions {THRESHOLDS['questions']}); lower finds more")
    ap.add_argument("--files", nargs="+", help="check these CSV files instead of the bank folders")
    ap.add_argument("--apply", action="store_true", help="remove duplicates automatically, keeping the best copy of each")
    ap.add_argument("--interactive", "-i", action="store_true", help="decide pair by pair which to keep")
    ap.add_argument("--report", default=os.path.join(APP_DIR, "dedupe_report.txt"), help="where to write the report")
    args = ap.parse_args(argv)

    kinds = ["cards", "questions"] if args.kind == "both" else [args.kind]
    lines, drops, total_pairs = [], defaultdict(set), 0
    out = lambda s="": (print(s), lines.append(s))
    for kind in kinds:
        files = [f for f in (args.files or []) if os.path.exists(f)] if args.files else folder_files(bank_folder(kind))
        files = [f for f in files if (lambda fl: ("stem" in fl) == (kind == "questions"))(read_csv(f)[0])] if args.files else files
        th = args.threshold if args.threshold is not None else THRESHOLDS[kind]
        if not files:
            out(f"{kind}: no bank files found" + ("" if args.files else f" in {os.path.relpath(bank_folder(kind), APP_DIR)}/"))
            continue
        pairs, items = find_pairs(kind, th, files)
        total_pairs += len(pairs)
        out(f"=== {kind}: {len(items)} items in {len(files)} file{'s' if len(files) != 1 else ''}, "
            f"{len(pairs)} duplicate{'s' if len(pairs) != 1 else ''} at threshold {th:.2f}")
        for n, (s, keep, drop) in enumerate(sorted(pairs, key=lambda x: -x[0]), 1):
            out(f"\n[{n}] similarity {s:.2f}")
            out(show(keep, kind, "KEEP  "))
            out(show(drop, kind, "REMOVE"))
            if args.interactive:
                if keep["i"] in drops[keep["path"]] or drop["i"] in drops[drop["path"]]:
                    out("  (one of these is already marked for removal; skipped)")
                    continue
                a = ask("  [2] remove the second · [1] remove the first · [b] keep both (or Enter) · [q] quit: ", {"1", "2", "b", "q", ""})
                if a == "q":
                    break
                if a == "2":
                    drops[drop["path"]].add(drop["i"])
                elif a == "1":
                    drops[keep["path"]].add(keep["i"])
            elif args.apply:
                drops[drop["path"]].add(drop["i"])
        out()
    try:
        with open(args.report, "w", encoding="utf-8") as fh:
            fh.write(f"Duplicate report, {time.strftime('%Y-%m-%d %H:%M')}\n\n" + "\n".join(lines) + "\n")
        print(f"Report written to {os.path.relpath(args.report, APP_DIR)}")
    except OSError:
        pass
    n = sum(len(v) for v in drops.values())
    if n:
        print(f"\nRemoving {n} item{'s' if n != 1 else ''}:")
        remove_rows(drops)
    elif total_pairs and not (args.apply or args.interactive):
        print("Nothing was changed. Run with --interactive to choose, or --apply to remove the 'REMOVE' items.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
