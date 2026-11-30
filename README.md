# PDF Study Bank: flashcards and practice questions from your own books

This writes study material from a set of PDF textbooks using a local LLM, and checks each item against the book pages it came from:

- **Flashcards:** short question/answer cards. You review them in the browser and export them to Anki.
- **Practice questions:** exam-style single-best-answer questions (a scenario, five choices, an explanation for every choice and a learning objective). They come with a practice mode and timed practice tests, like a certification-exam prep program.

All facts come from **your PDF books**, and the topics are **categories worked out from the books themselves** (or supplied by you).

It runs in two stages:

```
 books/*.pdf ──► catalog_books.py ──► library/  ──► study_app.py (Review + Batch → bank) ──► docs/  (website)
                 (run first; the LLM            catalog.json, page text,      writes from the catalogued
                  reads every chunk and         search index, catalog.md      chunks and fact-checks
                  works out categories)                                       against the pages
```

```
catalog_books.py      STEP 1: extracts the books, has the LLM read and summarise every chunk, works out
                      categories, sorts every chunk into one, and saves the library in library/
library.py            the library itself (text extraction, chunks, search, which chunk to use next)
llm.py                the LLM client (any OpenAI-compatible server, or Ollama)
study_app.py          STEP 2: both apps in one page, with a Flashcards | Questions switch (port 8000)
study_flashcards.py   the flashcard app (port 8000): Review tab + Batch -> bank tab + `bank` command
study_questions.py    the question app (port 8001): same tabs; imports study_flashcards.py
study_dedupe.py       duplicate checker: used while building banks, and runs on its own to clean them up
requirements.txt      pymupdf (recommended), pypdf (fallback), genanki (optional)
books/                YOUR PDFs go here (subfolders are fine)                    ┐
library/              the catalog and the cache made by catalog_books.py         │ never pushed to GitHub
failed_replies/       model replies that couldn't be used (the last 50)          │ (.gitignore)
backups/              bank files saved before a duplicate cleanup                ┘
docs/                 the static website (GitHub Pages)
  index.html            flashcards: reads every .csv in docs/cards/
  questions.html        questions (Practice + Practice test): reads every .csv in docs/questions/
  qcard.js, qcard.css   the question card, shared by the question app and the site
  bankload.js           finds and loads the bank files for both sites
  site.json             the subject of the books, so the site names itself after it (written by the apps)
  cards/, questions/    the banks (CSV) + index.json
```

**Contents:** [Setup](#setup) · [Step 1: catalog the books](#step-1-catalog-the-books) ·
[Step 2: the apps](#step-2-the-apps) · [Difficulty](#difficulty) · [Question types](#question-types) ·
[How writing and fact-checking work](#how-writing-and-fact-checking-work) · [Building the banks](#building-the-banks) ·
[Duplicates](#duplicates) · [The websites](#the-websites) · [Publishing](#publishing-on-github-pages) ·
[LLM settings](#llm-settings-and-thinking-mode) · [Troubleshooting](#troubleshooting)

---

## Setup

You need **Python 3.8 or newer** and an **OpenAI-compatible LLM server** (llama.cpp, LM Studio, vLLM, Ollama…).

```bash
cd path/to/pdf-study-bank
python3 -m venv .venv                  # once (Windows: python -m venv .venv)
source .venv/bin/activate              # every new terminal (Windows: .venv\Scripts\Activate.ps1)
pip install -r requirements.txt
```

- **pymupdf** is recommended. It extracts text, table of contents and printed page numbers quickly and cleanly, which matters for big textbooks.
- **pypdf** is the pure-Python fallback if `pymupdf` won't install on your system (in that case, delete the `pymupdf` line from `requirements.txt`; poppler's `pdftotext` is also used automatically if it is on your `PATH`). At least one of `pymupdf` or `pypdf` is needed.
- **genanki** is optional. It lets the local app export `.apkg` files. The `.txt` export, and the website's own `.apkg` export, work without it.

By default the apps look for an LLM at `http://localhost:18982`. Use `--llm http://host:port` to point at your server (for example `http://localhost:11434` for Ollama, `http://localhost:8080` for llama.cpp, or `http://localhost:1234` for LM Studio), or set it in the page's ⚙ Settings.

**Context size:** prompts carry up to about 9,000 characters of book text, plus instructions and room for the reply. Start the server with a context of **at least 8k tokens, preferably 16k** (llama.cpp: `-c 16384`).

## Step 1: catalog the books

You can do this either **from the browser** (start `python study_app.py`, click **📚 Books** in the header, drop in your PDFs, and click **Catalog books**) or **from the command line**:

![PDF Library dialog for uploading PDFs and editing categories](screenshots/books-dialog.png)

Create a `books/` folder (it is gitignored, so it isn't in a fresh clone) and copy your PDFs into it, then:

```bash
python catalog_books.py                                      # the first run reads everything; later runs only what's new
python catalog_books.py --exam "Certified Cat Butler exam"   # example: name your exam (used in the difficulty levels)
python catalog_books.py --subject "feline management"        # example: name the subject yourself (otherwise the LLM names it)
python catalog_books.py --books path/to/pdfs                 # read PDFs from another folder
```

It works in five stages. Each one is saved as it goes, so **you can stop it with Ctrl+C and run it again to carry on**.

1. **Extract.** It pulls out the text of every page. Running headers and footers are removed, words hyphenated across lines are rejoined, and lines are reflowed into paragraphs. Each book is then split into **chunks** of about 6,000 characters (about two to four pages). Chunks start at chapter and section starts when the PDF has a table of contents (bookmarks). A top-level index, contents or bibliography gets its own chunk and is skipped. This happens once per book: an unchanged PDF is never read again, a changed one is re-read, and a deleted one is dropped.
2. **Read.** One LLM call per chunk. The LLM writes a short title and a 2–4 sentence summary, lists the key terms and the abbreviations the text uses, and says whether the chunk is teaching material at all. Front matter, reference lists and blank pages are skipped.
3. **Categories.** From all the summaries, the LLM proposes about `--categories` (default 12) content areas. These are like the content domains of a certification exam, not one per book. It also names the subject, lists the kinds of content that recur (used as flashcard "Focus" options), and proposes 4–6 **question types** tailored to your books (which you can also add, edit, or delete in **📚 Books → Edit question types**). For a big library, it proposes categories for each part of the catalog and then merges them.
4. **Sort.** Every chunk gets a main category, plus a second one when a large part of it clearly belongs there too.
5. **Write.** It saves `library/catalog.json`, which the apps use, and `library/catalog.md`, a readable list of books, categories and which pages went where.

**Using your own categories.** By default, the program automatically generates exam-style categories from your books—for example, if you fed it cat-care manuals, it might produce categories like the ones below. If you'd rather use your own fixed list (such as the topic areas of an exam outline), put one per line in a text file as `Name` or `Name: description` (or paste them into **📚 Books → Edit categories**). Here is an example file:

```
Feeding Schedules and Bowl Diplomacy: portion control, 4 a.m. alarms and the visible-bottom crisis
Litter Box Engineering
Toy Physics: laser trajectories, feather wand pacing and prey-drive curves
Carrier Extraction Procedures
Body Language and Boundaries: slow blinks, tail geometry and belly-trap probabilities
```

```bash
python catalog_books.py --categories-file topics.txt     # every chunk is sorted into your categories
```

**Changing things later**

| You want to… | Run |
|---|---|
| add or remove books | put them in / take them out of `books/`, then `python catalog_books.py` (only new books are read) |
| have the LLM work out the categories again | `python catalog_books.py --recategorize` |
| rename or reword a category, or delete one | edit `"categories"` in `library/catalog.json`, then `python catalog_books.py --reassign` |
| fix a book's title | edit its `"title"` (and `"short"`) in `library/catalog.json`, and add `"title_source": "user"` so a re-read keeps it |
| check the extracted text before spending LLM time | `python catalog_books.py --extract-only`, then open the files in `library/text/` |
| see what's in the library | `python catalog_books.py --status` |
| use bigger or smaller chunks | `python catalog_books.py --rechunk --chunk-chars 9000` (the books are read again) |
| re-extract text from the PDFs (e.g. after installing PyMuPDF) | `python catalog_books.py --reextract` (the books are read again) |
| transcribe every page with a vision LLM (highest fidelity for math/tables) | `python catalog_books.py --vision-ocr all` (or set **Vision OCR** in **📚 Books**) |
| read faster on a server with parallel slots | `python catalog_books.py --workers 4` |

**How long it takes:** one LLM call per chunk. A 600-page textbook is about 200 chunks, so at 5–10 seconds a call that's roughly 20–30 minutes per book. The sorting stage adds one call per 20 chunks.

**Scanned books, tables & equations (Vision OCR):** When `pymupdf` is installed and your server is running a vision-capable model (such as Qwen-VL / Qwen3 multimodal, Gemma 3, or llama.cpp with `--mmproj`), cataloguing defaults to **Vision OCR: Smart** (`--vision-ocr smart`). It automatically detects scanned pages, tables, figures, and pages with garbled math, renders them as images, and asks the vision LLM to transcribe them (with LaTeX `$...$` equations and Markdown tables), caching each page in `library/text/`. You can switch to **All pages** (`--vision-ocr all`) for math-heavy textbooks or **Off** (`--vision-ocr off`) in **📚 Books** or on the CLI. If your loaded model is text-only, Vision OCR is skipped automatically with a single notice; for scanned PDFs with a text-only model, run `ocrmypdf in.pdf out.pdf` first.

## Step 2: the apps

```bash
python study_app.py                    # both apps in one page: http://localhost:8000
```

The **Flashcards | Questions** switch at the top left moves between the two apps. Each has:

- a **Review** tab, for generating a few cards or questions live and accepting, rejecting or editing them. Both apps can add accepted items directly to the CSV bank or export them to Anki (`.apkg`/`.txt`); Questions can also download `.csv` or open a printable quiz sheet + answer key.
- a **Batch → bank** tab, for building a large bank for the website in the background, with a **Check duplicates** button to review and clean up near-duplicates in the browser.

When your library has multiple books, a **Book filter** dropdown lets you generate from a single book. Formulas written with `$...$` or `$$...$$` render automatically via KaTeX in the browser (and convert to Anki's native `\(...\)` math on export). In `study_app.py`, **Practice site ↗** (`/site/`) previews the static website directly.

The topic chips are **your library's categories**. Hovering over one shows its description, how many chunks of book text it has, and how many have been used so far. A **custom topic** typed into the box is looked up in the books by keyword search. The cards are then written from the pages that search finds.

Either app also runs on its own: `python study_flashcards.py` (port 8000) or `python study_questions.py` (port 8001). The options for all three are `--port`, `--llm`, `--think`, and `--host` (default `0.0.0.0`, which makes the page reachable from other devices on your network). You can also manage PDFs and run cataloguing from the **📚 Books** button in the header; if you re-run `catalog_books.py` from the command line, a page reload picks up new books and categories.

## Difficulty

Cards and questions share one **scale from 1 to 10**, chosen with a two-handle range slider. `{subject}` and `{exam}` are filled in from the catalog.

| Level | Name | Written for |
|---|---|---|
| 1 | Basics | someone meeting {subject} for the first time |
| 2 | Fundamentals | a student in an introductory course |
| 3 | Student | an advanced student |
| 4 | Junior practitioner | an entry-level practitioner or technician |
| 5 | Practitioner | an experienced practitioner |
| 6 | Exam level | a candidate preparing for {exam} (`--exam`; otherwise "the professional certification exam in {subject}") |
| 7 | Senior specialist | exceptions, precise requirements, the assumptions behind formulas |
| 8 | Expert | exact values from tables, edge cases, the reasoning behind standards |
| 9 | Subspecialist | niche topics, deep theory, fine distinctions |
| 10 | Stumper | obscure but verifiable details from the text |

- **Review tab:** each topic's items are spread evenly over the range.
- **Batch tab:** every level in the range gets its own full set (topics × levels × count).
- Because items are written from the book text, high levels mean *harder questions about what the book says*, not facts from outside it. **Levels 7–10 still need careful review.** The descriptions live in `DIFFICULTY_SCALE` (`study_flashcards.py`) and `Q_FOCUS` (`study_questions.py`).

## Question types

Question types (the styles of multiple-choice questions to mix, such as definitions, applied scenarios, calculations, or case analysis) are **not hardcoded**—`catalog_books.py` proposes 4–6 question styles that fit your specific books during cataloguing, and you can add, edit, or delete them anytime in **📚 Books → Edit question types**. If no question types are defined, the model varies question styles automatically based on each book chunk.

## How writing and fact-checking work

### Writing: one chunk at a time

For each batch, the app picks the **least-used chunk** of the category. It goes through the category's main chunks first, then chunks where it is the second category, and breaks ties at random. The usage counts are kept in `library/usage.json`, separately for cards and questions. Over many batches, **every part of every book gets its turn**, instead of the model writing the same famous facts over and over.

The model gets the chunk's text with page markers, and is told which book, chapter and pages it comes from. It's instructed to use **only facts stated in that text**. For questions, the scenario may be invented, but the correct answer and the learning objective must come from the text. Every item records where it came from, e.g. `Feline Service Manual, pp. 41–44`, in the `source` column, and the chunk id in the `section` column.

### Step 1: check against the pages it came from

A second, separate model call (temperature 0) sees each new card or question next to the most relevant paragraphs of those pages. For each item it must:

1. **copy, word for word, the passage** that best addresses the question (up to 40 words), or leave it empty;
2. state whether that passage **agrees** with the answer: *yes*, *no*, *partly* or *unclear*;
3. give a one-sentence note.

**The app, not the model, decides the verdict:**

| Model's output | Verdict |
|---|---|
| a real quote + "yes" | ✓ **Supported** (the badge names the page: ✓ Book · p. 42) |
| a real quote + "no" or "partly" | ✗ **Contradicted** |
| a real quote + "unclear", or no quote | ? **Not in source** |
| a quote that **isn't actually in the pages** | ? **Not in source** ("The checker quoted text that isn't in the sources") |

Every quote is matched against the real page text (allowing for small differences in punctuation and spacing), so an invented quote verifies nothing. The quote is credited to the page it was found on. For **questions**, the check covers the correct answer together with the learning objective.

### Step 2: second look, across the whole library

Anything still "not in source" gets a second look. One model call writes search words for each item. The app then searches **every page of every book** with a keyword index (BM25), leaving out the pages already checked. It re-checks the item against the four best pages under the same rules. A fact from one book's chapter is often stated more plainly in another book, and this is where that gets found. If nothing settles it, the item stays **? Not in source**, and its details list what was searched.

### Step 3 (questions only): answer-key check

The model **answers each question again without seeing the key** (temperature 0). If it picks a different choice, the question is marked **⚠ Key disputed**, with the choice it picked and why. Before any checking, questions also pass structural checks: exactly one correct choice, distinct choices, and no concept question whose stem names its own answer. Choices are put in alphabetical (and numeric) order.

### Evidence links

In the local apps, every source in the evidence box is a link like `pdf/<book>#page=42`. It opens the PDF at that page in your browser. The website shows the book and page but no link, because the PDFs aren't published.

### What happens to each result

| | ✓ Supported | ? Not in source | ✗ Contradicted | ⚠ Key disputed (questions) |
|---|---|---|---|---|
| **Review tab** | Pending | Pending | moved to **Rejected** | moved to **Rejected** |
| **Batch → bank / `bank` command** | saved | saved, marked unverified | **left out** | **left out** |
| **Websites** | ✓ badge, quote + page | "?" badge | (not in bank) | (not in bank) |

Each default can be changed with the Review-tab and Batch-tab checkboxes, or with `--keep-contradicted` and `--keep-disputed`.

### The switches

| Setting (Review / Batch tab) | `bank` option | Turns off |
|---|---|---|
| Write cards/questions from the books | `--no-books` | the books altogether (model knowledge only; no fact-check) |
| Fact-check each … against its pages | `--no-check` | both fact-check passes |
| Search the other books for unconfirmed ones | `--no-extra-lookups` | the second look only |
| Check the answer key (questions) | `--no-key-check` | the blind re-solve |

### Limits

- **The checker is the same local model as the writer.** It catches many mistakes but can't guarantee an item is right.
- **The books can be wrong or out of date.** A "supported" card is only as current as your books. Regulations and limits in particular change between editions.
- **PDF text isn't perfect.** Equations, tables and figure labels often come out garbled, so questions built from them deserve a closer look. `--extract-only` shows you what the model sees.
- **A disputed key needs a human.** Sometimes the re-solve is wrong and the key is right.

## Building the banks

### Batch → bank tab

Pick categories (and optionally custom topics), question types, a **difficulty range**, the number of items per topic per level, and the check options. Then **Start building**. The build runs in the background, saves after every model call, and **only tops up what's missing**. Defaults: `docs/cards/cards.csv` and `docs/questions/questions.csv`.

### From the command line

```bash
python study_flashcards.py bank                                    # all categories, levels 3-6, 24 cards each
python study_flashcards.py bank --levels 6-8 --count 12
python study_questions.py bank --levels 4-6 --count 12             # all categories and question types
python study_questions.py bank --topics c02,litter --types calculation,methods --levels 6 --count 20
python study_questions.py bank --custom "belly trap probability"   # example: a topic found by searching the books
python study_flashcards.py bank --help                             # every option
```

| Option | Both | What it does |
|---|---|---|
| `--count N` | ✓ | target items per topic per level (cards: 24, questions: 12) |
| `--levels 6-9` | ✓ | difficulty levels: a range or a list (`3,5,6`); default `3-6` |
| `--topics "c02,litter"` | ✓ | only categories whose id or name matches (default: all categories) |
| `--custom "topic"` | ✓ | add a topic that is looked up in the books (repeatable) |
| `--types concept,scenario` | questions | question type keys from your catalog (default: all catalogued types, or automatic if none) |
| `--batch N` | ✓ | items requested per model call (cards: 8, max 20; questions: 4, max 8) |
| `--out path.csv` | ✓ | bank file |
| `--llm http://host:port`, `--model name` | ✓ | choose the LLM / model |
| `--max-tokens 16000` | ✓ | longer reply limit per call (default 8192) |
| `--think` | ✓ | allow the model's thinking mode |
| `--no-books`, `--no-check`, `--no-extra-lookups` | ✓ | the switches above |
| `--keep-contradicted` | ✓ | keep items a source contradicts |
| `--no-key-check`, `--keep-disputed` | questions | answer-key check switches |
| `--no-dedupe` | ✓ | don't skip near-duplicates of items already in the bank folder |

### The CSV files

Plain CSV, editable in a spreadsheet.

- **Cards:** `id, topic, level, front, back, extra, tags, source, created, check, evidence, check_source, check_url, section`
- **Questions:** `id, topic, level, qtype, stem, choice_a … choice_e, answer, explanation, why_a … why_e, objective, tags, source, created, check, evidence, check_source, check_url, key_check, key_pick, key_note, section`

`source` says which book pages the item was written from, `check_source` which page confirmed it, and `section` is the chunk id in `library/catalog.json`.

## Duplicates

No LLM is involved: items are compared by shared meaningful words and shared 3-letter pieces. Cards are weighted 55% question + 45% answer. Questions are weighted 45% learning objective + 35% correct answer + 20% scenario. The cutoffs are 0.55 for cards and 0.40 for questions. The abbreviations your books use, collected by `catalog_books.py`, are expanded first, so for example "CCB" matches "certified cat butler".

1. **While building banks**, new items that duplicate anything in the bank folder are skipped. The model is also shown a sample of the topic's existing items so it doesn't repeat them.
2. **In the Review tabs**, duplicates get an **≈ In bank** badge.
3. **Cleaning up existing banks:**

```bash
python study_dedupe.py                       # report only
python study_dedupe.py --interactive         # go through each pair and choose
python study_dedupe.py --apply               # remove every listed duplicate (the better-verified copy is kept)
```

A copy of every bank file is saved in `backups/` before anything is changed.

## The websites

To try them locally, click **Practice site ↗** in `study_app.py` (http://localhost:8000/site/), or run `cd docs && python -m http.server 8080` and open http://localhost:8080 (flashcards) or http://localhost:8080/questions.html (questions). The pages name themselves after your books' subject (from `docs/site.json`).

- **Flashcards (`index.html`):** pick categories and a difficulty range, draw cards, accept/reject/edit them, and export an `.apkg` (built in the browser) or an Anki `.txt`. "Only fact-checked (✓) cards" draws only supported cards.

![Flashcards view with difficulty slider, fact-check badges and verified book quote](screenshots/flashcards.png)

- **Questions (`questions.html`):** **Practice** mode, with explanations after each answer and To do / Correct / Incorrect / Flagged tabs. **Practice test** mode gives a set number of questions, optionally timed (default 90 s each), with no explanations until the end. You then get your score, a breakdown by category, question type and level, and every question with its explanation. Progress is saved in each visitor's browser.

![Practice questions view with choices, explanation, learning objective and fact-check evidence](screenshots/questions.png)

## Publishing on GitHub Pages

**Before you push: never publish your books.** `books/` and `library/` (which holds the full extracted text) are in `.gitignore`, so they stay on your computer. The banks in `docs/` contain short quotes as evidence and the material written from the books. Whether publishing that is OK depends on the books' copyright. If in doubt, keep the repository private, or use the site only locally.

```bash
git init && git add . && git commit -m "Study bank"
git branch -M main
git remote add origin https://github.com/<user>/<repo>.git
git push -u origin main
```

On GitHub: **Settings → Pages → Deploy from a branch → `main` / `/docs`**. Update `docs/MODEL.txt` with the model you used.

## LLM settings and thinking mode

Any OpenAI-compatible server works (llama.cpp, LM Studio, vLLM, SGLang, Ollama…), with a fallback to Ollama's own API. The default temperature is 0.7 for writing (adjustable in ⚙ Settings or with `--temperature`), 0.2 for proposing categories, and 0 for chunk reading, sorting and every check. Check the recommended temperature and sampling settings (`top_p`, `top_k`, etc.) for the specific model you are running—0.7 works well for most instruct models, but some models perform better at a different value (especially if you turn on `--think`).

**Thinking mode is off** in every request, turned off three ways so it works on any server: `/no_think`, `"chat_template_kwargs": {"enable_thinking": false}`, and `"think": false`. `--think` (on the apps, the `bank` commands and `catalog_books.py`) allows it again. Models that only think can't have it turned off, so use a hybrid or `-Instruct` model.

## Troubleshooting

- **"No book library yet" banner:** run `python catalog_books.py` (with PDFs in `books/`), then reload the page.
- **A book shows "most pages have no text":** it's scanned. OCR it first (see Step 1).
- **The text in `library/text/` looks scrambled** (columns mixed, words run together): install PyMuPDF (`pip install pymupdf`) and run `python catalog_books.py --reextract` to extract again.
- **Categories look wrong or too broad:** try `--recategorize --categories 15`, edit them by hand and `--reassign`, or give your own with `--categories-file`.
- **"LLM not reachable":** the server isn't running, or the address in ⚙ Settings / `--llm` is wrong.
- **"No usable questions in the model's reply":** the log says what was wrong, and the full reply is saved in `failed_replies/`. An occasional failure is normal and is retried. If failures are frequent, use fewer items per call or a larger `--max-tokens`, and check that the server's context size is at least 8k tokens.
- **"The model used up all N tokens without answering":** thinking mode is probably still on at the server.
- **The website shows no cards:** open it through `python -m http.server` (not from disk), with the CSVs in `docs/cards/` / `docs/questions/`.

---

*Built on the same apps, CSV bank format, duplicate checker and fact-check workflow as [rheum-flashcards-and-questions](https://github.com/jmsweng/rheum-flashcards-and-questions), adapted to work from local PDF textbooks instead of Wikipedia and PubMed.*
