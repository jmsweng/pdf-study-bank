#!/usr/bin/env python3
"""
LLM client shared by catalog_books.py and the study apps.

Works with any OpenAI-compatible server (llama.cpp, LM Studio, vLLM, SGLang, text-generation-webui,
Ollama /v1 ...) and falls back to Ollama's native API. Thinking mode (e.g. Qwen3's <think> step) is
switched off for every request unless THINKING is True (the --think option).

Also has the forgiving JSON reader used for every model reply.
"""

import json
import re
import urllib.error
import urllib.request

LLM_CANDIDATES = ["http://localhost:18982"]

# Thinking/reasoning mode (Qwen3 etc.) is off by default: it adds little for short cards and summaries
# and makes every call much slower. --think turns it back on.
THINKING = False


def user_agent():
    return "PDFStudyBank/1.0 (personal study tool)"


def http_json(url, payload=None, timeout=None, headers=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    if timeout is None:  # model calls on a local machine can be slow; plain lookups shouldn't hang
        timeout = 900 if data is not None else 30
    h = {"User-Agent": user_agent()}
    if data is not None:
        h["Content-Type"] = "application/json"
    if headers:
        h.update(headers)
    req = urllib.request.Request(url, data=data, headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


# ----------------------------------------------------------------------------
# LLM client (OpenAI-compatible, with Ollama fallback)
# ----------------------------------------------------------------------------
def normalize_base(base):
    base = (base or "").strip().rstrip("/")
    if base and not base.startswith("http"):
        base = "http://" + base
    for suffix in ("/v1/chat/completions", "/v1", "/api/chat", "/api"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    return base


def list_models(base):
    base = normalize_base(base)
    try:
        d = http_json(base + "/v1/models", timeout=4)
        models = [m.get("id") for m in d.get("data", []) if m.get("id")]
        if models:
            return models
    except Exception:
        pass
    try:
        d = http_json(base + "/api/tags", timeout=4)
        return [m.get("name") for m in d.get("models", []) if m.get("name")]
    except Exception:
        pass
    return []


def ping(base):
    base = normalize_base(base)
    for path in ("/v1/models", "/api/tags", "/health"):
        try:
            http_json(base + path, timeout=2)
            return True
        except urllib.error.HTTPError as e:
            if e.code < 500:  # server is there, endpoint just differs
                return True
        except Exception:
            continue
    return False


def detect_llm(preferred=None):
    cands = ([preferred] if preferred else []) + LLM_CANDIDATES
    for c in cands:
        if c and ping(c):
            return normalize_base(c)
    return None


def no_think(messages):
    """Add Qwen3's '/no_think' soft switch to the last user message (other models ignore it).
    Handles both plain string content and multimodal list content (vision messages)."""
    out = [dict(m) for m in messages]
    for m in reversed(out):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                parts = [dict(p) if isinstance(p, dict) else p for p in c]
                for p in reversed(parts):
                    if isinstance(p, dict) and p.get("type") == "text":
                        if "/no_think" not in (p.get("text") or ""):
                            p["text"] = (p.get("text") or "").rstrip() + "\n\n/no_think"
                        break
                else:
                    parts.append({"type": "text", "text": "/no_think"})
                m["content"] = parts
            elif isinstance(c, str) and "/no_think" not in c:
                m["content"] = c.rstrip() + "\n\n/no_think"
            break
    return out


def _to_ollama_messages(messages):
    """Convert OpenAI multimodal content lists into Ollama's {content, images} format."""
    out = []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            out.append(m)
            continue
        texts, imgs = [], []
        for p in c:
            if not isinstance(p, dict):
                continue
            if p.get("type") == "text":
                texts.append(p.get("text") or "")
            elif p.get("type") == "image_url":
                url = (p.get("image_url") or {}).get("url") or ""
                if ";base64," in url:
                    imgs.append(url.split(";base64,", 1)[1])
        nm = {"role": m.get("role", "user"), "content": "\n".join(texts)}
        if imgs:
            nm["images"] = imgs
        out.append(nm)
    return out


def _post_with_fallback(url, payload, extras):
    """POST payload+extras; if the server rejects the extra fields (HTTP 400/422), retry without them."""
    try:
        return http_json(url, {**payload, **extras})
    except urllib.error.HTTPError as e:
        if extras and e.code in (400, 422):
            return http_json(url, payload)
        raise


def chat(base, model, messages, temperature=0.7, max_tokens=8192, think=None):
    """Chat with an OpenAI-compatible server (falls back to Ollama's native API).

    Thinking/reasoning mode is OFF unless think=True (or THINKING is True). It is turned off three
    ways, because local servers differ in what they honour:
      * '/no_think' appended to the prompt (Qwen3's own switch, works on any server)
      * "chat_template_kwargs": {"enable_thinking": false}  (llama.cpp, vLLM, SGLang, LM Studio)
      * "think": false  (Ollama)
    """
    think = THINKING if think is None else think
    base = normalize_base(base)
    if not think:
        messages = no_think(messages)
    payload = {
        "model": model or "local-model",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    extras = {} if think else {"chat_template_kwargs": {"enable_thinking": False}, "think": False}
    try:
        d = _post_with_fallback(base + "/v1/chat/completions", payload, extras)
        choice = (d.get("choices") or [{}])[0] or {}
        msg = choice.get("message") or {}
        text = msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or ""
        if not text.strip():
            why = choice.get("finish_reason")
            if why == "length":
                raise RuntimeError(f"The model used up all {max_tokens} tokens without answering. "
                                   "Raise max_tokens, or check that thinking mode is really off on the LLM server.")
            raise RuntimeError(f"The LLM returned an empty reply (finish_reason={why!r}).")
        return text
    except urllib.error.HTTPError as e:
        if e.code != 404:
            body = e.read().decode("utf-8", "ignore")[:400]
            raise RuntimeError(f"LLM returned HTTP {e.code}: {body}")
    # Ollama native fallback
    d = _post_with_fallback(base + "/api/chat", {
        "model": model, "messages": _to_ollama_messages(messages), "stream": False,
        "options": {"temperature": temperature, "num_predict": max_tokens},
    }, {} if think else {"think": False})
    text = (d.get("message") or {}).get("content") or ""
    if not text.strip():
        raise RuntimeError("The LLM returned an empty reply.")
    return text


def chat_vision(base, model, prompt, image_b64, mime="image/jpeg", system=None, temperature=0.0, max_tokens=4096, think=None):
    """Send an image + prompt to a vision-capable OpenAI-compatible server (or Ollama).
    Works with Qwen-VL / Qwen3 multimodal, Gemma 3, Llama-Vision, etc."""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{image_b64}"}},
            {"type": "text", "text": prompt},
        ],
    })
    return chat(base, model, messages, temperature=temperature, max_tokens=max_tokens, think=think)


def _loads(s):
    """json.loads that forgives what local models often write: real line breaks inside strings
    (strict=False) and trailing commas before ] or }."""
    try:
        return json.loads(s, strict=False)
    except ValueError:
        return json.loads(re.sub(r",\s*([\]}])", r"\1", s), strict=False)


def _top_objects(text):
    """Every complete top-level {...} object in text, found by matching braces (aware of strings), so one
    broken item or a reply cut off at the token limit doesn't lose the others."""
    out, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = depth > 0
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                try:
                    obj = _loads(text[start:i + 1])
                except ValueError:
                    continue
                if isinstance(obj, dict):
                    out.append(obj)
    return out


def json_items(raw, keys=("questions", "cards", "flashcards", "items", "results")):
    """A model reply -> list of JSON objects. Tries the whole array first, then salvages item by item."""
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S | re.I)
    text = re.sub(r"```(?:json)?", "", text)
    a, b = text.find("["), text.rfind("]")
    if a != -1 and b > a:
        try:
            data = _loads(text[a:b + 1])
            if isinstance(data, list) and data and all(isinstance(x, dict) for x in data):
                return data
        except ValueError:
            pass
    items = []
    for obj in _top_objects(text):
        inner = next((obj[k] for k in keys if isinstance(obj.get(k), list)), None)
        items += [x for x in inner if isinstance(x, dict)] if inner is not None else [obj]
    return items


def _json_array(raw):
    return json_items(raw)



def json_objects(raw):
    """Every complete top-level JSON object in a model reply (for replies that should be one object)."""
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S | re.I)
    return _top_objects(re.sub(r"```(?:json)?", "", text))
