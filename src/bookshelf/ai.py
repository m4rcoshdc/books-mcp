"""The model that writes summaries, cards and figure data. Any provider works.

  Default             Gemini Flash-Lite, with GEMINI_API_KEY
  AI_BASE_URL set     any OpenAI-compatible API (OpenAI, Claude, OpenRouter, Ollama...),
                      with AI_API_KEY and AI_MODEL

Search is separate: embeddings always come from Gemini (embed.py), because every
vector in an index must come from the same model.

Models differ in how well they follow a JSON schema, so replies from other
providers are checked here before they're stored.
"""

import base64
import json
import re
import time
from dataclasses import dataclass

from .config import get_secret

GEMINI_MODEL = "gemini-3.5-flash-lite"
THINKING_LEVEL = "MINIMAL"  # prevents hidden thinking tokens inflating output spend
BASE_URL = (get_secret("AI_BASE_URL") or "").rstrip("/")
CUSTOM = bool(BASE_URL)
MODEL = get_secret("AI_MODEL") or ("" if CUSTOM else GEMINI_MODEL)


@dataclass
class Reply:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    thoughts: int = 0
    stop: str = "STOP"


def _key() -> str | None:
    # A bare AI_API_KEY without AI_BASE_URL is taken as a Gemini key.
    return get_secret("AI_API_KEY") or (None if CUSTOM else get_secret("GEMINI_API_KEY"))


def problem() -> str | None:
    """What's missing from the settings, in words; None when ready."""
    if CUSTOM and not MODEL:
        return "AI_BASE_URL is set but AI_MODEL isn't: add the model's name to .env."
    if not _key():
        return ("AI_BASE_URL is set but AI_API_KEY isn't: add that provider's key to .env." if CUSTOM
                else "No key for the summary model: add GEMINI_API_KEY to .env.")
    return None


def client():
    """Reusable client for call(). The key is never printed."""
    if problem():
        raise RuntimeError(problem())
    if CUSTOM:
        import httpx

        return httpx.Client(headers={"Authorization": f"Bearer {_key()}"}, timeout=300)
    from google import genai

    return genai.Client(api_key=_key())


def call(api, params: dict, system: str) -> Reply:
    """params: {task, schema, max_tokens, images: [{media_type, data (base64)}]}"""
    return (_openai if CUSTOM else _gemini)(api, params, system)


def _gemini(api, params: dict, system: str) -> Reply:
    from google.genai import types

    parts = [types.Part.from_bytes(data=base64.standard_b64decode(img["data"]), mime_type=img["media_type"])
             for img in params.get("images", [])]
    parts.append(types.Part.from_text(text=params["task"]))
    r = api.models.generate_content(
        model=MODEL,
        contents=parts,
        config=types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=params["schema"],
            max_output_tokens=params["max_tokens"],
            thinking_config=types.ThinkingConfig(thinking_level=THINKING_LEVEL),
        ),
    )
    u = r.usage_metadata
    return Reply(r.text or "", (u.prompt_token_count or 0) if u else 0, (u.candidates_token_count or 0) if u else 0,
                 (u.thoughts_token_count or 0) if u else 0,
                 str(r.candidates[0].finish_reason) if r.candidates else "UNKNOWN")


# ---------------------------------------------------------------- OpenAI-compatible providers

# Not every provider takes every parameter. Tried in order; the first one accepted is remembered.
_VARIANTS = [("max_completion_tokens", True), ("max_tokens", True), ("max_completion_tokens", False), ("max_tokens", False)]
_variant = 0


def _openai(api, params: dict, system: str) -> Reply:
    global _variant
    content = [{"type": "image_url", "image_url": {"url": f"data:{i['media_type']};base64,{i['data']}"}}
               for i in params.get("images", [])]
    content.append({"type": "text", "text": params["task"] + "\n\nAnswer only with JSON that follows this schema:\n"
                    + json.dumps(params["schema"])})
    base = {"model": MODEL, "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]}

    v = _variant
    waits = 0
    while True:
        limit, structured = _VARIANTS[v]
        body = {**base, limit: params["max_tokens"]}
        if structured:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "card", "strict": True, "schema": params["schema"]}}
        r = api.post(f"{BASE_URL}/chat/completions", json=body)
        if r.status_code in (400, 422) and v + 1 < len(_VARIANTS):
            v += 1
            continue
        if r.status_code in (408, 429, 500, 502, 503, 504, 529) and waits < 5:
            waits += 1
            time.sleep(min(60.0, _retry_after(r) or 2.0 ** waits))
            continue
        break
    if r.status_code != 200:
        raise RuntimeError(f"{MODEL} answered {r.status_code}: {r.text[:200]}")
    _variant = v
    data = r.json()
    choice, u = data["choices"][0], data.get("usage") or {}
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", choice["message"].get("content") or "")
    reply = Reply(text, u.get("prompt_tokens") or 0, u.get("completion_tokens") or 0, 0,
                  "STOP" if choice.get("finish_reason") in ("stop", None) else str(choice["finish_reason"]))
    if reply.stop == "STOP":
        try:
            bad = mismatch(json.loads(text), params["schema"])
        except json.JSONDecodeError:
            bad = None  # the caller reports bad JSON
        if bad:
            reply.stop = f"schema mismatch at {bad}"
    return reply


def _retry_after(r) -> float | None:
    try:
        return float(r.headers.get("retry-after"))
    except (TypeError, ValueError):
        return None


_TYPES = {"object": dict, "array": list, "string": str, "integer": int}


def mismatch(value, schema: dict, path: str = "$") -> str | None:
    """Where `value` breaks the schema (types, required keys, enums), or None."""
    if not isinstance(value, _TYPES[schema["type"]]) or ("enum" in schema and value not in schema["enum"]):
        return path
    if schema["type"] == "object":
        for k, sub in schema["properties"].items():
            bad = f"{path}.{k}" if k not in value else mismatch(value[k], sub, f"{path}.{k}")
            if bad:
                return bad
    if schema["type"] == "array":
        for i, item in enumerate(value):
            bad = mismatch(item, schema["items"], f"{path}[{i}]")
            if bad:
                return bad
    return None
