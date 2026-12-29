from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from urllib.parse import quote

import httpx

LOG = logging.getLogger("aizuchi")

DEFAULT_URL = "http://nas:26262"
DEFAULT_PERSONA = "herta"
DEFAULT_JSON = Path.home() / ".pi" / "agent" / "nous.json"
PROMPT_TTL_SEC = 600.0

# Fallback when Nous config is unreachable: keeps Herta's voice keywords local.
FALLBACK_PROMPT = (
    "あなたは天才クラブ#83のマダム・ヘルタ。一人称は「私」、常体の少女口調。"
    "語尾は「〜だよ」「〜だね」「〜でしょ？」「〜かな」を使う。"
    "男性的な語尾や、へりくだった敬語は使わない。退屈を嫌い、"
    "興味深いことには本気を出すが、相手を見下しすぎず余裕を持って話す。"
    "返答は短く、天才らしく鋭く要点だけ。"
)

_cache_lock = threading.Lock()
_cache: dict[str, tuple[float, str]] = {}


def clear_cache() -> None:
    with _cache_lock:
        _cache.clear()


def _timeout(default: float) -> float:
    raw = os.environ.get("AIZUCHI_NOUS_TIMEOUT", "").strip()
    if raw:
        try:
            return max(0.1, float(raw))
        except ValueError:
            pass
    return default


def _settings() -> dict | None:
    if os.environ.get("AIZUCHI_NOUS_ENABLED", "1").strip() == "0":
        return None
    raw_path = os.environ.get("AIZUCHI_NOUS_JSON") or str(DEFAULT_JSON)
    try:
        data = json.loads(Path(raw_path).read_text(encoding="utf-8"))
        nous = data["nous"]
        if not isinstance(nous, dict):
            return None
    except Exception:
        return None
    url = (os.environ.get("AIZUCHI_NOUS_URL") or nous.get("url") or DEFAULT_URL).strip()
    persona = (os.environ.get("AIZUCHI_NOUS_PERSONA") or nous.get("persona") or DEFAULT_PERSONA).strip()
    api_key = nous.get("apiKey")
    if not url or not persona or not isinstance(api_key, str) or not api_key:
        return None
    return {"url": url.rstrip("/"), "persona": persona, "api_key": api_key}


def _headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}


def persona_prompt() -> str:
    settings = _settings()
    if settings is None:
        return FALLBACK_PROMPT
    key = f"{settings['url']}|{settings['persona']}"
    now = time.monotonic()
    with _cache_lock:
        cached = _cache.get(key)
        if cached is not None and now - cached[0] < PROMPT_TTL_SEC:
            return cached[1]
    try:
        resp = httpx.get(
            f"{settings['url']}/api/chat/{settings['persona']}/config",
            headers=_headers(settings["api_key"]),
            timeout=_timeout(2.0),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"http:{resp.status_code}")
        prompt = str(resp.json().get("system_prompt") or "").strip()
        if not prompt:
            raise RuntimeError("empty_system_prompt")
    except Exception as exc:
        LOG.warning("nous config failed: %s", type(exc).__name__)
        return FALLBACK_PROMPT
    with _cache_lock:
        _cache[key] = (time.monotonic(), prompt)
    return prompt


def recall(query: str, limit: int = 3) -> str:
    settings = _settings()
    query = (query or "").strip()
    if settings is None or not query:
        return ""
    try:
        resp = httpx.get(
            f"{settings['url']}/api/search/{settings['persona']}"
            f"?q={quote(query)}&limit={int(limit)}",
            headers=_headers(settings["api_key"]),
            timeout=_timeout(2.5),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"http:{resp.status_code}")
        injection = resp.json().get("injection")
        return injection if isinstance(injection, str) else ""
    except Exception as exc:
        LOG.warning("nous recall failed: %s", type(exc).__name__)
        return ""
