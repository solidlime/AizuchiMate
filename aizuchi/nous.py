from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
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


@dataclass(frozen=True)
class RecallItem:
    kind: str  # "memory" | "wiki"
    id: str
    title: str = ""
    text: str = ""
    score: float = 0.0
    date: str = ""  # JST "YYYY-MM-DD" or ""
    source: str = ""


JST = timezone(timedelta(hours=9))
DEFAULT_RECALL_TOP_K = 5
RECALL_TOP_K_MAX = 20
RECALL_MAX_CHARS = 1500
MEMORY_TEXT_MAX = 240
WIKI_TEXT_MAX = 200
RRF_K = 60


def _coerce_dt(value) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day)
    else:
        raw = str(value).strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=JST)
    return dt


def _is_date_only(value) -> bool:
    if isinstance(value, datetime):
        return False
    if isinstance(value, date):
        return True
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(value).strip()))


def _bounds(date_from, date_to) -> tuple[datetime | None, datetime | None]:
    lo = hi = None
    for value, is_to in ((date_from, False), (date_to, True)):
        if value is None:
            continue
        try:
            dt = _coerce_dt(value)
        except Exception as exc:
            LOG.warning("nous recall bad date bound: %s", type(exc).__name__)
            continue
        if _is_date_only(value):
            if is_to:
                dt = dt.replace(hour=23, minute=59, second=59, microsecond=999999)
            else:
                dt = dt.replace(hour=0, minute=0, second=0, microsecond=0)
        if is_to:
            hi = dt
        else:
            lo = dt
    return lo, hi


def _jst_date(dt: datetime) -> str:
    return dt.astimezone(JST).strftime("%Y-%m-%d")


def _search_payload(settings: dict, query: str, mode: str, timeout: float | None) -> dict | None:
    url = (
        f"{settings['url']}/api/search/{settings['persona']}"
        f"?q={quote(query)}&limit=100&mode={quote(mode)}"
    )
    try:
        resp = httpx.get(
            url,
            headers=_headers(settings["api_key"]),
            timeout=_timeout(timeout if timeout is not None else 2.5),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"http:{resp.status_code}")
        data = resp.json()
        if not isinstance(data, dict):
            raise RuntimeError("bad_payload")
        return data
    except Exception as exc:
        LOG.warning("nous recall failed: %s", type(exc).__name__)
        return None


def _wiki_updates(settings: dict, timeout: float | None) -> dict[str, datetime] | None:
    try:
        resp = httpx.get(
            f"{settings['url']}/api/wiki/{settings['persona']}",
            headers=_headers(settings["api_key"]),
            timeout=_timeout(timeout if timeout is not None else 2.5),
        )
        if resp.status_code != 200:
            raise RuntimeError(f"http:{resp.status_code}")
        data = resp.json()
    except Exception as exc:
        LOG.warning("nous recall failed: %s", type(exc).__name__)
        return None
    entries = data
    if isinstance(data, dict):
        entries = []
        for key in ("wiki", "items", "results", "pages"):
            if isinstance(data.get(key), list):
                entries = data[key]
                break
    if not isinstance(entries, list):
        return None
    out: dict[str, datetime] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        slug = entry.get("slug") or entry.get("id")
        updated = entry.get("updated")
        if not slug or not updated:
            continue
        try:
            out[str(slug)] = _coerce_dt(updated).astimezone(JST)
        except Exception:
            continue
    return out


def _as_float(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _collect_items(
    settings: dict,
    payload: dict,
    top_k: int,
    date_from,
    date_to,
    include_wiki: bool,
    timeout: float | None,
) -> list[RecallItem]:
    lo, hi = _bounds(date_from, date_to)
    ranged = lo is not None or hi is not None

    memories: list[RecallItem] = []
    for entry in payload.get("results") or []:
        if not isinstance(entry, dict):
            continue
        mem = entry.get("memory")
        if not isinstance(mem, dict):
            continue
        text = str(mem.get("content") or "")
        key = str(mem.get("key") or "")
        if not text and not key:
            continue
        date_str = ""
        created = mem.get("created_at")
        if created:
            try:
                created_dt = _coerce_dt(created)
            except Exception:
                created_dt = None
            if created_dt is not None:
                if ranged and (
                    (lo is not None and created_dt < lo)
                    or (hi is not None and created_dt > hi)
                ):
                    continue
                date_str = _jst_date(created_dt)
            elif ranged:
                continue
        elif ranged:
            continue
        memories.append(
            RecallItem(
                kind="memory",
                id=key,
                text=text,
                score=_as_float(entry.get("score")),
                date=date_str,
                source=str(entry.get("source") or "memory"),
            )
        )

    wikis: list[RecallItem] = []
    if include_wiki:
        updates = _wiki_updates(settings, timeout) if ranged else None
        for entry in payload.get("wiki") or []:
            if not isinstance(entry, dict):
                continue
            slug = str(entry.get("slug") or "")
            if not slug:
                continue
            date_str = ""
            if ranged:
                if updates is None or slug not in updates:
                    continue
                updated = updates[slug]
                if (lo is not None and updated < lo) or (hi is not None and updated > hi):
                    continue
                date_str = _jst_date(updated)
            wikis.append(
                RecallItem(
                    kind="wiki",
                    id=slug,
                    title=str(entry.get("title") or ""),
                    text=str(entry.get("excerpt") or ""),
                    score=_as_float(entry.get("score")),
                    date=date_str,
                    source=str(entry.get("source") or "wiki"),
                )
            )

    ranked: list[RecallItem] = []
    seen: set[tuple[str, str]] = set()
    for group in (memories, wikis):
        for rank, item in enumerate(group, 1):
            dedup_key = (item.kind, item.id or item.text)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            ranked.append(
                RecallItem(
                    kind=item.kind,
                    id=item.id,
                    title=item.title,
                    text=item.text,
                    score=1.0 / (RRF_K + rank),
                    date=item.date,
                    source=item.source,
                )
            )
    ranked.sort(key=lambda item: item.score, reverse=True)
    k = max(0, int(top_k))
    return ranked[:k]


def search(
    query: str,
    *,
    top_k: int = 5,
    mode: str = "hybrid",
    date_from: datetime | str | date | None = None,
    date_to: datetime | str | date | None = None,
    include_wiki: bool = True,
    timeout: float | None = None,
) -> list[RecallItem]:
    settings = _settings()
    query = (query or "").strip()
    if settings is None or not query:
        return []
    payload = _search_payload(settings, query, mode, timeout)
    if payload is None or "results" not in payload:
        return []
    return _collect_items(
        settings, payload, top_k, date_from, date_to, include_wiki, timeout
    )


def _recall_top_k() -> int:
    raw = os.environ.get("AIZUCHI_RECALL_TOP_K", "").strip()
    if not raw:
        return DEFAULT_RECALL_TOP_K
    try:
        value = int(raw)
    except ValueError:
        LOG.warning("invalid AIZUCHI_RECALL_TOP_K: using %d", DEFAULT_RECALL_TOP_K)
        return DEFAULT_RECALL_TOP_K
    return max(1, min(RECALL_TOP_K_MAX, value))


def _format_item(item: RecallItem) -> str:
    text = " ".join(item.text.split())
    if item.kind == "memory":
        return f"- [memory {item.date}] {text[:MEMORY_TEXT_MAX]} ({item.id})"
    return (
        f"- [wiki {item.date}] {item.title} [{item.id}] "
        f"{text[:WIKI_TEXT_MAX]}"
    )


def recall(
    query: str,
    limit: int | None = None,
    *,
    mode: str = "hybrid",
    date_from: datetime | str | date | None = None,
    date_to: datetime | str | date | None = None,
    include_wiki: bool = True,
) -> str:
    settings = _settings()
    query = (query or "").strip()
    if settings is None or not query:
        return ""
    payload = _search_payload(settings, query, mode, None)
    if payload is None:
        return ""
    if "results" not in payload:
        # Backward compat: legacy Nous servers / fakes only return "injection".
        injection = payload.get("injection")
        return injection if isinstance(injection, str) else ""
    top_k = _recall_top_k() if limit is None else max(1, int(limit))
    items = _collect_items(
        settings, payload, top_k, date_from, date_to, include_wiki, None
    )
    lines: list[str] = []
    total = 0
    for item in items:
        line = _format_item(item)
        if lines and total + len(line) + 1 > RECALL_MAX_CHARS:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)
