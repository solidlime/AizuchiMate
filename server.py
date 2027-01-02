from __future__ import annotations

import asyncio
import inspect
import json
from collections import deque
import logging
import math
import mimetypes
import os
import queue
import re
import tempfile
import threading
import time
import wave
from datetime import datetime
from urllib.parse import quote, urlsplit
from pathlib import Path

import httpx
import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from aizuchi.aec import EchoCanceller
from aizuchi.audio import (
    DEFAULT_VAD_THRESHOLD,
    FRAME_SEC,
    SAMPLE_RATE,
    TurnDetector,
    pcm16_to_float32,
    resample_to_16k,
    rms,
)
from aizuchi import attachments as attach
from aizuchi import nous, task_store, voices
from aizuchi.acting import acting_available, close_acting_tagger, get_acting_tagger
from aizuchi.compact import history_tokens, maybe_compact
from aizuchi.maai_bc import BcGate, MaaiBcEngine, interpret_to_bc
from aizuchi.text_bc import (
    PartialAudioBuffer,
    env_float_guarded,
    get_text_bc_model,
    model_files_present,
    normalize_text,
    partial_stt_loop,
    resolve_text_bc,
    usable_partial_text,
)
from aizuchi.tts import AUDIO_DIR, list_tts_backends, split_sentences, get_tts
from aizuchi.subagent import PiSubagentPool

ROOT = Path(__file__).resolve().parent
STATIC_DIR = ROOT / "static"
CLIPS_DIR = ROOT / "clips"
SESSIONS_DIR = ROOT / "data" / "sessions"
AUTH_PATH = Path(
    os.environ.get("AIZUCHI_AUTH_JSON")
    or (Path.home() / ".pi" / "agent" / "auth.json")
)
CLIP_RE = re.compile(r"^C([1-9]|1[0-6])\.wav$")
_ENDPOINT_HOLD_TRAIL_RE = re.compile(r"[\s、。，,.．！!？?…‥・「」『』（）()]+$")
_ENDPOINT_HOLD_SUFFIX_RE = re.compile(
    r"(?:なんだけど|んだけど|だけど|けれども|けれど|けど|ですが|ますが|"
    r"のに|ので|(?<!だ)から|くて|だし|たら|なら|れば|とか|"
    r"[うるただくすつむぶぐぬ]って)$"
)
VALID_BC_CODES = {f'C{i}' for i in range(1, 17)}
# Spoken text of clips/C1..C16.wav (keep in sync with scripts/make_bc_clips.py).
BC_TEXTS = {
    "C1": "うん。", "C2": "ふうん。", "C3": "へえ。", "C4": "ああ。",
    "C5": "うーん。", "C6": "うんうん。", "C7": "そうだね。", "C8": "あっ。",
    "C9": "なるほど。", "C10": "そっか。", "C11": "任せて。",
    "C12": "たしかに。", "C13": "おー。", "C14": "え、そうなんだ。",
    "C15": "あ、そうだった。", "C16": "えっと。",
}
AUDIO_RE = re.compile(r"^[A-Za-z0-9_.-]+\.wav$")
AVATAR_PERSONA_RE = re.compile(r"^[A-Za-z0-9_-]+$")
SYSTEM_PROMPT = (
    "音声会話。返答は1〜2文の口語。箇条書き・Markdown・絵文字・括弧の補足は禁止。"
    "聞き取れない/曖昧なら聞き返す。"
    "参照コンテキストは自然に必要な分だけ触れ、列挙・読み上げしない。"
)
LOG = logging.getLogger("aizuchi")
LOG.setLevel(logging.INFO)

app = FastAPI(title="AizuchiMate")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)
CLIPS_DIR.mkdir(parents=True, exist_ok=True)


DATA_DIR = ROOT / "data"
SETTINGS_PATH = DATA_DIR / "settings.json"
CONVERSATION_PATH = DATA_DIR / "conversation.json"
CONV_LOG_MAX = 300
DEFAULT_ASSISTANT_NAME = "ヘルタ"
REPORT_SILENCE_SEC = 0.8
_settings_lock = threading.Lock()


def _conv_store() -> Path | None:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    return CONVERSATION_PATH


ATTACH_DIR = DATA_DIR / "attachments"


def _attach_store() -> Path | None:
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    return ATTACH_DIR


def _load_settings() -> dict:
    try:
        data = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def get_assistant_name() -> str:
    raw = _load_settings().get("assistant_name")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()[:30]
    return DEFAULT_ASSISTANT_NAME


def get_acting_tags_enabled() -> bool:
    raw = _load_settings().get("acting_tags")
    return raw if isinstance(raw, bool) else True


def _settings_payload() -> dict:
    return {
        "assistant_name": get_assistant_name(),
        "acting_tags": get_acting_tags_enabled(),
        "acting_available": acting_available(),
    }


@app.get("/api/settings")
async def get_settings():
    return _settings_payload()


@app.post("/api/settings")
async def post_settings(payload: dict):
    if not isinstance(payload, dict):
        payload = {}
    has_name = "assistant_name" in payload
    has_acting = "acting_tags" in payload
    if not has_name and not has_acting:
        raise HTTPException(status_code=400, detail="assistant_name or acting_tags is required")
    name = None
    if has_name:
        raw = payload.get("assistant_name")
        if not isinstance(raw, str):
            raise HTTPException(status_code=400, detail="assistant_name must be a string")
        name = raw.strip()
        if not 1 <= len(name) <= 30 or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in name):
            raise HTTPException(status_code=400, detail="assistant_name invalid")
    acting_tags = None
    if has_acting:
        raw_acting = payload.get("acting_tags")
        if not isinstance(raw_acting, bool):
            raise HTTPException(status_code=400, detail="acting_tags must be a boolean")
        acting_tags = raw_acting
    with _settings_lock:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        data = _load_settings()
        if name is not None:
            data["assistant_name"] = name
        if acting_tags is not None:
            data["acting_tags"] = acting_tags
        tmp = SETTINGS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(SETTINGS_PATH)
    return _settings_payload()


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/clips/{name}")
async def get_clip(name: str):
    if not CLIP_RE.match(name):
        raise HTTPException(status_code=404)
    path = CLIPS_DIR / name
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="audio/wav")


@app.get("/audio/{name}")
async def get_audio(name: str):
    if not AUDIO_RE.match(name):
        raise HTTPException(status_code=404)
    path = AUDIO_DIR / name
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="audio/wav")


def _avatar_persona_dir(persona: str) -> Path:
    if not AVATAR_PERSONA_RE.match(persona):
        raise HTTPException(status_code=404)
    root = Path(os.environ.get("AVATAR_DIR") or (ROOT / "vendor" / "avatar"))
    base = (root / persona).resolve()
    if not base.is_relative_to(root.resolve()):
        raise HTTPException(status_code=400)
    return base


@app.get("/api/chat/{persona}/avatar/manifest")
async def get_avatar_manifest(persona: str):
    path = _avatar_persona_dir(persona) / "manifest.json"
    if not path.is_file():
        raise HTTPException(status_code=404)
    return FileResponse(path, media_type="application/json")


@app.get("/api/chat/{persona}/avatar/files/{path:path}")
async def get_avatar_file(persona: str, path: str):
    base = _avatar_persona_dir(persona)
    if (
        not path
        or "\\" in path
        or "\x00" in path
        or path.startswith("/")
        or ".." in Path(path).parts
    ):
        raise HTTPException(status_code=400)
    target = (base / path).resolve()
    if not target.is_relative_to(base):
        raise HTTPException(status_code=400)
    if not target.is_file():
        raise HTTPException(status_code=404)
    media_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
    return FileResponse(target, media_type=media_type)


from aizuchi.stt import (
    SttResult,
    _env_float,
    close_stt,
    preload_stt,
    transcribe,
    transcribe_partial,
)  # noqa: F401  (re-exported)


# --- LLM (LiteLLM via httpx, key read at runtime) ---
DEFAULT_LLM_MODEL = "opencode-go/deepseek-v4.1-flash"
class LLMGenerationError(RuntimeError):
    """Raised when the LLM cannot produce usable speech text."""
DELEGATE_TOOL = {
    "type": "function",
    "function": {
        "name": "delegate_task",
        "description": "調査・検索・PC作業をバックグラウンドのサブエージェント(pi CLI)に依頼する。action で操作を選ぶ: submit は task+timeout_sec 必須、cancel/ack は task_id 必須、steer は実行中タスクへ追加指示（task_id+task）、status は状況確認（task_id 省略で全件）、search はログ検索（query）、list は引数不要。submit のときは会話の流れに合った自然な一言を添えてもよいし、必要なら前置きなしで直接呼んでもよい。定型句を繰り返さない。結果は後で自動的に届き、あなたがユーザーに要約して報告する。",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["submit", "cancel", "ack", "list", "steer", "status", "search"],
                    "default": "submit",
                    "description": "submit=新しい依頼（task+timeout_sec 必須）、cancel=中止（task_id）、ack=報告済みにして状況一覧から消す（task_id、'*' で全件）、list=状態確認（ログのみ）、steer=実行中タスクへの追加指示（task_id+task）、status=状況の構造化確認（task_id 任意）、search=ログ検索（query）",
                },
                "task": {
                    "type": "string",
                    "description": "依頼内容（目的・調べるべき点・制約を具体的に）。submit では必須、steer では追加指示文として使う",
                },
                "timeout_sec": {
                    "type": "integer",
                    "description": "この依頼の応答タイムアウト秒（submit のとき必須）。短い調査 60〜180、複数ソース/PC作業 300〜600、上限 1800。必ず指定すること。",
                },
                "task_id": {
                    "type": "string",
                    "description": "対象タスクの依頼ID（例: task-3）。cancel/ack/steer のとき必須、ack では '*' で全件、status では省略で全件",
                },
                "depends_on": {
                    "type": "string",
                    "description": "submit の依存先タスクID（任意）。依存先が完了したら結果の先頭2000字をタスク本文に付けて実行する",
                },
                "retries": {
                    "type": "integer",
                    "description": "submit の失敗・タイムアウト時の再試行回数（0..3、省略時は環境既定）。",
                },
                "query": {
                    "type": "string",
                    "description": "search の検索語（大文字小文字を無視した部分一致）",
                },
            },
            "required": ["action"],
        },
    },
}
DELEGATE_PROMPT = (
    "調べ物・最新情報・PC操作・ツールが必要なら delegate_task を使ってサブエージェントに依頼する。"
    "使うときは会話の流れに合った自然な一言を添えてもよいし、必要なら前置きなしで直接呼んでもよい。定型句を繰り返さない。"
    "delegate_task には timeout_sec を必ず指定する（短い調査 60〜180、複数ソース/PC作業 300〜600、上限 1800）。"
    "結果が届いたら（システムから通知される）1〜3文で要点を報告する。"
    "action の使い方: submit（既定）は新しい依頼で task と timeout_sec が必須。retries（0..3）と depends_on（先行タスクID）を任意で指定できる。"
    "cancel は task_id を指定して中止し、ユーザーには「中止したよ」と短く伝える。"
    "steer は実行中タスクへ task_id と task で追加指示を送る。steer が効かない/割り込む場合は cancel して再 submit を選んでよい。"
    "status は状況確認（task_id 任意、無ければ全件）、search は query で過去の依頼・結果・セッションログを検索する。"
    "ack は task_id（'*' で全件）を報告済みにして状況一覧から消す。報告は発話に成功すると自動で ack される。"
    "list は状態確認用（引数不要、ログのみ）。"
    "ユーザーメッセージ末尾に【サブエージェント依頼の状況】が付くことがある。そこに載る依頼ID（task-N）を cancel/ack/steer に使う。"
    "通常の雑談は今まで通り自分で返す。"
)
AVATAR_EMOTIONS = (
    "default",
    "happy",
    "amused",
    "focused",
    "angry",
    "sleepy",
    "sad",
    "shy",
    "surprised",
    "smug",
    "sweat",
    "cry",
    "smile_closed",
    "disgust",
    "tongue",
)
AVATAR_EMOTION_TOOL = {
    "type": "function",
    "function": {
        "name": "set_avatar_emotion",
        "description": "会話の相槌・発話に合わせてアバターの表情を変える。感情が変わったときだけ呼ぶ。default で通常表情に戻す。",
        "parameters": {
            "type": "object",
            "properties": {
                "emotion": {
                    "type": "string",
                    "enum": list(AVATAR_EMOTIONS),
                    "description": "アバターの表情。感情が変わったときだけ指定し、通常表情に戻すときは default",
                }
            },
            "required": ["emotion"],
        },
    },
}
AVATAR_EMOTION_PROMPT = (
    "表情を変えるときは set_avatar_emotion を呼ぶ（常に呼ぶ必要はない、感情が変わったときだけ、戻すときは default）。"
)
COMPACT_CONTEXT_TOOL = {
    "type": "function",
    "function": {
        "name": "compact_context",
        "description": "会話履歴を要約して文脈を圧縮する。会話が長くなったときや、ユーザーに『要約して/圧縮して』と言われたときに使う。",
        "parameters": {
            "type": "object",
            "properties": {
                "instructions": {
                    "type": "string",
                    "description": "要約時に特に残したい指示・観点（任意）",
                }
            },
            "required": [],
        },
    },
}
COMPACT_CONTEXT_PROMPT = (
    "会話が長くなったときや要約・圧縮を求められたら compact_context を使う（instructions に残したい観点を任意で指定できる）。"
    "使うときは前置きを固定せず自然に一言添える。"
)
_subagent: PiSubagentPool | None = None
_subagent_lock = threading.Lock()


def _agent_enabled() -> bool:
    return os.environ.get("AIZUCHI_AGENT_ENABLED", "1") != "0"


def _get_subagent() -> PiSubagentPool:
    global _subagent
    with _subagent_lock:
        if _subagent is None:
            root = _attach_store()
            _subagent = PiSubagentPool(outbox_root=(root / "outbox") if root is not None else None)
        return _subagent


def _llm_settings() -> tuple[str, str, str]:
    model = (
        os.environ.get("AIZUCHI_LLM_MODEL")
        or os.environ.get("AZUCHI_LLM_MODEL")
        or DEFAULT_LLM_MODEL
    )
    base_url = (
        os.environ.get("LITELLM_BASE_URL")
        or os.environ.get("AIZUCHI_LLM_BASE_URL")
        or "http://nas:4000/v1"
    )
    auth = json.loads(AUTH_PATH.read_text(encoding="utf-8"))
    key = auth["litellm"]["key"]
    return base_url.rstrip("/"), key, model


def _limit_llm_text(text: str) -> str:
    sentences = split_sentences(text)
    if len(sentences) > 3:
        return "".join(sentences[:3])
    return text


_DSML_BARS = ("\uff5c", "|")
_DSML_PREFIX_RE = re.compile(r"<\s*[\uff5c|]\s*DSML\s*[\uff5c|]", re.I)
_DSML_TAG_RE = re.compile(
    r"^<(/?)\s*[\uff5c|]\s*DSML\s*[\uff5c|]\s*([^<>]*)>$", re.I
)
_LEGACY_TAG_RE = re.compile(r"^<[\uff5c|]([^<>]*)[\uff5c|]>$")


def _special_tag_info(tag: str):
    """Classify a <...> token: ("dsml"|"legacy", closing, rest) or None."""
    m = _DSML_TAG_RE.match(tag)
    if m:
        return ("dsml", bool(m.group(1)), m.group(2).strip().casefold())
    m = _LEGACY_TAG_RE.match(tag)
    if m:
        inner = m.group(1)
        if "tool" in inner.casefold() or "\u2581" in inner:
            return ("legacy", False, inner.casefold())
    return None


class _SpecialTokenFilter:
    """Streaming filter dropping leaked DeepSeek DSML / legacy tool markup."""

    _MAX_TAG = 256

    def __init__(self):
        self._state = "normal"
        self._buf = ""
        self._skip: tuple[str, str] | None = None

    def _finish_tag(self, tag: str, out: list[str]) -> None:
        info = _special_tag_info(tag)
        if self._skip is not None:
            if info is None:
                return
            tkind, closing, rest = info
            kind, where = self._skip
            if kind == "dsml" and tkind == "dsml" and closing and rest == where:
                self._skip = None
            elif kind == "legacy" and tkind == "legacy" and rest == where:
                self._skip = None
            return
        if info is None:
            out.append(tag)
            return
        tkind, closing, rest = info
        if tkind == "dsml":
            if not closing:
                name = rest.split()[0] if rest else ""
                if name:
                    self._skip = ("dsml", name)
            return
        if not closing and rest.endswith("begin"):
            self._skip = ("legacy", rest[: -len("begin")] + "end")

    def feed(self, text: str) -> str:
        out: list[str] = []
        for ch in text:
            if self._state == "normal":
                if ch == "<":
                    self._state = "lt"
                    self._buf = "<"
                elif self._skip is None:
                    out.append(ch)
                continue
            if self._state == "lt":
                if ch in _DSML_BARS or ch == "/":
                    self._buf += ch
                    self._state = "seed"
                elif ch == "<":
                    if self._skip is None:
                        out.append("<")
                else:
                    if self._skip is None:
                        out.append("<" + ch)
                    self._state = "normal"
                    self._buf = ""
                continue
            if self._state == "seed":
                if self._buf == "</":
                    if ch in _DSML_BARS:
                        self._buf += ch
                        self._state = "tag"
                    elif ch == "<":
                        if self._skip is None:
                            out.append("</")
                        self._buf = "<"
                        self._state = "lt"
                    else:
                        if self._skip is None:
                            out.append("</" + ch)
                        self._state = "normal"
                        self._buf = ""
                elif ch == "<":
                    self._buf = "<"
                    self._state = "lt"
                else:
                    self._buf += ch
                    self._state = "tag"
                continue
            if ch == ">":
                tag = self._buf + ">"
                self._buf = ""
                self._state = "normal"
                self._finish_tag(tag, out)
            elif ch == "<":
                self._buf = "<"
                self._state = "lt"
            else:
                self._buf += ch
                if len(self._buf) > self._MAX_TAG:
                    self._buf = ""
                    self._state = "normal"
        return "".join(out)

    def flush(self) -> str:
        state, buf, skip = self._state, self._buf, self._skip
        self._state = "normal"
        self._buf = ""
        self._skip = None
        if skip is not None or not buf:
            return ""
        if state == "lt":
            return buf
        if state == "seed" and buf == "</":
            return buf
        return ""


def _filter_special_tokens(text: str) -> str:
    flt = _SpecialTokenFilter()
    return flt.feed(text) + flt.flush()


DEFAULT_COMPACT_TIMEOUT_SEC = 60.0
_COMPACT_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")


def _compact_timeout() -> float:
    raw = os.environ.get("AIZUCHI_COMPACT_TIMEOUT_SEC")
    if raw is None or raw.strip() == "":
        return DEFAULT_COMPACT_TIMEOUT_SEC
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = 0.0
    if not math.isfinite(value) or value <= 0:
        LOG.warning(
            "AIZUCHI_COMPACT_TIMEOUT_SEC=%r invalid; using %.0f",
            raw,
            DEFAULT_COMPACT_TIMEOUT_SEC,
        )
        return DEFAULT_COMPACT_TIMEOUT_SEC
    return value


def _compact_instructions_for_log(instructions: str | None) -> str | None:
    if instructions is None:
        return None
    cleaned = _COMPACT_CTRL_RE.sub(" ", str(instructions))
    return " ".join(cleaned.split())[:200]


def _filtered_stream(stream, raw_parts: list[str] | None = None):
    flt = _SpecialTokenFilter()
    for delta in stream:
        text = str(delta)
        if raw_parts is not None:
            raw_parts.append(text)
        filtered = flt.feed(text)
        if filtered:
            yield filtered
    tail = flt.flush()
    if tail:
        yield tail


_DSML_INVOKE_NAME_RE = re.compile(
    r"<\s*[\uff5c|]\s*DSML\s*[\uff5c|]\s*invoke\s+name\s*=\s*[\"']([^\"']+)[\"']",
    re.I,
)
_DSML_INVOKE_RE = re.compile(
    r"<\s*[\uff5c|]\s*DSML\s*[\uff5c|]\s*invoke\s+name\s*=\s*[\"']([^\"']+)[\"']\s*>"
    r"(.*?)<\s*/\s*[\uff5c|]\s*DSML\s*[\uff5c|]\s*invoke\s*>",
    re.S | re.I,
)
_DSML_PARAM_RE = re.compile(
    r"<\s*[\uff5c|]\s*DSML\s*[\uff5c|]\s*parameter\s+name\s*=\s*[\"']([^\"']+)[\"']"
    r"(?:\s+string\s*=\s*[\"'](true|false)[\"'])?\s*>"
    r"(.*?)<\s*/\s*[\uff5c|]\s*DSML\s*[\uff5c|]\s*parameter\s*>",
    re.S | re.I,
)


def _recover_dsml_tool_calls(raw: str) -> list[dict]:
    """Recover tool calls leaked as DSML markup in content (best-effort)."""
    if not raw or not _DSML_PREFIX_RE.search(raw):
        return []
    calls: list[dict] = []
    for m in _DSML_INVOKE_RE.finditer(raw):
        name = m.group(1).strip()
        if not name:
            continue
        args: dict = {}
        for pm in _DSML_PARAM_RE.finditer(m.group(2)):
            pname = pm.group(1)
            value = pm.group(3)
            if (pm.group(2) or "true").lower() != "false":
                args[pname] = value.strip()
            else:
                raw_val = value.strip()
                try:
                    args[pname] = json.loads(raw_val)
                except Exception:
                    args[pname] = raw_val
        calls.append(
            {
                "index": len(calls),
                "id": f"dsml_{len(calls)}",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )
    names = _DSML_INVOKE_NAME_RE.findall(raw)
    if len(calls) < len(names) or (not calls and _DSML_PREFIX_RE.search(raw)):
        bad = len(names) - len(calls) if names else 1
        LOG.warning(
            "DSML content block unparsable: count=%d names=%s",
            max(bad, 1),
            names[len(calls):] if names else [],
        )
    return calls


def _llm_attempt(
    base_url: str,
    key: str,
    model: str,
    messages: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 512,
    timeout: float = 60.0,
) -> tuple[str, str, int]:
    """Return (content, reason, status); reason is empty when usable. Never logs the key."""
    try:
        resp = httpx.post(
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=timeout,
        )
    except Exception as exc:
        return "", f"request:{type(exc).__name__}", 0
    status = resp.status_code
    if status != 200:
        return "", f"http:{status}", status
    try:
        choice = resp.json()["choices"][0]
        content = _filter_special_tokens(
            str(choice.get("message", {}).get("content") or "")
        ).strip()
        finish = choice.get("finish_reason")
    except Exception as exc:
        return "", f"format:{type(exc).__name__}", status
    if not content:
        return "", f"empty_content(finish_reason={finish})", status
    if finish == "length":
        return content, "finish_reason=length", status
    return content, "", status


def _llm_summarize(messages: list[dict]) -> str:
    """compact.py の summarizer。build_summary_prompt の messages をそのまま LLM に渡す。"""
    base_url, key, model = _llm_settings()
    content, reason, status = _llm_attempt(
        base_url,
        key,
        model,
        messages,
        temperature=0.3,
        max_tokens=1024,
        timeout=_compact_timeout(),
    )
    if not reason or (content and reason == "finish_reason=length"):
        return content
    LOG.warning(
        "LLM summarize failed: model=%s status=%s reason=%s", model, status, reason
    )
    raise LLMGenerationError(f"llm summarize failed: {reason}")


_persona_prompt_cache: str | None = None
_persona_prompt_fn = None
_persona_prompt_at = 0.0


def _persona_prompt() -> str:
    global _persona_prompt_cache, _persona_prompt_fn, _persona_prompt_at
    fn = nous.persona_prompt
    now = time.monotonic()
    if (
        _persona_prompt_cache is None
        or _persona_prompt_fn is not fn
        or now - _persona_prompt_at >= nous.PROMPT_TTL_SEC
    ):
        try:
            prompt = fn()
        except Exception as exc:
            LOG.warning("persona prompt failed: %s", type(exc).__name__)
            prompt = ""
        _persona_prompt_cache = prompt or nous.FALLBACK_PROMPT
        _persona_prompt_fn = fn
        _persona_prompt_at = now
    return _persona_prompt_cache


def _system_prompt(user_text: str = "") -> str:
    return "\n\n".join(
        [
            _persona_prompt(),
            SYSTEM_PROMPT,
            DELEGATE_PROMPT,
            AVATAR_EMOTION_PROMPT,
            COMPACT_CONTEXT_PROMPT,
        ]
    )


def _with_turn_context(user_text: str) -> str:
    """Append recall and task-status blocks to the final user message only.

    Kept out of _system_prompt so the cached system prefix stays stable.
    """
    raw_query = attach.split_attachment_block(user_text)
    parts = []
    try:
        recall = nous.recall(raw_query)
    except Exception as exc:
        LOG.warning("nous recall failed: %s", type(exc).__name__)
        recall = ""
    if recall:
        parts.append(f"【回想（Nous）】\n{recall}")
    if _agent_enabled():
        try:
            brief = task_store.get_task_store().pending_brief()
        except Exception as exc:
            LOG.warning("task brief failed: %s", type(exc).__name__)
            brief = ""
        if brief:
            parts.append(brief)
    if not parts:
        return user_text
    return user_text + "\n\n" + "\n\n".join(parts)


def generate_reply(history: list[dict], user_text: str) -> str:
    base_url, key, model = _llm_settings()
    messages = [
        {"role": "system", "content": _system_prompt()},
        *history,
        {"role": "user", "content": _with_turn_context(user_text)},
    ]
    last_reason = "unknown"
    for attempt in range(2):
        content, reason, status = _llm_attempt(base_url, key, model, messages)
        if not reason:
            return _limit_llm_text(content)
        last_reason = reason
        LOG.warning(
            "LLM attempt %d unusable: model=%s status=%s reason=%s",
            attempt + 1,
            model,
            status,
            reason,
        )
        if content and reason == "finish_reason=length":
            return _limit_llm_text(content)
    LOG.warning("LLM failed: model=%s reason=%s", model, last_reason)
    raise LLMGenerationError(f"llm failed: {last_reason}")


_ORIGINAL_GENERATE_REPLY = generate_reply
_SENT_STREAM_RE = re.compile(r"[^。！？!?\n]+[。！？!?\n]+")
_SENT_LEAD_RE = re.compile(r"^[。！？!?\n]+")


def _llm_attempt_stream(
    base_url: str,
    key: str,
    model: str,
    messages: list[dict],
    temperature: float = 0.7,
    max_tokens: int = 512,
    timeout: float = 60.0,
    tools: list | None = None,
    tool_calls: list | None = None,
):
    """Yield delta.content strings from an SSE completion stream. Never logs the key."""
    yielded = False
    acc: dict[int, dict] = {}

    def sync_tool_calls() -> None:
        if tool_calls is not None:
            tool_calls[:] = [acc[i] for i in sorted(acc)]

    try:
        with httpx.stream(
            "POST",
            f"{base_url}/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
                **({"tools": tools, "tool_choice": "auto"} if tools else {}),
            },
            timeout=timeout,
        ) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"http:{resp.status_code}")
            for raw in resp.iter_lines():
                line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
                line = line.strip()
                if not line or not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                data = json.loads(payload)
                choices = data.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                content = delta.get("content")
                if content:
                    yielded = True
                    yield str(content)
                for tc in delta.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    idx = int(tc.get("index", 0))
                    slot = acc.setdefault(
                        idx, {"index": idx, "id": "", "function": {"name": "", "arguments": ""}}
                    )
                    if tc.get("id"):
                        slot["id"] = str(tc["id"])
                    fn = tc.get("function") or {}
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            slot["function"]["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += str(fn["arguments"])
                    sync_tool_calls()
    except Exception as exc:
        if yielded:
            LOG.warning("LLM stream broke: %s", type(exc).__name__)
            sync_tool_calls()
            return
        raise
    sync_tool_calls()


def _llm_tool_max_tokens() -> int:
    raw = os.environ.get("AIZUCHI_LLM_TOOL_MAX_TOKENS")
    if raw is None or raw == "":
        return 1024
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = 0
    if value <= 0:
        LOG.warning("AIZUCHI_LLM_TOOL_MAX_TOKENS=%r invalid; using 1024", raw)
        return 1024
    return value


def _warn_invalid_delegate_args(reason: str, raw_args: str) -> None:
    LOG.warning(
        "delegate_task arguments invalid: reason=%s args_len=%d tail=%r",
        reason,
        len(raw_args),
        raw_args[-40:],
    )


def _agent_timeout_bounds() -> tuple[float, float]:
    defaults = (10.0, 1800.0)
    vals = []
    for name, default in zip(
        ("AIZUCHI_AGENT_TIMEOUT_MIN_SEC", "AIZUCHI_AGENT_TIMEOUT_MAX_SEC"), defaults
    ):
        raw = os.environ.get(name)
        if raw is None or raw == "":
            vals.append(default)
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = float("nan")
        if not math.isfinite(value) or value <= 0:
            LOG.warning("%s=%r invalid; using defaults %s/%s", name, raw, *defaults)
            return defaults
        vals.append(value)
    min_sec, max_sec = vals
    if min_sec > max_sec:
        LOG.warning(
            "AIZUCHI_AGENT_TIMEOUT_MIN_SEC > MAX_SEC; using defaults %s/%s", *defaults
        )
        return defaults
    return min_sec, max_sec


def _delegate_status_text(task_id: str = "") -> str:
    pool = None
    try:
        pool = _get_subagent()
    except Exception:
        pool = None
    tid = str(task_id or "").strip()
    try:
        items = task_store.snapshot(pool=pool, task_id=tid or None)
    except Exception as exc:
        LOG.warning("task store snapshot failed: %s", type(exc).__name__)
        items = []
    return task_store.format_status(items)


def _delegate_search_text(query: str = "") -> str:
    q = str(query or "").strip()
    try:
        hits = task_store.search(q) if q else []
    except Exception as exc:
        LOG.warning("task search failed: %s", type(exc).__name__)
        hits = []
    return task_store.format_search(hits)


def generate_reply_stream(
    history: list[dict],
    user_text: str,
    delegations: list | None = None,
    emotions: list[str] | None = None,
    delegate_errors: list[str] | None = None,
    compact_requests: list | None = None,
):
    """Yield sentence chunks; tool-only replies get one follow-up turn for speech."""
    if generate_reply is not _ORIGINAL_GENERATE_REPLY:
        text = generate_reply(history, user_text)
        if text:
            yield text
        return
    use_tools = (
        delegations is not None or emotions is not None or compact_requests is not None
    ) and _agent_enabled()
    tools = (
        [DELEGATE_TOOL, AVATAR_EMOTION_TOOL, COMPACT_CONTEXT_TOOL] if use_tools else None
    )
    max_tokens = _llm_tool_max_tokens() if use_tools else 512
    base_url, key, model = _llm_settings()
    messages = [
        {"role": "system", "content": _system_prompt()},
        *history,
        {"role": "user", "content": _with_turn_context(user_text)},
    ]
    for attempt in range(2):
        buf = ""
        yielded: list[str] = []
        collected: list[dict] = []
        tool_results: dict[int, str] = {}
        action_kinds: list[str] = []
        got_content = False
        try:
            if use_tools:
                stream = _llm_attempt_stream(
                    base_url,
                    key,
                    model,
                    messages,
                    max_tokens=max_tokens,
                    tools=tools,
                    tool_calls=collected,
                )
            else:
                stream = _llm_attempt_stream(
                    base_url, key, model, messages, max_tokens=max_tokens
                )
            raw_parts: list[str] = []
            try:
                for text in _filtered_stream(stream, raw_parts if use_tools else None):
                    if text.strip():
                        got_content = True
                    buf += text
                    while len(yielded) < 3:
                        stripped = buf.lstrip()
                        lead = _SENT_LEAD_RE.match(stripped)
                        prefix = lead.group() if lead else ""
                        body = (stripped[lead.end():] if lead else stripped).lstrip()
                        match = _SENT_STREAM_RE.match(body)
                        if not match:
                            buf = stripped
                            break
                        sentence = (prefix + match.group()).strip()
                        buf = body[match.end():]
                        if sentence:
                            yielded.append(sentence)
                            yield sentence
                    if len(yielded) >= 3 and not use_tools:
                        return
            finally:
                close = getattr(stream, "close", None)
                if close:
                    close()
            if use_tools:
                for tc in _recover_dsml_tool_calls("".join(raw_parts)):
                    tc["index"] = len(collected)
                    tc["id"] = f"dsml_{len(collected)}"
                    collected.append(tc)
            if collected:
                appended = 0
                processed: list[tuple[dict, str]] = []
                if (
                    delegations is not None
                    or emotions is not None
                    or compact_requests is not None
                ):
                    for tc in collected:
                        fn = tc.get("function") or {}
                        name = fn.get("name")
                        if name == "set_avatar_emotion":
                            if emotions is None:
                                continue
                            raw_args = fn.get("arguments") or "{}"
                            if not isinstance(raw_args, str):
                                raw_args = str(raw_args)
                            try:
                                args = json.loads(raw_args)
                            except Exception as exc:
                                LOG.warning(
                                    "set_avatar_emotion arguments invalid: reason=%s args_len=%d",
                                    type(exc).__name__,
                                    len(raw_args),
                                )
                                continue
                            if not isinstance(args, dict):
                                LOG.warning(
                                    "set_avatar_emotion arguments invalid: reason=not-dict:%s",
                                    type(args).__name__,
                                )
                                continue
                            emotion_raw = args.get("emotion")
                            if not isinstance(emotion_raw, str):
                                LOG.warning(
                                    "set_avatar_emotion arguments invalid: reason=emotion missing/invalid"
                                )
                                continue
                            emotion = emotion_raw.strip().lower()
                            if emotion not in AVATAR_EMOTIONS:
                                LOG.warning(
                                    "set_avatar_emotion arguments invalid: reason=emotion unknown:%r",
                                    emotion,
                                )
                                continue
                            emotions.append(emotion)
                            appended += 1
                            processed.append((tc, str(name)))
                            continue
                        if name == "compact_context":
                            if compact_requests is None:
                                LOG.warning("unknown tool_call ignored")
                                continue
                            if compact_requests:
                                LOG.warning("duplicate compact_context ignored")
                                tool_results[id(tc)] = "ok"
                                processed.append((tc, "compact_context"))
                                continue
                            raw_args = fn.get("arguments") or "{}"
                            if not isinstance(raw_args, str):
                                raw_args = str(raw_args)
                            parse_error = ""
                            try:
                                args = json.loads(raw_args)
                            except Exception as exc:
                                parse_error = type(exc).__name__
                                args = {}
                            if not parse_error and not isinstance(args, dict):
                                parse_error = f"not-dict:{type(args).__name__}"
                                args = {}
                            if parse_error:
                                LOG.warning(
                                    "compact_context arguments invalid: reason=%s args_len=%d",
                                    parse_error,
                                    len(raw_args),
                                )
                                tool_results[id(tc)] = "エラー: compact_context の引数が不正"
                                action_kinds.append("compact_error")
                                processed.append((tc, "compact_context"))
                                continue
                            instructions_raw = args.get("instructions")
                            if instructions_raw is None:
                                instructions = ""
                            elif isinstance(instructions_raw, str):
                                if len(instructions_raw) > 500:
                                    LOG.warning(
                                        "compact_context arguments invalid: reason=instructions too long len=%d",
                                        len(instructions_raw),
                                    )
                                    tool_results[id(tc)] = "エラー: instructions が長すぎる（最大500字）"
                                    action_kinds.append("compact_error")
                                    processed.append((tc, "compact_context"))
                                    continue
                                instructions = instructions_raw.strip()
                            else:
                                LOG.warning(
                                    "compact_context arguments invalid: reason=instructions invalid type:%s",
                                    type(instructions_raw).__name__,
                                )
                                tool_results[id(tc)] = "エラー: instructions は文字列で指定する"
                                action_kinds.append("compact_error")
                                processed.append((tc, "compact_context"))
                                continue
                            compact_requests.append({"instructions": instructions})
                            tool_results[id(tc)] = "ok"
                            action_kinds.append("compact")
                            appended += 1
                            processed.append((tc, "compact_context"))
                            continue
                        if delegations is None:
                            LOG.warning("unknown tool_call ignored")
                            continue
                        if name != "delegate_task":
                            LOG.warning("unknown tool_call ignored")
                            continue
                        raw_args = fn.get("arguments") or "{}"
                        if not isinstance(raw_args, str):
                            raw_args = str(raw_args)
                        parse_error = ""
                        try:
                            args = json.loads(raw_args)
                        except Exception as exc:
                            parse_error = type(exc).__name__
                            args = {}
                        if not parse_error and not isinstance(args, dict):
                            parse_error = f"not-dict:{type(args).__name__}"
                            args = {}
                        action_raw = args.get("action")
                        if action_raw is None or action_raw == "":
                            action = "submit"
                        elif isinstance(action_raw, str):
                            action = action_raw.strip().lower()
                        else:
                            _warn_invalid_delegate_args("action invalid", raw_args)
                            continue
                        if action in ("cancel", "ack"):
                            task_id = args.get("task_id")
                            if not isinstance(task_id, str) or not task_id.strip():
                                _warn_invalid_delegate_args(
                                    parse_error or f"{action} task_id missing/invalid", raw_args
                                )
                                continue
                            delegations.append(
                                {
                                    "name": "delegate_task",
                                    "action": action,
                                    "task_id": task_id.strip(),
                                }
                            )
                            tool_results[id(tc)] = "ok"
                            action_kinds.append(action)
                            appended += 1
                            processed.append((tc, str(name)))
                            continue
                        if action == "list":
                            delegations.append({"name": "delegate_task", "action": "list"})
                            tool_results[id(tc)] = "ok"
                            action_kinds.append("list")
                            appended += 1
                            processed.append((tc, str(name)))
                            continue
                        if action == "steer":
                            task_id = args.get("task_id")
                            message = args.get("task")
                            if not isinstance(task_id, str) or not task_id.strip():
                                _warn_invalid_delegate_args(
                                    parse_error or "steer task_id missing/invalid", raw_args
                                )
                                continue
                            if not isinstance(message, str) or not message.strip():
                                _warn_invalid_delegate_args(
                                    parse_error or "steer task missing/invalid", raw_args
                                )
                                continue
                            delegations.append(
                                {
                                    "name": "delegate_task",
                                    "action": "steer",
                                    "task_id": task_id.strip(),
                                    "task": message.strip(),
                                }
                            )
                            tool_results[id(tc)] = "ok"
                            action_kinds.append("steer")
                            appended += 1
                            processed.append((tc, str(name)))
                            continue
                        if action == "status":
                            task_id = args.get("task_id")
                            entry = {"name": "delegate_task", "action": "status"}
                            if task_id is not None and task_id != "":
                                if not isinstance(task_id, str):
                                    _warn_invalid_delegate_args(
                                        parse_error or "status task_id invalid", raw_args
                                    )
                                    continue
                                if task_id.strip():
                                    entry["task_id"] = task_id.strip()
                            text = _delegate_status_text(entry.get("task_id", ""))
                            entry["result"] = text
                            delegations.append(entry)
                            tool_results[id(tc)] = text
                            action_kinds.append("status")
                            appended += 1
                            processed.append((tc, str(name)))
                            continue
                        if action == "search":
                            query = args.get("query")
                            if not isinstance(query, str) or not query.strip():
                                _warn_invalid_delegate_args(
                                    parse_error or "search query missing/invalid", raw_args
                                )
                                continue
                            text = _delegate_search_text(query.strip())
                            delegations.append(
                                {
                                    "name": "delegate_task",
                                    "action": "search",
                                    "query": query.strip(),
                                    "result": text,
                                }
                            )
                            tool_results[id(tc)] = text
                            action_kinds.append("search")
                            appended += 1
                            processed.append((tc, str(name)))
                            continue
                        if action != "submit":
                            _warn_invalid_delegate_args("action unknown", raw_args)
                            continue
                        task = args.get("task")
                        if not isinstance(task, str) or not task.strip():
                            _warn_invalid_delegate_args(
                                parse_error or "task missing/invalid", raw_args
                            )
                            continue
                        timeout_raw = args.get("timeout_sec")
                        try:
                            invalid = (
                                not isinstance(timeout_raw, (int, float))
                                or isinstance(timeout_raw, bool)
                                or not math.isfinite(timeout_raw)
                                or timeout_raw <= 0
                            )
                        except OverflowError:
                            invalid = True
                        if invalid:
                            _warn_invalid_delegate_args("timeout_sec invalid", raw_args)
                            continue
                        depends_raw = args.get("depends_on")
                        depends_on = ""
                        if depends_raw is not None and depends_raw != "":
                            if not isinstance(depends_raw, str):
                                _warn_invalid_delegate_args("depends_on invalid", raw_args)
                                continue
                            depends_on = depends_raw.strip()
                        retries_raw = args.get("retries")
                        retries = None
                        if retries_raw is not None:
                            if (
                                isinstance(retries_raw, bool)
                                or not isinstance(retries_raw, int)
                                or retries_raw < 0
                                or retries_raw > 3
                            ):
                                _warn_invalid_delegate_args("retries invalid", raw_args)
                                continue
                            retries = int(retries_raw)
                        min_sec, max_sec = _agent_timeout_bounds()
                        timeout_sec = float(min(max(float(timeout_raw), min_sec), max_sec))
                        entry = {
                            "name": "delegate_task",
                            "task": task.strip(),
                            "timeout_sec": timeout_sec,
                        }
                        if depends_on:
                            dep_err = ""
                            try:
                                dep_err = task_store.get_task_store().validate_depends_on(depends_on)
                            except Exception as exc:
                                dep_err = f"dependency validation failed: {type(exc).__name__}"
                            if dep_err:
                                LOG.warning("delegate submit rejected: %s", dep_err)
                                tool_results[id(tc)] = f"エラー: {dep_err}"
                                if delegate_errors is not None:
                                    delegate_errors.append(dep_err)
                                action_kinds.append("error")
                                processed.append((tc, str(name)))
                                continue
                            entry["depends_on"] = depends_on
                        if retries is not None:
                            entry["retries"] = retries
                        delegations.append(entry)
                        tool_results[id(tc)] = "ok"
                        action_kinds.append("submit")
                        appended += 1
                        processed.append((tc, str(name)))
                rest = buf.strip()
                if rest and len(yielded) < 3:
                    yielded.append(rest)
                    yield rest
                if not processed:
                    if not yielded:
                        raise LLMGenerationError("no usable reply")
                    return
                needs_followup = any(
                    a in ("status", "search", "error") for a in action_kinds
                )
                if yielded and not needs_followup:
                    return
                if "compact_error" in action_kinds:
                    hint = "ツール引数が不正で圧縮できなかったことを短く伝える。"
                elif "error" in action_kinds:
                    hint = "ツール結果のエラー内容をユーザーに短く伝える。依頼は受け付けていない。"
                elif "status" in action_kinds or "search" in action_kinds:
                    hint = "ツール結果を踏まえてユーザーに簡潔に答える。"
                elif "submit" in action_kinds:
                    hint = "依頼を受け付けたことを短く自然に伝える。"
                elif "steer" in action_kinds:
                    hint = "追加指示を送ったことを短く伝える。"
                elif "cancel" in action_kinds:
                    hint = "中止したことを短く伝える。"
                elif "ack" in action_kinds or "list" in action_kinds:
                    hint = "了解したことを短く伝える。"
                elif "compact" in action_kinds:
                    hint = "会話を圧縮することを短く自然に伝える（成否の断定はしない）。"
                else:
                    hint = "感情を変えた反応を短く言う。"
                follow_messages = [dict(m) for m in messages]
                last = dict(follow_messages[-1])
                last["content"] = (
                    str(last.get("content") or "")
                    + "\n（ツール実行済み。" + hint + "）"
                )
                follow_messages[-1] = last
                assistant_calls = []
                tool_msgs = []
                for i, tc in enumerate(collected):
                    fn = tc.get("function") or {}
                    cid = str(tc.get("id") or f"call_{i}")
                    raw_args = fn.get("arguments") or "{}"
                    if not isinstance(raw_args, str):
                        raw_args = str(raw_args)
                    assistant_calls.append(
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": str(fn.get("name") or ""),
                                "arguments": raw_args,
                            },
                        }
                    )
                    tool_msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": cid,
                            "content": tool_results.get(id(tc), "ok"),
                        }
                    )
                follow_messages.append(
                    {"role": "assistant", "content": "", "tool_calls": assistant_calls}
                )
                follow_messages.extend(tool_msgs)
                fbuf = ""
                fy: list[str] = []
                try:
                    fstream = _llm_attempt_stream(
                        base_url, key, model, follow_messages, max_tokens=max_tokens
                    )
                    try:
                        for text in _filtered_stream(fstream):
                            fbuf += text
                            while len(fy) < 3:
                                stripped = fbuf.lstrip()
                                lead = _SENT_LEAD_RE.match(stripped)
                                prefix = lead.group() if lead else ""
                                body = (stripped[lead.end():] if lead else stripped).lstrip()
                                match = _SENT_STREAM_RE.match(body)
                                if not match:
                                    fbuf = stripped
                                    break
                                sentence = (prefix + match.group()).strip()
                                fbuf = body[match.end():]
                                if sentence:
                                    fy.append(sentence)
                                    yield sentence
                    finally:
                        close = getattr(fstream, "close", None)
                        if close:
                            close()
                    frest = fbuf.strip()
                    if frest and len(fy) < 3:
                        fy.append(frest)
                        yield frest
                    if fy:
                        return
                except Exception as exc:
                    if fy:
                        return
                    LOG.warning(
                        "LLM follow-up failed: model=%s reason=%s",
                        model,
                        f"{type(exc).__name__}:{exc}" if str(exc) else type(exc).__name__,
                    )
                # 固定文の保険は使わず、最後にもう一度だけ LLM に一言言わせる
                nudge = [dict(m) for m in follow_messages]
                nudge.append(
                    {
                        "role": "user",
                        "content": "（システム通知：直前のツール実行について、ユーザーへ一言だけ自然に短く返して。"
                        "結果の生データは読み上げない。）",
                    }
                )
                lrest = ""
                try:
                    lstream = _llm_attempt_stream(
                        base_url, key, model, nudge, max_tokens=min(max_tokens, 300)
                    )
                    try:
                        for text in _filtered_stream(lstream):
                            lrest += text
                    finally:
                        close = getattr(lstream, "close", None)
                        if close:
                            close()
                except Exception as exc:
                    LOG.warning(
                        "LLM last-resort reply failed: model=%s reason=%s",
                        model,
                        f"{type(exc).__name__}:{exc}" if str(exc) else type(exc).__name__,
                    )
                ltext = lrest.strip()[:400]
                if ltext:
                    yield ltext
                return
            rest = buf.strip()
            if rest and len(yielded) < 3:
                yielded.append(rest)
                yield rest
            if got_content or yielded:
                return
            LOG.warning("LLM stream attempt %d empty: model=%s", attempt + 1, model)
        except Exception as exc:
            if yielded:
                return
            LOG.warning(
                "LLM stream attempt %d failed: model=%s reason=%s",
                attempt + 1,
                model,
                f"{type(exc).__name__}:{exc}" if str(exc) else type(exc).__name__,
            )
    LOG.warning("LLM stream failed: model=%s", model)
    raise LLMGenerationError("llm stream failed")


_ORIGINAL_GENERATE_REPLY_STREAM = generate_reply_stream


# --- TTS ---
_tts = None
_tts_current_backend: str | None = None
_tts_inflight: dict[int, list] = {}
_tts_lock = threading.Lock()
_tts_switch_lock = threading.Lock()


_shutting_down = threading.Event()
_VOICE_BACKENDS = ("irodori-v5", "irodori-cpu")


def _normalize_tts_backend_id(raw) -> str:
    name = str(raw or "").strip().lower()
    if name == "speechcpp":
        return "irodori-v5"
    return name or "irodori-v5"


def _active_tts_backend_id() -> str:
    saved = _load_settings().get("tts_backend")
    if isinstance(saved, str) and saved.strip():
        saved_id = _normalize_tts_backend_id(saved)
        entry = next((b for b in list_tts_backends() if b.get("id") == saved_id), None)
        if entry is not None and entry.get("available"):
            return saved_id
    return _normalize_tts_backend_id(os.environ.get("TTS_BACKEND"))


def _backend_supports_voice(backend_id: str) -> bool:
    return backend_id in _VOICE_BACKENDS


def _tts_voice_arg(backend_id: str, voice: dict | None = None) -> dict | None:
    if not _backend_supports_voice(backend_id):
        return None
    if voice is None:
        try:
            voice = voices.get_active_voice()
        except Exception as exc:
            LOG.warning("active voice lookup failed, using default voice: %s", exc)
            return None
    if not isinstance(voice, dict):
        return None
    vid = voice.get("id")
    path = voice.get("path")
    if not vid or not path or not voice.get("available", True) or not Path(path).is_file():
        LOG.warning("active voice unavailable, falling back to default: %s (%s)", vid, path)
        return None
    if vid == voices.DEFAULT_VOICE_ID:
        return None
    try:
        v_name, v_spec = voices.voice_worker_spec(voice)
    except Exception:
        v_name, v_spec = vid, path
    return {"id": v_name, "path": v_spec}


def _build_tts(backend_id: str, *, voice: dict | None = None):
    voice_arg = _tts_voice_arg(backend_id, voice)
    if voice_arg is None:
        return get_tts(backend_id)
    return get_tts(backend_id, voice=voice_arg)


def _ensure_tts_locked():
    global _tts, _tts_current_backend
    if _tts is None:
        backend_id = _active_tts_backend_id()
        _tts = _build_tts(backend_id)
        _tts_current_backend = backend_id
    return _tts


def _get_tts_instance():
    if _shutting_down.is_set():
        raise RuntimeError("shutting down")
    tts = _tts
    if tts is None:
        with _tts_lock:
            if _shutting_down.is_set():
                raise RuntimeError("shutting down")
            tts = _ensure_tts_locked()
    return tts


def _borrow_tts():
    with _tts_lock:
        if _shutting_down.is_set():
            raise RuntimeError("shutting down")
        tts = _ensure_tts_locked()
        entry = _tts_inflight.get(id(tts))
        if entry is None or entry[0] is not tts:
            entry = [tts, 0, False]
            _tts_inflight[id(tts)] = entry
        entry[1] += 1
        return tts


def _release_tts(tts) -> None:
    close_now = None
    with _tts_lock:
        entry = _tts_inflight.get(id(tts))
        if entry is not None and entry[0] is tts:
            entry[1] -= 1
            if entry[1] <= 0:
                del _tts_inflight[id(tts)]
                if entry[2]:
                    close_now = tts
    if close_now is not None:
        _retire_tts_now(close_now)


def synthesize_speech(text: str) -> Path:
    tts = _borrow_tts()
    try:
        return tts.synth(text)
    finally:
        _release_tts(tts)


_ACTING_BACKENDS = ("irodori", "irodori-v5", "irodori-cpu")


def _acting_backend_supported() -> bool:
    active = _tts_current_backend if _tts is not None and _tts_current_backend else _active_tts_backend_id()
    return active in _ACTING_BACKENDS


_ACTING_DELIVERY = frozenset(
    [
        "calm", "warm", "gentle", "bright", "excited", "amused", "playful",
        "surprised", "worried", "relieved", "reassuring", "hesitant", "shy", "sad",
        "apologetic", "frustrated", "angry", "firm", "serious", "urgent", "weary",
        "intimate", "breathy", "teasing", "tender",
    ]
)
_ACTING_EVENT = frozenset(
    [
        "soft inhale", "soft exhale", "soft sigh", "quick gasp", "brief pause",
        "soft chuckle", "shaky exhale", "soft breathy giggle", "soft breathy exhale",
        "kissing sound",
    ]
)
_ACTING_SCOPE = frozenset(["soft", "whisper", "slow", "fast", "forceful", "emphasis", "stress"])
_ACTING_TAG_RE = re.compile(r"\[([^\[\]\r\n]+)\]|<(/?)([a-z]+)>")


def _is_acting_tag_body(body: str) -> bool:
    if body.strip() in _ACTING_EVENT:
        return True
    parts = [part.strip() for part in body.split(",")]
    if not (1 <= len(parts) <= 2) or len(set(parts)) != len(parts):
        return False
    return set(parts).issubset(_ACTING_DELIVERY)


def _strip_acting_tags(text: str) -> str:
    if not text:
        return text

    def _repl(match: re.Match) -> str:
        if match.group(1) is not None:
            return "" if _is_acting_tag_body(match.group(1)) else match.group(0)
        if match.group(3) in _ACTING_SCOPE:
            return ""
        return match.group(0)

    cleaned = _ACTING_TAG_RE.sub(_repl, text)
    if cleaned == text:
        return text
    return cleaned.strip()


def _keep_llm_acting_tags() -> bool:
    return get_acting_tags_enabled() and acting_available() and _acting_backend_supported()


def _speak_text_for_tts(text: str, context: str = "") -> str:
    """Add acting tags for synthesis only; plain text on OFF/unsupported/failure."""
    if not text or not get_acting_tags_enabled() or not acting_available() or not _acting_backend_supported():
        return text
    if any(ch in text for ch in "[]<>"):
        return text
    try:
        tagged = get_acting_tagger().tag(text, context or "")
    except Exception as exc:
        LOG.warning("acting tag failed, using plain text: %s", exc)
        return text
    return tagged or text


def _tts_text_for_chunk(raw: str, display: str, prev_text: str = "") -> str:
    if raw != display and _keep_llm_acting_tags():
        return raw
    return _speak_text_for_tts(display, prev_text)


def _swap_tts(new_tts, backend_id: str | None = None):
    global _tts, _tts_current_backend
    close_now = None
    with _tts_lock:
        if _shutting_down.is_set():
            return None, False
        old = _tts
        _tts = new_tts
        _tts_current_backend = backend_id or _active_tts_backend_id()
        if old is not None and old is not new_tts:
            entry = _tts_inflight.get(id(old))
            if entry is None or entry[0] is not old:
                close_now = old
            else:
                entry[2] = True
                if entry[1] <= 0:
                    del _tts_inflight[id(old)]
                    close_now = old
        return close_now, True


def _retire_tts_now(tts) -> None:
    if tts is None:
        return
    _signal_tts_closing(tts)
    _close_quietly(tts)


def _retire_tts(old, new) -> None:
    if old is None or old is new:
        return
    _retire_tts_now(old)


def _tts_backends_payload() -> dict:
    active = _tts_current_backend if _tts is not None and _tts_current_backend else _active_tts_backend_id()
    return {"active": active, "backends": list_tts_backends()}


def _error_detail(exc) -> str:
    text = str(exc).strip() or type(exc).__name__
    limit = int(getattr(voices, "STDERR_TAIL", 400))
    return text if len(text) <= limit else text[:limit] + "…"


def _save_tts_backend_setting(backend_id: str | None, *, remove: bool = False) -> None:
    with _settings_lock:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        data = _load_settings()
        if remove:
            data.pop("tts_backend", None)
        else:
            data["tts_backend"] = backend_id
        tmp = SETTINGS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(SETTINGS_PATH)


def _restore_tts_backend_setting(prev) -> None:
    try:
        if prev is None:
            _save_tts_backend_setting(None, remove=True)
        else:
            _save_tts_backend_setting(str(prev))
    except Exception as exc:
        LOG.warning("failed to restore tts_backend setting: %s", exc)


def _voices_payload(note: str | None = None) -> dict:
    ok, info = voices.voice_gen_available()
    active_backend = _active_tts_backend_id()
    supported = _backend_supports_voice(active_backend)
    payload = {
        "active": voices.get_active_voice()["id"],
        "voices": voices.list_voices(),
        "generate_available": bool(ok),
        "generate_reason": "" if ok else str(info),
        "voice_supported": supported,
    }
    if note:
        payload["note"] = note
    elif not supported:
        if active_backend == "chibi-tts":
            payload["note"] = "chibi-tts は固定音声（yamato/mio）のため、音声モデルの指定は反映されません"
        else:
            payload["note"] = "この TTS バックエンドは音声モデルの指定に対応していません"
    return payload


@app.get("/api/tts/backends")
def get_tts_backends():
    return _tts_backends_payload()


@app.post("/api/tts/backend")
def post_tts_backend(payload: dict):
    raw = payload.get("backend") if isinstance(payload, dict) else None
    if not isinstance(raw, str) or not raw.strip():
        raise HTTPException(status_code=400, detail="backend must be a string")
    backend_id = _normalize_tts_backend_id(raw)
    entry = next((b for b in list_tts_backends() if b.get("id") == backend_id), None)
    if entry is None:
        raise HTTPException(status_code=400, detail=f"unknown TTS backend: {raw}")
    if not entry.get("available"):
        reason = entry.get("reason") or "unavailable"
        raise HTTPException(status_code=400, detail=f"TTS backend unavailable: {backend_id}: {reason}")
    with _tts_switch_lock:
        if _shutting_down.is_set():
            raise HTTPException(status_code=503, detail="shutting down")
        prev_saved = _load_settings().get("tts_backend")
        try:
            new_tts = _build_tts(backend_id)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=_error_detail(exc))
        try:
            new_tts.warmup()
        except Exception as exc:
            _close_quietly(new_tts)
            raise HTTPException(status_code=502, detail="warmup failed: " + _error_detail(exc))
        try:
            _save_tts_backend_setting(backend_id)
        except Exception as exc:
            _close_quietly(new_tts)
            raise HTTPException(status_code=500, detail="failed to save settings: " + _error_detail(exc))
        old, swapped = _swap_tts(new_tts, backend_id)
        if not swapped:
            _close_quietly(new_tts)
            _restore_tts_backend_setting(prev_saved)
            raise HTTPException(status_code=503, detail="shutting down")
        _retire_tts(old, new_tts)
    return _tts_backends_payload()


@app.get("/api/voices")
def get_voices():
    return _voices_payload()


def _restore_active_voice(prev_id: str) -> None:
    try:
        voices.set_active_voice(prev_id)
    except Exception as exc:
        LOG.warning("failed to restore active voice %s: %s", prev_id, exc)


@app.post("/api/voices/active")
def post_voice_active(payload: dict):
    voice_id = payload.get("voice_id") if isinstance(payload, dict) else None
    if not isinstance(voice_id, str) or not voice_id.strip():
        raise HTTPException(status_code=400, detail="voice_id must be a string")
    voice_id = voice_id.strip()
    with _tts_switch_lock:
        if _shutting_down.is_set():
            raise HTTPException(status_code=503, detail="shutting down")
        prev_id = voices.get_active_voice()["id"]
        try:
            new_voice = voices.set_active_voice(voice_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        backend_id = _active_tts_backend_id()
        if not _backend_supports_voice(backend_id):
            note = (
                "chibi-tts は固定音声のため、選択は次回 voice 対応バックエンドで反映されます"
                if backend_id == "chibi-tts"
                else "このバックエンドは音声モデルの指定に対応していないため、永続化のみ行いました"
            )
            return _voices_payload(note=note)
        new_tts = None
        try:
            new_tts = _build_tts(backend_id, voice=new_voice)
            new_tts.warmup()
        except Exception as exc:
            _close_quietly(new_tts)
            _restore_active_voice(prev_id)
            raise HTTPException(
                status_code=502,
                detail="voice switch failed: " + _error_detail(exc),
            )
        old, swapped = _swap_tts(new_tts, backend_id)
        if not swapped:
            _close_quietly(new_tts)
            _restore_active_voice(prev_id)
            raise HTTPException(status_code=503, detail="shutting down")
        _retire_tts(old, new_tts)
    return _voices_payload()


def _parse_content_length(
    value: str | None, max_bytes: int, too_large_detail: str = "参照音声が大きすぎます"
) -> int | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        declared = int(str(value).strip())
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail="Content-Length が不正です")
    if declared < 0:
        raise HTTPException(status_code=400, detail="Content-Length が不正です")
    if declared > max_bytes:
        raise HTTPException(status_code=413, detail=too_large_detail)
    return declared


def _open_upload_tmp():
    fd, name = tempfile.mkstemp(prefix="aizuchi_upload_", suffix=".wav")
    return name, os.fdopen(fd, "wb")


async def _stream_upload_to_temp(
    request,
    fh,
    max_bytes: int,
    *,
    empty_detail: str = "参照音声が空です",
    too_large_detail: str = "参照音声が大きすぎます",
) -> int:
    total = 0
    iterator = request.stream().__aiter__()
    try:
        while True:
            try:
                chunk = await iterator.__anext__()
            except StopAsyncIteration:
                break
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise HTTPException(status_code=413, detail=too_large_detail)
            await run_in_threadpool(fh.write, chunk)
    finally:
        aclose = getattr(iterator, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:
                pass
    if total == 0:
        raise HTTPException(status_code=400, detail=empty_detail)
    return total


@app.post("/api/voices/generate", status_code=201)
async def post_voice_generate(request: Request, name: str = "", label: str | None = None, replace: str = "0"):
    try:
        voice_name = voices.validate_voice_id((name or "").strip())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    raw_label = (label or "").strip()
    if raw_label:
        if len(raw_label) > 40 or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw_label):
            raise HTTPException(status_code=400, detail="label は1〜40文字・制御文字禁止です")
        final_label = raw_label
    else:
        final_label = voice_name
    replace_raw = (replace or "0").strip().lower()
    if replace_raw in ("1", "true", "yes"):
        replace_flag = True
    elif replace_raw in ("", "0", "false", "no"):
        replace_flag = False
    else:
        raise HTTPException(status_code=400, detail="replace must be 0 or 1")
    max_bytes = int(getattr(voices, "MAX_WAV_BYTES", 100 * 1024 * 1024))
    _parse_content_length(request.headers.get("content-length"), max_bytes)
    if not replace_flag and any(v.get("id") == voice_name for v in voices.list_voices()):
        raise HTTPException(status_code=409, detail=f"同名の音声が既に存在します: {voice_name}")
    tmp_path: Path | None = None
    fh = None
    try:
        tmp_name, fh = await run_in_threadpool(_open_upload_tmp)
        tmp_path = Path(tmp_name)
        await _stream_upload_to_temp(request, fh, max_bytes)
        await run_in_threadpool(fh.close)
        fh = None
        try:
            public = await run_in_threadpool(
                voices.generate_voice,
                voice_name,
                [tmp_path],
                label=final_label,
                replace=replace_flag,
            )
        except ValueError as exc:
            detail = str(exc)
            exists_cls = getattr(voices, "VoiceExistsError", None)
            if (exists_cls is not None and isinstance(exc, exists_cls)) or "既に存在" in detail:
                raise HTTPException(status_code=409, detail=detail)
            raise HTTPException(status_code=400, detail=detail)
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=_error_detail(exc))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=_error_detail(f"{type(exc).__name__}: {exc}"),
            )
    finally:
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return {
        "voice": public,
        "voices": voices.list_voices(),
        "active": voices.get_active_voice()["id"],
    }


def _open_attach_tmp(root: Path):
    root.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix="aizuchi_attach_", dir=str(root))
    return Path(tmp_name), os.fdopen(fd, "wb")


def _read_file_head(path: Path, size: int = 16) -> bytes:
    with path.open("rb") as f:
        return f.read(size)


@app.post("/api/attachments", status_code=201)
async def post_attachment(request: Request, name: str = ""):
    root = _attach_store()
    if root is None:
        raise HTTPException(status_code=503, detail="添付機能は無効です")
    try:
        attach.validate_name(name)
        kind, mime = attach.classify(name)
    except attach.AttachmentError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from None
    ctype = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
    if ctype != "application/octet-stream":
        raise HTTPException(status_code=415, detail="Content-Type は application/octet-stream が必要です")
    too_large = "ファイルが大きすぎます（25MB 以下）"
    declared = _parse_content_length(
        request.headers.get("content-length"),
        attach.MAX_FILE_BYTES,
        too_large,
    )
    if declared is None:
        raise HTTPException(status_code=411, detail="Content-Length が必要です")
    if attach.total_size(root) + declared > attach.MAX_TOTAL_BYTES:
        raise HTTPException(status_code=507, detail="添付ストレージの容量を超えています")
    tmp_path: Path | None = None
    fh = None
    try:
        tmp_path, fh = await run_in_threadpool(_open_attach_tmp, root)
        size = await _stream_upload_to_temp(
            request,
            fh,
            attach.MAX_FILE_BYTES,
            empty_detail="ファイルが空です",
            too_large_detail=too_large,
        )
        await run_in_threadpool(fh.close)
        fh = None
        head = await run_in_threadpool(_read_file_head, tmp_path)
        try:
            attach.check_magic(kind, head)
        except attach.AttachmentError as exc:
            raise HTTPException(status_code=exc.status, detail=exc.detail) from None
        if attach.total_size(root) + size > attach.MAX_TOTAL_BYTES:
            raise HTTPException(status_code=507, detail="添付ストレージの容量を超えています")
        try:
            payload = await run_in_threadpool(
                attach.commit_upload, root, name, kind, mime, tmp_path
            )
        except attach.AttachmentError as exc:
            raise HTTPException(status_code=exc.status, detail=exc.detail) from None
        tmp_path = None
    finally:
        if fh is not None:
            try:
                fh.close()
            except Exception:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return payload


@app.get("/attachments/{att_id}/{name}")
async def get_attachment(att_id: str, name: str):
    root = _attach_store()
    try:
        path, meta = attach.resolve_download(root, att_id, name)
    except attach.AttachmentError as exc:
        raise HTTPException(status_code=exc.status, detail=exc.detail) from None
    headers = {}
    if meta["kind"] == "text":
        media = "text/plain; charset=utf-8"
        headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{quote(name, safe='')}"
        headers["Content-Security-Policy"] = "default-src 'none'; sandbox"
    elif meta["kind"] == "pdf":
        media = "application/pdf"
        headers["Content-Disposition"] = "inline"
    else:
        media = meta["mime"]
        headers["Content-Disposition"] = "inline"
    return FileResponse(path, media_type=media, headers=headers)


def create_bc_engine():
    return MaaiBcEngine(timing_threshold=float(os.environ.get("BC_TIMING_THRESHOLD", "0.25")))


_ORIGINAL_CREATE_BC_ENGINE = create_bc_engine
_shared_bc_engine = None
_shared_bc_engine_fresh = False
_shared_bc_owner = None
_shared_bc_engine_lock = threading.Lock()
_shared_bc_engine_cond = threading.Condition(_shared_bc_engine_lock)
_shared_bc_loading = False
_preload_started = False
_preload_lock = threading.Lock()
_preload_thread: threading.Thread | None = None


def _close_quietly(obj) -> None:
    if obj is None:
        return
    try:
        obj.close()
    except Exception:
        pass


def _detach_shared_bc_engine(engine) -> bool:
    global _shared_bc_engine, _shared_bc_engine_fresh, _shared_bc_owner
    with _shared_bc_engine_cond:
        if _shared_bc_engine is engine:
            _shared_bc_engine = None
            _shared_bc_engine_fresh = False
            _shared_bc_owner = None
            _shared_bc_engine_cond.notify_all()
            return True
    return False


def _retire_bc_engine(engine, thread) -> None:
    """Close a detached engine only after its old analysis thread exits."""
    if engine is None:
        return
    if thread is not None and thread.is_alive():
        def retire() -> None:
            try:
                thread.join()
            except Exception:
                pass
            _close_quietly(engine)

        threading.Thread(target=retire, daemon=True).start()
    else:
        _close_quietly(engine)


def _release_bc_engine(engine, healthy: bool, owner) -> None:
    """Keep the shared engine for reuse only if its owner and session ended healthy."""
    global _shared_bc_engine, _shared_bc_engine_fresh, _shared_bc_owner
    if engine is None:
        return
    thread = None
    with _shared_bc_engine_cond:
        if _shared_bc_engine is not engine or _shared_bc_owner is not owner:
            return
        if healthy:
            _shared_bc_owner = None
            _shared_bc_engine_cond.notify_all()
            return
        _shared_bc_engine = None
        _shared_bc_engine_fresh = False
        _shared_bc_owner = None
        thread = getattr(owner, "analysis_thread", None)
        _shared_bc_engine_cond.notify_all()
    _retire_bc_engine(engine, thread)


def _wait_or_load_shared_bc_engine(claim_owner=None):
    """Single-flight load: one creator; waiters get the installed engine."""
    global _shared_bc_engine, _shared_bc_engine_fresh, _shared_bc_owner, _shared_bc_loading
    if _shutting_down.is_set():
        raise RuntimeError("shutting down")
    with _shared_bc_engine_cond:
        while True:
            if _shutting_down.is_set():
                raise RuntimeError("shutting down")
            if _shared_bc_engine is not None:
                return _shared_bc_engine, False
            if _shared_bc_loading:
                _shared_bc_engine_cond.wait()
                continue
            _shared_bc_loading = True
            break
    try:
        engine = create_bc_engine()
    except BaseException:
        with _shared_bc_engine_cond:
            _shared_bc_loading = False
            _shared_bc_engine_cond.notify_all()
        raise
    loser = None
    result = None
    claimed = False
    with _shared_bc_engine_cond:
        _shared_bc_loading = False
        if _shutting_down.is_set():
            loser = engine
        elif _shared_bc_engine is not None:
            loser, result = engine, _shared_bc_engine
        else:
            _shared_bc_engine = engine
            if claim_owner is not None:
                _shared_bc_owner = claim_owner
                _shared_bc_engine_fresh = False
                result, claimed = engine, True
            else:
                _shared_bc_owner = None
                _shared_bc_engine_fresh = True
                result = engine
        _shared_bc_engine_cond.notify_all()
    _close_quietly(loser)
    if result is None:
        raise RuntimeError("shutting down")
    return result, claimed


def _ensure_shared_bc_engine():
    engine, _ = _wait_or_load_shared_bc_engine(None)
    return engine


def _acquire_bc_engine(owner=None):
    global _shared_bc_engine, _shared_bc_engine_fresh, _shared_bc_owner
    if _shutting_down.is_set():
        raise RuntimeError("shutting down")
    if create_bc_engine is not _ORIGINAL_CREATE_BC_ENGINE:
        return create_bc_engine(), True
    retire_engine = None
    retire_thread = None
    broken = None
    shutdown_abort = False
    while True:
        with _shared_bc_engine_cond:
            if _shutting_down.is_set():
                raise RuntimeError("shutting down")
            engine = _shared_bc_engine
            if engine is not None:
                stale_owner = _shared_bc_owner
                if stale_owner is not None and stale_owner is not owner:
                    _shared_bc_engine = None
                    _shared_bc_engine_fresh = False
                    _shared_bc_owner = None
                    retire_engine = engine
                    retire_thread = getattr(stale_owner, "analysis_thread", None)
                    _shared_bc_engine_cond.notify_all()
                elif _shared_bc_engine_fresh:
                    if _shutting_down.is_set():
                        raise RuntimeError("shutting down")
                    _shared_bc_engine_fresh = False
                    _shared_bc_owner = owner
                    return engine, False
                else:
                    if _shutting_down.is_set():
                        raise RuntimeError("shutting down")
                    try:
                        engine.reset()
                    except Exception:
                        _shared_bc_engine = None
                        _shared_bc_engine_fresh = False
                        _shared_bc_owner = None
                        broken = engine
                    else:
                        if _shutting_down.is_set():
                            _shared_bc_engine = None
                            _shared_bc_engine_fresh = False
                            _shared_bc_owner = None
                            broken = engine
                            shutdown_abort = True
                        else:
                            _shared_bc_owner = owner
                            return engine, False
            need_load = engine is None and retire_engine is None and broken is None
        if retire_engine is not None:
            _retire_bc_engine(retire_engine, retire_thread)
            retire_engine = retire_thread = None
            continue
        if broken is not None:
            _close_quietly(broken)
            broken = None
            if shutdown_abort:
                raise RuntimeError("shutting down")
            continue
        if need_load:
            loaded, claimed = _wait_or_load_shared_bc_engine(owner)
            if claimed:
                return loaded, False


def preload_workers() -> None:
    """Preload shared BC engine then TTS worker; idempotent, never raises."""
    global _preload_started
    with _preload_lock:
        if _preload_started:
            return
        _preload_started = True
    if _shutting_down.is_set():
        return
    if os.environ.get("AIZUCHI_MAAI_PRELOAD", "1") != "0":
        try:
            engine = _ensure_shared_bc_engine()
            if _shutting_down.is_set():
                if _detach_shared_bc_engine(engine):
                    _close_quietly(engine)
                return
        except Exception as exc:
            if not _shutting_down.is_set():
                LOG.warning("BC preload failed: %s: %s", type(exc).__name__, exc)
    if _shutting_down.is_set():
        return
    if os.environ.get("AIZUCHI_TTS_PRELOAD", "1") != "0":
        try:
            with _tts_switch_lock:
                if _shutting_down.is_set():
                    return
                tts = _get_tts_instance()
                if _shutting_down.is_set():
                    return
                tts.warmup()
                if _shutting_down.is_set():
                    _close_quietly(tts)
        except Exception as exc:
            if not _shutting_down.is_set():
                LOG.warning("TTS preload failed: %s: %s", type(exc).__name__, exc)


def _vap_probs(vap):
    """Return (p_now_user, p_future_user, p_future_assistant) from a VAP dict."""
    if not isinstance(vap, dict):
        return None

    def pick(key, idx):
        seq = vap.get(key)
        if not isinstance(seq, (list, tuple)) or len(seq) <= idx:
            return None
        try:
            return float(seq[idx])
        except (TypeError, ValueError):
            return None

    return (pick("p_now", 0), pick("p_future", 0), pick("p_future", 1))


def create_text_bc_model():
    return get_text_bc_model()


def _load_reference(url: str) -> np.ndarray | None:
    try:
        path = urlsplit(url).path
        if path.startswith("/clips/"):
            folder, name = CLIPS_DIR, path[len("/clips/") :]
        elif path.startswith("/audio/"):
            folder, name = AUDIO_DIR, path[len("/audio/") :]
        else:
            return None
        if not name or "/" in name or "\\" in name or name in (".", ".."):
            return None
        file_path = folder / name
        if not file_path.is_file():
            return None
        with wave.open(str(file_path), "rb") as w:
            if w.getsampwidth() != 2:
                return None
            sr = w.getframerate()
            channels = w.getnchannels()
            raw = w.readframes(w.getnframes())
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        return np.asarray(resample_to_16k(data, sr, SAMPLE_RATE), dtype=np.float32)
    except Exception as exc:
        LOG.warning("playback reference load failed: %s", type(exc).__name__)
        return None


class _ClientConn:
    def __init__(
        self, cid: int, ws: WebSocket, loop: asyncio.AbstractEventLoop
    ):
        self.id = cid
        self.ws = ws
        self.loop = loop
        self.q: asyncio.Queue = asyncio.Queue()
        self.sender_task: asyncio.Task | None = None


class Session:
    def __init__(self):
        self.loop: asyncio.AbstractEventLoop | None = None
        self.state = "idle"
        self.active = False
        self._gen = 0
        self._state_lock = threading.RLock()
        self._emit_lock = threading.Lock()
        self._vad_reset = threading.Event()
        self._stop = threading.Event()
        self.mic_q: queue.Queue = queue.Queue()
        self.capturing = False
        self.turn_q: queue.Queue = queue.Queue()
        self.report_q: queue.Queue = queue.Queue()
        self._user_voice_ts: float | None = None
        self._user_holding = False
        self.history: list[dict] = []
        self.clients: dict[int, _ClientConn] = {}
        self._clients_lock = threading.Lock()
        self._client_seq = 0
        self._conv_seq = 0
        self._playback_pending: dict[int, set[int]] = {}
        self._pending_lock = threading.Lock()
        self._mic_owner: int | None = None
        self._started = False
        self._start_lock = threading.Lock()
        self._closing = False
        self.conversation_log: list[dict] = []
        self._conv_lock = threading.Lock()
        self._conv_save_lock = threading.Lock()
        self.engine = None
        self._owns_engine = True
        self._closed = False
        self._close_lock: asyncio.Lock | None = None
        self.analysis_thread: threading.Thread | None = None
        self.turn_thread: threading.Thread | None = None
        self._partial_thread: threading.Thread | None = None
        self._partial_enabled = False
        self._partial_epoch = 0
        self._partial_buf = PartialAudioBuffer()
        self._partial_text: str | None = None
        self._partial_ts: float | None = None
        self._vap_signal: dict | None = None
        self._vap_ts: float | None = None
        self._partial_emit_text: str = ""
        self._partial_emit_ts: float = 0.0
        self._text_bc_model = None
        self._turn_detector = None
        self._text_bc_tried = False
        self._text_bc_preload_started = False
        self.done = threading.Event()
        self.session_id = f"voice-{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(2).hex()}"
        try:
            task_store.get_task_store().ack_other_sessions(self.session_id)
        except Exception as exc:
            LOG.warning("task store session cleanup failed: %s", type(exc).__name__)
        self._log_path = SESSIONS_DIR / f"{self.session_id}.jsonl"
        self._t0 = time.monotonic()
        self.turn_id: int | None = None
        self._log_lock = threading.Lock()
        self._log_warned = False
        self._load_conversation_data()

    def _load_conversation_data(self) -> None:
        path = _conv_store()
        if path is None:
            return
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return
        except Exception as exc:
            LOG.warning("conversation load failed: %s", type(exc).__name__)
            return
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("not an object")
        except Exception:
            LOG.warning("conversation file corrupt; ignoring")
            return
        raw_history = data.get("history")
        history = []
        if isinstance(raw_history, list):
            for item in raw_history:
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("role"), str)
                    and isinstance(item.get("content"), str)
                ):
                    history.append(dict(item))
        raw_log = data.get("log")
        log = []
        if isinstance(raw_log, list):
            for item in raw_log:
                if (
                    isinstance(item, dict)
                    and item.get("kind") in {"user", "assistant", "bc", "error"}
                    and isinstance(item.get("text"), str)
                    and isinstance(item.get("seq"), int)
                    and not isinstance(item.get("seq"), bool)
                    and item.get("seq") >= 0
                ):
                    entry = {
                        "kind": item["kind"],
                        "text": item["text"],
                        "seq": item["seq"],
                    }
                    stored_att = attach.normalize_stored_list(item.get("attachments"))
                    if stored_att:
                        entry["attachments"] = stored_att
                    log.append(entry)
        loaded_max_seq = max((int(e["seq"]) for e in log), default=0)
        with self._state_lock:
            self.history = history
        with self._conv_lock:
            self.conversation_log = log[-CONV_LOG_MAX:]
            self._conv_seq = loaded_max_seq

    def _save_conversation(self) -> None:
        path = _conv_store()
        if path is None:
            return
        with self._conv_save_lock:
            with self._state_lock:
                history = [dict(m) for m in self.history]
            with self._conv_lock:
                log = []
                for e in self.conversation_log:
                    copy_e = {k: v for k, v in e.items() if k != "attachments"}
                    if e.get("attachments"):
                        copy_e["attachments"] = [dict(a) for a in e["attachments"]]
                    log.append(copy_e)
            try:
                payload = json.dumps(
                    {"history": history, "log": log}, ensure_ascii=False
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(path.name + ".tmp")
                tmp.write_text(payload, encoding="utf-8")
                os.replace(tmp, path)
            except Exception as exc:
                LOG.warning("conversation save failed: %s", type(exc).__name__)

    def conversation_snapshot(self) -> list[dict]:
        with self._conv_lock:
            out = []
            for e in self.conversation_log:
                item = {k: v for k, v in e.items() if k != "attachments"}
                stored = attach.normalize_stored_list(e.get("attachments"))
                if stored:
                    item["attachments"] = [attach.public_payload(a) for a in stored]
                out.append(item)
            return out

    def _trim_conversation_locked(self) -> None:
        while len(self.conversation_log) > CONV_LOG_MAX:
            self.conversation_log.pop(0)

    def _record_conversation_event(self, msg: dict) -> tuple[int, int] | None:
        mtype = msg.get("type")
        if mtype == "user_text":
            text = msg.get("text")
            if not isinstance(text, str):
                return None
            text = text.strip()
            stored_att = attach.normalize_stored_list(msg.get("attachments"))
            if not text and not stored_att:
                return None
            with self._conv_lock:
                self._conv_seq += 1
                seq = self._conv_seq
                entry = {"kind": "user", "text": text, "seq": seq}
                if stored_att:
                    entry["attachments"] = stored_att
                self.conversation_log.append(entry)
                self._trim_conversation_locked()
            return seq, 0
        if mtype == "assistant_text":
            text = msg.get("text")
            if not isinstance(text, str):
                return None
            if msg.get("append"):
                if not text:
                    return None
                with self._conv_lock:
                    if (
                        self.conversation_log
                        and self.conversation_log[-1].get("kind") == "assistant"
                    ):
                        last = self.conversation_log[-1]
                        offset = len(last.get("text", ""))
                        seq = int(last.get("seq", self._conv_seq))
                        last["text"] = last.get("text", "") + text
                        return seq, offset
                    self._conv_seq += 1
                    seq = self._conv_seq
                    self.conversation_log.append(
                        {"kind": "assistant", "text": text, "seq": seq}
                    )
                    self._trim_conversation_locked()
                return seq, 0
            stored_att = attach.normalize_stored_list(msg.get("attachments"))
            if not text and not stored_att:
                return None
            with self._conv_lock:
                self._conv_seq += 1
                seq = self._conv_seq
                entry = {"kind": "assistant", "text": text, "seq": seq}
                if stored_att:
                    entry["attachments"] = stored_att
                self.conversation_log.append(entry)
                self._trim_conversation_locked()
            return seq, 0
        if mtype == "bc":
            label = str(msg.get("text") or msg.get("name") or msg.get("code") or "")
            with self._conv_lock:
                self._conv_seq += 1
                seq = self._conv_seq
                self.conversation_log.append(
                    {"kind": "bc", "text": "（あいづち: " + label + "）", "seq": seq}
                )
                self._trim_conversation_locked()
            return seq, 0
        if mtype == "error":
            text = str(msg.get("message") or msg.get("text") or "エラー")
            with self._conv_lock:
                self._conv_seq += 1
                seq = self._conv_seq
                self.conversation_log.append(
                    {"kind": "error", "text": text, "seq": seq}
                )
                self._trim_conversation_locked()
            return seq, 0
        return None

    def register_client(self, ws: WebSocket) -> int:
        loop = asyncio.get_running_loop()
        if self.loop is None or self.loop.is_closed():
            self.loop = loop
        with self._clients_lock:
            self._client_seq += 1
            cid = self._client_seq
            self.clients[cid] = _ClientConn(cid, ws, loop)
        return cid

    def client_count(self) -> int:
        with self._clients_lock:
            return len(self.clients)

    def _send_to(self, cid: int, msg: dict) -> None:
        with self._clients_lock:
            conn = self.clients.get(cid)
        if conn is None:
            return
        loop = conn.loop
        if loop is None or loop.is_closed():
            return
        try:
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                conn.q.put_nowait(msg)
            else:
                loop.call_soon_threadsafe(conn.q.put_nowait, msg)
        except Exception:
            pass

    def _log_event(self, msg: dict) -> None:
        rec = dict(msg)
        rec["ts"] = datetime.now().astimezone().isoformat(timespec="milliseconds")
        rec["t_ms"] = round((time.monotonic() - self._t0) * 1000.0, 1)
        rec["session_id"] = self.session_id
        rec["turn_id"] = self.turn_id
        try:
            with self._log_lock:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                with self._log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception as exc:
            if not self._log_warned:
                self._log_warned = True
                LOG.warning("session log write failed: %s", type(exc).__name__)

    def emit(self, msg: dict, log: bool = True) -> None:
        if log:
            self._log_event(msg)
        with self._emit_lock:
            meta = self._record_conversation_event(msg)
            if meta is not None:
                out_msg = dict(msg)
                out_msg["seq"], out_msg["offset"] = meta
                if msg.get("type") == "assistant_text" and msg.get("append"):
                    out_msg.pop("attachments", None)
            else:
                out_msg = msg
            with self._clients_lock:
                conns = list(self.clients.values())
            if msg.get("type") == "say" and msg.get("gen") is not None:
                try:
                    gen = int(msg.get("gen"))
                except (TypeError, ValueError):
                    gen = None
                if gen is not None:
                    cids = {conn.id for conn in conns}
                    with self._pending_lock:
                        self._playback_pending = {gen: set(cids)}
            for conn in conns:
                conn_loop = conn.loop or self.loop
                if conn_loop is None or conn_loop.is_closed():
                    continue
                try:
                    conn_loop.call_soon_threadsafe(conn.q.put_nowait, out_msg)
                except RuntimeError:
                    pass

    def get_state(self) -> str:
        with self._state_lock:
            return self.state

    def _partial_thread_enabled(self) -> bool:
        if os.environ.get("BC_TEXT", "1") == "0":
            return False
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return False
        backend = (os.environ.get("STT_BACKEND") or "speechcpp").strip().lower()
        if backend != "speechcpp":
            return False
        return model_files_present()

    def _reset_partial_locked(self, emit: bool = True) -> None:
        self._partial_epoch += 1
        self._partial_text = None
        self._partial_ts = None
        self._partial_buf.clear()
        if self._partial_emit_text:
            self._partial_emit_text = ""
            self._partial_emit_ts = 0.0
            if emit:
                self.emit({"type": "partial_text", "text": ""})

    def _clear_partial(self, emit: bool = True) -> None:
        with self._state_lock:
            self._reset_partial_locked(emit=emit)

    def _set_partial_text(self, text: str, ts: float, epoch: int) -> None:
        with self._state_lock:
            if self._stop.is_set() or self.state != "listening":
                return
            if epoch != self._partial_epoch:
                return
            self._partial_text = text
            self._partial_ts = ts
            if not normalize_text(text):
                return
            if text == self._partial_emit_text:
                return
            interval = env_float_guarded("PARTIAL_TEXT_EMIT_SEC", 0.4, min_value=0.0)
            if self._partial_emit_text and (ts - self._partial_emit_ts) < interval:
                return
            self._partial_emit_text = text
            self._partial_emit_ts = ts
            self.emit({"type": "partial_text", "text": text})

    def _fresh_partial_text(self, now: float) -> str | None:
        max_age = env_float_guarded("BC_TEXT_MAX_AGE_SEC", 2.5, min_value=0.0)
        with self._state_lock:
            if self.state != "listening":
                return None
            text = self._partial_text
            ts = self._partial_ts
        if not text or ts is None or (now - ts) > max_age:
            return None
        return text

    def _last_assistant_text(self) -> str | None:
        with self._state_lock:
            for msg in reversed(self.history):
                if msg.get("role") == "assistant" and msg.get("content"):
                    return str(msg["content"])
        return None

    def _fresh_vap_probs(self, now: float, max_age: float):
        with self._state_lock:
            if self.state != "listening":
                return None
            vap = self._vap_signal
            ts = self._vap_ts
        if vap is None or ts is None or (now - ts) > max_age:
            return None
        return _vap_probs(vap)

    def _endpoint_hold_check(self) -> bool:
        with self._state_lock:
            if self.state != "listening":
                return False
        now = time.monotonic()
        vap_max_age = env_float_guarded("ENDPOINT_HOLD_VAP_MAX_AGE_SEC", 1.0, min_value=0.0)
        vap_pfuture = env_float_guarded(
            "ENDPOINT_HOLD_VAP_PFUTURE", 0.35, min_value=0.0, max_value=1.0
        )
        vap_pnow = env_float_guarded(
            "ENDPOINT_HOLD_VAP_PNOW", 0.5, min_value=0.0, max_value=1.0
        )
        p_now = None
        p_future = None
        vap_hold = False
        vap_probs = self._fresh_vap_probs(now, vap_max_age)
        if vap_probs is not None:
            p_now, p_future, _ = vap_probs
            if (p_future is not None and p_future >= vap_pfuture) or (
                p_now is not None and p_now >= vap_pnow
            ):
                vap_hold = True
        partial = self._fresh_partial_text(now)
        usable = usable_partial_text(partial, 2)
        reason = None
        complete = None
        if usable:
            stripped = _ENDPOINT_HOLD_TRAIL_RE.sub("", usable)
            if stripped and _ENDPOINT_HOLD_SUFFIX_RE.search(stripped):
                reason = "suffix"
        if reason is None and vap_hold:
            reason = "vap"
        if reason is None and usable:
            model = self._text_bc_model
            if model is not None:
                try:
                    result = model.classify(usable, prev=self._last_assistant_text())
                except Exception as exc:
                    LOG.warning("endpoint hold classify failed: %s", type(exc).__name__)
                    result = None
                if result is not None and result.get("complete") is not None:
                    complete_max = env_float_guarded(
                        "ENDPOINT_HOLD_COMPLETE_MAX", 0.5, min_value=0.0, max_value=1.0
                    )
                    value = float(result["complete"])
                    complete = value
                    if value < complete_max:
                        reason = "complete"
        if reason is None:
            return False
        self.emit(
            {
                "type": "endpoint_hold",
                "reason": reason,
                "complete": complete,
                "p_future": p_future,
                "p_now": p_now,
            }
        )
        return True

    def _get_text_bc_model(self):
        if self._text_bc_model is not None:
            return self._text_bc_model
        if self._text_bc_preload_started or self._text_bc_tried:
            return self._text_bc_model
        if os.environ.get("BC_TEXT", "1") == "0":
            return None
        self._text_bc_tried = True
        try:
            self._text_bc_model = create_text_bc_model()
        except Exception as exc:
            LOG.warning("text BC model unavailable: %s: %s", type(exc).__name__, exc)
            self._text_bc_model = None
        return self._text_bc_model

    def _preload_text_bc(self) -> None:
        try:
            self._text_bc_model = create_text_bc_model()
        except Exception as exc:
            LOG.warning("text BC preload failed: %s: %s", type(exc).__name__, exc)
            self._text_bc_model = None
        finally:
            self._text_bc_tried = True

    def _apply_state_locked(self, new_state: str) -> bool:
        if self.state == new_state:
            return False
        old_state = self.state
        self.state = new_state
        if new_state == "listening":
            self._vad_reset.set()
            self._vap_signal = None
            self._vap_ts = None
        elif old_state == "listening":
            self._reset_partial_locked()
            self._user_voice_ts = None
            self._user_holding = False
            self._vap_signal = None
            self._vap_ts = None
        return True

    def _user_busy_locked(self, now: float) -> bool:
        # 呼び出し側が _state_lock を保持
        return (
            not self.turn_q.empty()
            or self._user_holding
            or (
                self._user_voice_ts is not None
                and now - self._user_voice_ts < REPORT_SILENCE_SEC
            )
        )

    def _bc_can_emit_locked(self) -> bool:
        # 呼び出し側が _state_lock を保持
        return self.active and self.state == "listening"

    def _submit_text_input(
        self, text: str, attachments: list[dict] | None = None, paths: list[str] | None = None
    ) -> None:
        with self._state_lock:
            if self._closed or self._stop.is_set():
                return
            prev_state = self.state
            self._gen += 1
            gen = self._gen
            self.active = True
            self.turn_id = (self.turn_id or 0) + 1
            self._reset_partial_locked()
            changed = self._apply_state_locked("thinking")
        if prev_state == "speaking":
            self.mic_q.put(("playback_stop", None))
            self.emit({"type": "flush"})
        elif prev_state == "listening":
            self.mic_q.put(("playback_stop", None))
            self.emit({"type": "flush", "silent": True})
        if changed:
            self.emit({"type": "state", "value": "thinking"})
        turn_ctx: dict = {"t_speech_end": time.monotonic()}
        if attachments:
            turn_ctx["attachments"] = [dict(a) for a in attachments]
            turn_ctx["paths"] = list(paths or [])
        self.turn_q.put(("text", text, turn_ctx, gen))

    def _handle_json(self, text: str, cid: int | None = None) -> None:
        try:
            obj = json.loads(text)
        except Exception:
            return
        kind = obj.get("type")
        if kind == "start":
            with self._state_lock:
                prev_state = self.state
                prev_owner = self._mic_owner
                self._mic_owner = cid
                self._gen += 1
                self.active = True
                self.capturing = True
                mic_q = queue.Queue()
                mic_q.put(("playback_stop", None))
                self.mic_q = mic_q
                self._reset_partial_locked()
                changed = self._apply_state_locked("listening")
            if prev_owner is not None and prev_owner != cid:
                self._send_to(prev_owner, {"type": "capture_revoked"})
            if prev_state == "speaking":
                self.emit({"type": "flush"})
            if changed:
                self.emit({"type": "state", "value": "listening"})
        elif kind == "stop":
            with self._state_lock:
                if self._mic_owner not in (None, cid):
                    return
                prev_state = self.state
                self._mic_owner = None
                self._gen += 1
                self.active = False
                self.capturing = False
                self.mic_q.put(("playback_stop", None))
                self._reset_partial_locked()
                changed = self._apply_state_locked("idle")
            if prev_state == "speaking":
                self.emit({"type": "flush", "silent": True})
            if changed:
                self.emit({"type": "state", "value": "idle"})
        elif kind == "sync":
            if cid is not None:
                self._send_to(
                    cid,
                    {
                        "type": "conversation",
                        "log": self.conversation_snapshot(),
                        "state": self.get_state(),
                    },
                )
                return
        elif kind == "text_input":
            text = obj.get("text")
            if not isinstance(text, str):
                return
            raw_text = text.strip()
            if "attachments" not in obj or obj.get("attachments") is None:
                if raw_text and len(raw_text) <= 4000:
                    self._submit_text_input(raw_text)
                return
            try:
                entries = attach.resolve_ids(_attach_store(), obj.get("attachments"))
            except attach.AttachmentError:
                if cid is not None:
                    self._send_to(
                        cid,
                        {"type": "error", "message": "添付ファイルが見つからないよ"},
                    )
                return
            if not entries:
                if raw_text and len(raw_text) <= 4000:
                    self._submit_text_input(raw_text)
                return
            if len(raw_text) > 4000:
                raw_text = raw_text[:4000]
            payloads = [{k: v for k, v in e.items() if k != "path"} for e in entries]
            paths = [e.get("path", "") for e in entries]
            self._submit_text_input(raw_text, payloads, paths)
        elif kind == "playback_start":
            url = str(obj.get("url") or "")
            if url:
                self.mic_q.put(("playback", url))
        elif kind == "playback_done":
            gen_val = obj.get("gen")
            req_gen = None
            if gen_val is not None:
                try:
                    req_gen = int(gen_val)
                except (TypeError, ValueError):
                    return
            with self._state_lock:
                if req_gen is not None:
                    if req_gen != self._gen:
                        return
                    if cid is not None:
                        with self._clients_lock:
                            live_ids = set(self.clients.keys())
                        with self._pending_lock:
                            pending = self._playback_pending.get(req_gen)
                            if pending is not None:
                                pending.discard(cid)
                                pending.intersection_update(live_ids)
                                if pending:
                                    return
                                self._playback_pending.pop(req_gen, None)
                changed = self.state == "speaking" and self._apply_state_locked("listening")
            if changed:
                self.emit({"type": "state", "value": "listening"})

    def _analysis_loop(self) -> None:
        threshold = env_float_guarded("VAD_THRESHOLD", DEFAULT_VAD_THRESHOLD, min_value=0.0)
        hold_max_sec = env_float_guarded("ENDPOINT_HOLD_MAX_SEC", 2.5, min_value=0.0)
        if os.environ.get("ENDPOINT_HOLD_ENABLED", "1") == "0":
            hold_max_sec = 0.0
        detector = TurnDetector(
            threshold=threshold,
            silence_sec=env_float_guarded("VAD_SILENCE_SEC", 0.8, min_value=0.0),
            hold_max_sec=hold_max_sec,
            hold_check=self._endpoint_hold_check if hold_max_sec > 0 else None,
        )
        self._turn_detector = detector
        gate = BcGate(
            cooldown_sec=env_float_guarded("BC_COOLDOWN_SEC", 0.7, min_value=0.0),
            speech_window_sec=env_float_guarded("BC_SPEECH_WINDOW_SEC", 0.8, min_value=0.0),
            min_speech_sec=env_float_guarded("BC_MIN_SPEECH_SEC", 1.0, min_value=0.0),
        )
        bargein_threshold = env_float_guarded("BARGEIN_THRESHOLD", 0.03, min_value=0.0)
        bargein_min_samples = (
            env_float_guarded("BARGEIN_MIN_SPEECH_SEC", 0.4, min_value=0.0) * SAMPLE_RATE
        )
        deadtime_sec = env_float_guarded("BARGEIN_DEADTIME_SEC", 0.4, min_value=0.0)
        deadtime_until = 0.0
        signal_interval = env_float_guarded("VAP_NOD_EVENT_INTERVAL_SEC", 0.4, min_value=0.0)
        last_signal: float | None = None
        aec = EchoCanceller()
        engine = self.engine
        same_code_cooldown_sec = env_float_guarded("BC_SAME_CODE_COOLDOWN_SEC", 2.0, min_value=0.0)
        vap_max_age = env_float_guarded("BC_VAP_MAX_AGE_SEC", 1.0, min_value=0.0)
        vap_yield_suppress = env_float_guarded(
            "BC_VAP_YIELD_SUPPRESS", 0.5, min_value=0.0, max_value=1.0
        )
        vap_speaking_min = env_float_guarded(
            "BC_VAP_SPEAKING_MIN", 0.2, min_value=0.0, max_value=1.0
        )
        text_min_chars = int(env_float_guarded("BC_TEXT_MIN_CHARS", 4, min_value=0))
        last_bc: float | None = None
        last_code: str | None = None
        last_code_anchor: float | None = None
        last_voice: float | None = None
        hold_started_ts: float | None = None
        speech_onset: float | None = None
        last_state: str | None = None
        last_gen: int | None = None
        pending_ts: deque[float] = deque(maxlen=128)
        recent: deque[tuple[float, np.ndarray]] = deque(maxlen=int(round(2.0 / FRAME_SEC)))
        barge_run: list[tuple[float, np.ndarray]] = []
        blocked = False
        while not self._stop.is_set():
            try:
                item = None
                try:
                    item = self.mic_q.get_nowait()
                except queue.Empty:
                    pass
                if item is not None:
                    if isinstance(item, tuple) and item and isinstance(item[0], str):
                        tag, payload = item
                        if tag == "playback":
                            samples = _load_reference(str(payload))
                            if samples is not None:
                                aec.start_reference(samples)
                        else:
                            aec.stop_reference()
                        blocked = blocked or aec.suppress_detection
                    else:
                        if isinstance(item, tuple):
                            frame_ts, frame = item
                        else:
                            frame_ts, frame = time.monotonic(), item
                        if self._vad_reset.is_set():
                            detector.reset()
                            self._vad_reset.clear()
                        clean = aec.process(frame)
                        with self._state_lock:
                            state = self.state
                            active = self.active
                            gen = self._gen
                        blocked = frame_ts < deadtime_until or aec.suppress_detection
                        listening = not blocked and state == "listening" and active
                        if state != "listening" and (detector.holding or hold_started_ts is not None):
                            detector.reset()
                            hold_started_ts = None
                        if state != last_state or gen != last_gen:
                            last_state = state
                            last_gen = gen
                            speech_onset = None
                            hold_started_ts = None
                            detector.reset()
                            pending_ts.clear()
                            with self._state_lock:
                                self._user_holding = (
                                    speech_onset is not None or detector.holding
                                )
                        interruptible = not blocked and state == "speaking" and active
                        audio = clean if listening else np.zeros(len(clean), dtype=np.float32)
                        frame = clean
                        if (
                            listening
                            and self._partial_enabled
                            and last_voice is not None
                            and frame_ts - last_voice <= 0.8
                        ):
                            self._partial_buf.push(clean)
                        if engine is not None:
                            try:
                                engine.feed(audio)
                            except Exception:
                                LOG.debug("BC feed failed", exc_info=True)
                            pending_ts.append(frame_ts)
                        if interruptible:
                            recent.append((frame_ts, frame))
                            if rms(frame) > bargein_threshold:
                                barge_run.append((frame_ts, frame))
                                if len(barge_run) * len(frame) >= bargein_min_samples:
                                    run_start_ts = barge_run[0][0]
                                    frames_to_push = [f for ts, f in recent if ts >= run_start_ts]
                                    last_run_ts = barge_run[-1][0]
                                    barge_frames = frames_to_push
                                    triggered = False
                                    with self._state_lock:
                                        if (
                                            self.active
                                            and self._gen == gen
                                            and self.state == "speaking"
                                        ):
                                            self._gen += 1
                                            self._apply_state_locked("listening")
                                            self.emit({"type": "flush"})
                                            self.emit({"type": "state", "value": "listening"})
                                            gen = self._gen
                                            triggered = True
                                    recent.clear()
                                    barge_run = []
                                    if triggered:
                                        self._clear_partial()
                                        aec.stop_reference()
                                        deadtime_until = frame_ts + deadtime_sec
                                        blocked = True
                                        hold_started_ts = None
                                        if self._vad_reset.is_set():
                                            detector.reset()
                                            self._vad_reset.clear()
                                        for f in barge_frames:
                                            detector.push(f)
                                        last_voice = last_run_ts
                                        with self._state_lock:
                                            self._user_voice_ts = time.time()
                            else:
                                barge_run = []
                        else:
                            recent.clear()
                            barge_run = []
                        if listening:
                            if rms(frame) > threshold:
                                last_voice = frame_ts
                                with self._state_lock:
                                    self._user_voice_ts = time.time()
                                if speech_onset is None:
                                    speech_onset = frame_ts
                            ready = detector.push(frame)
                            if ready:
                                hold_ms = (
                                    round((frame_ts - hold_started_ts) * 1000.0, 1)
                                    if hold_started_ts is not None
                                    else 0.0
                                )
                                hold_started_ts = None
                                speech_onset = None
                                pending_ts.clear()
                                utt = detector.take_utterance()
                                self._clear_partial(emit=not (utt is not None and len(utt) > 0))
                                with self._state_lock:
                                    if self.active and self._gen == gen and self.state == "listening":
                                        if utt is not None and len(utt) > 0:
                                            self.turn_id = (self.turn_id or 0) + 1
                                        self._apply_state_locked("thinking")
                                        self.emit({"type": "state", "value": "thinking"})
                                        if utt is not None and len(utt) > 0:
                                            self.turn_q.put(
                                                (
                                                    utt,
                                                    {
                                                        "t_speech_end": last_voice if last_voice is not None else frame_ts,
                                                        "t_trigger": time.monotonic(),
                                                        "hold_ms": hold_ms,
                                                    },
                                                    gen,
                                                )
                                            )
                            elif detector.holding:
                                if hold_started_ts is None:
                                    hold_started_ts = frame_ts
                            else:
                                hold_started_ts = None
                            with self._state_lock:
                                self._user_holding = (
                                    speech_onset is not None or detector.holding
                                )
                infos = []
                signals: list[dict] = []
                if engine is not None:
                    try:
                        infos = engine.poll()
                    except Exception as exc:
                        LOG.warning("BC poll failed: %s", type(exc).__name__)
                        infos = []
                    poll_signals = getattr(engine, "poll_signals", None)
                    if callable(poll_signals):
                        try:
                            polled = poll_signals()
                            signals = polled if isinstance(polled, list) else []
                        except Exception as exc:
                            LOG.warning("signal poll failed: %s", type(exc).__name__)
                            signals = []
                if blocked or aec.suppress_detection:
                    infos = []
                    signals = []
                    pending_ts.clear()
                if signals:
                    now = time.monotonic()
                    latest_sig = signals[-1]
                    vap = latest_sig.get("vap") if isinstance(latest_sig, dict) else None
                    if isinstance(vap, dict) and vap:
                        with self._state_lock:
                            if self.state == "listening":
                                self._vap_signal = vap
                                self._vap_ts = now
                    if last_signal is None or (now - last_signal) >= signal_interval:
                        with self._state_lock:
                            sig_ok = self.active and self.state == "listening"
                        if sig_ok:
                            last_signal = now
                            sig = signals[-1]
                            self.emit(
                                {
                                    "type": "signals",
                                    "vap": sig.get("vap", {}),
                                    "nod": sig.get("nod", {}),
                                }
                            )
                if item is None and not infos:
                    with self._state_lock:
                        hot = self.active and self.state == "listening" and self.capturing
                        idle_state = self.state
                    if idle_state != "listening" and (
                        detector.holding or hold_started_ts is not None
                    ):
                        detector.reset()
                        hold_started_ts = None
                    time.sleep(0.005 if hot else 0.01)
                    continue
                if infos:
                    now = time.monotonic()
                    vap_probs = self._fresh_vap_probs(now, vap_max_age)
                    for info in infos:
                        try:
                            anchor = now
                            for _ in range(2):
                                if pending_ts:
                                    anchor = pending_ts.popleft()
                            bc = interpret_to_bc(info)
                            should = bool(bc.pop("should_backchannel"))
                            if not should:
                                continue
                            code = str(bc.get("code", ""))
                            if code not in VALID_BC_CODES:
                                LOG.warning("BC code out of range: %s", code)
                                continue
                            if not (CLIPS_DIR / f"{code}.wav").is_file():
                                LOG.warning("BC clip missing: %s", code)
                                continue
                            if vap_probs is not None:
                                p_now_u, p_future_u, p_future_a = vap_probs
                                if p_future_a is not None and p_future_a >= vap_yield_suppress:
                                    LOG.debug(
                                        "BC suppressed by VAP yield: p_future_assistant=%.3f",
                                        p_future_a,
                                    )
                                    self._log_event(
                                        {
                                            "type": "bc_skip",
                                            "reason": "vap_yield",
                                            "code": code,
                                            "p_future_assistant": round(p_future_a, 4),
                                        }
                                    )
                                    continue
                                if (
                                    p_now_u is not None
                                    and p_now_u < vap_speaking_min
                                    and (p_future_u is None or p_future_u < vap_yield_suppress)
                                ):
                                    LOG.debug(
                                        "BC suppressed by VAP terminal: p_now_user=%.3f p_future_user=%s",
                                        p_now_u,
                                        p_future_u,
                                    )
                                    skip: dict = {
                                        "type": "bc_skip",
                                        "reason": "vap_speaking_min",
                                        "code": code,
                                    }
                                    if p_now_u is not None:
                                        skip["p_now_user"] = round(p_now_u, 4)
                                    if p_future_u is not None:
                                        skip["p_future_user"] = round(p_future_u, 4)
                                    self._log_event(skip)
                                    continue
                            gate_state = self.get_state()
                            gate_last_voice = frame_ts if detector.holding else last_voice
                            gate_ok = gate.should_emit(
                                state=gate_state,
                                now=anchor,
                                last_bc_time=last_bc,
                                last_voice_time=gate_last_voice,
                                should_backchannel=should,
                                speech_onset_time=speech_onset,
                            )
                            if not gate_ok:
                                if gate_state != "listening":
                                    reason = "gate_state"
                                elif speech_onset is None or (
                                    anchor - speech_onset
                                ) + 1e-9 < gate.min_speech_sec:
                                    reason = "min_speech"
                                elif gate_last_voice is None or (
                                    anchor - gate_last_voice
                                ) > gate.speech_window_sec:
                                    reason = "speech_window"
                                else:
                                    reason = "cooldown"
                                self._log_event(
                                    {
                                        "type": "bc_skip",
                                        "reason": reason,
                                        "code": code,
                                        "speech_elapsed_sec": (
                                            round(anchor - speech_onset, 3)
                                            if speech_onset is not None
                                            else None
                                        ),
                                    }
                                )
                            else:
                                resolved = resolve_text_bc(code, None)
                                text_info = None
                                partial_text = self._fresh_partial_text(now)
                                usable_partial = usable_partial_text(partial_text, text_min_chars)
                                if usable_partial:
                                    model = self._get_text_bc_model()
                                    if model is not None:
                                        try:
                                            result = model.classify(
                                                usable_partial, prev=self._last_assistant_text()
                                            )
                                        except Exception as exc:
                                            LOG.warning(
                                                "text BC classify failed: %s", type(exc).__name__
                                            )
                                            result = None
                                        if result is not None:
                                            resolved = resolve_text_bc(code, result)
                                            text_info = resolved
                                emit_code = resolved["code"]
                                if emit_code is None:
                                    LOG.debug(
                                        "BC suppressed by text model: source=%s class=%s prob=%s complete=%s",
                                        resolved["source"],
                                        resolved["class"],
                                        resolved["prob"],
                                        resolved.get("complete"),
                                    )
                                    skip: dict = {
                                        "type": "bc_skip",
                                        "reason": resolved["source"],
                                        "code": code,
                                    }
                                    if resolved.get("class") is not None:
                                        skip["class"] = resolved["class"]
                                    if resolved.get("prob") is not None:
                                        skip["prob"] = round(float(resolved["prob"]), 4)
                                    if resolved.get("complete") is not None:
                                        skip["complete"] = round(float(resolved["complete"]), 4)
                                    if partial_text:
                                        skip["partial_text"] = partial_text
                                    self._log_event(skip)
                                    continue
                                if not (CLIPS_DIR / f"{emit_code}.wav").is_file():
                                    LOG.warning("BC clip missing after text resolve: %s", emit_code)
                                    self._log_event(
                                        {
                                            "type": "bc_skip",
                                            "reason": "clip_missing",
                                            "code": emit_code,
                                        }
                                    )
                                    continue
                                if (
                                    same_code_cooldown_sec > 0
                                    and last_code == emit_code
                                    and last_code_anchor is not None
                                    and (anchor - last_code_anchor) < same_code_cooldown_sec
                                ):
                                    LOG.debug(
                                        "BC suppressed: same code %s within %.1fs",
                                        emit_code,
                                        same_code_cooldown_sec,
                                    )
                                    self._log_event(
                                        {
                                            "type": "bc_skip",
                                            "reason": "same_code",
                                            "code": emit_code,
                                            "elapsed_sec": round(anchor - last_code_anchor, 3),
                                            "cooldown_sec": same_code_cooldown_sec,
                                        }
                                    )
                                    continue
                                is_text = resolved["source"] == "text"
                                if is_text:
                                    name = str(resolved["class"])
                                    role = name
                                    p_bc = round(float(resolved["prob"]), 4)
                                else:
                                    name = bc["name"]
                                    role = bc["role"]
                                    p_bc = bc["p_bc"]
                                msg = {
                                    "type": "bc",
                                    "code": emit_code,
                                    "name": name,
                                    "text": BC_TEXTS.get(emit_code, ""),
                                    "role": role,
                                    "clip": f"/clips/{emit_code}.wav",
                                    "p_bc": p_bc,
                                    "bc_source": resolved["source"],
                                    "speech_elapsed_sec": (
                                        round(anchor - speech_onset, 3)
                                        if speech_onset is not None
                                        else None
                                    ),
                                    "_t_arrival": anchor,
                                }
                                if partial_text:
                                    msg["partial_text"] = partial_text
                                msg["acoustic_code"] = code
                                msg["acoustic_name"] = bc["name"]
                                msg["acoustic_role"] = bc["role"]
                                msg["acoustic_p_bc"] = bc["p_bc"]
                                if vap_probs is not None:
                                    p_now_u, p_future_u, p_future_a = vap_probs
                                    if p_now_u is not None:
                                        msg["vap_p_now_user"] = round(p_now_u, 4)
                                    if p_future_u is not None:
                                        msg["vap_p_future_user"] = round(p_future_u, 4)
                                    if p_future_a is not None:
                                        msg["vap_p_future_assistant"] = round(p_future_a, 4)
                                if text_info is not None:
                                    msg["text_class"] = text_info["class"]
                                    msg["text_prob"] = round(float(text_info["prob"]), 4)
                                    if text_info["complete"] is not None:
                                        msg["text_complete"] = round(
                                            float(text_info["complete"]), 4
                                        )
                                with self._state_lock:
                                    can_emit = self._bc_can_emit_locked()
                                    if can_emit:
                                        last_bc = anchor
                                        last_code = emit_code
                                        last_code_anchor = anchor
                                if can_emit:
                                    self.emit(msg)
                                else:
                                    self._log_event(
                                        {
                                            "type": "bc_skip",
                                            "reason": "state_changed",
                                            "code": emit_code,
                                        }
                                    )
                        except Exception as exc:
                            LOG.warning("BC info failed: %s", type(exc).__name__)
                            continue
            except Exception as exc:
                LOG.warning("analysis loop error: %s", type(exc).__name__)
                time.sleep(0.01)
        detector.reset()
        self._turn_detector = None
        aec.stop_reference()

    def _discard_reports(self) -> None:
        while True:
            try:
                rep = self.report_q.get_nowait()
            except queue.Empty:
                return
            rid = str(rep.get("id") or "")
            if not rid:
                continue
            try:
                task_store.get_task_store().ack(rid)
            except Exception as exc:
                LOG.warning("task store ack failed: %s", type(exc).__name__)

    def _drop_queued_report(self, tid: str) -> None:
        kept = []
        while True:
            try:
                rep = self.report_q.get_nowait()
            except queue.Empty:
                break
            if str(rep.get("id")) != tid:
                kept.append(rep)
        for rep in kept:
            self.report_q.put(rep)

    def _handle_delegate_action(
        self,
        action: str,
        task_id: str,
        message: str = "",
        query: str = "",
        precomputed: str | None = None,
    ) -> str | None:
        store = task_store.get_task_store()
        tid = str(task_id or "").strip()
        if action == "list":
            self._log_event({"type": "delegate_action", "action": "list"})
            return None
        if action == "status":
            text = precomputed if precomputed is not None else _delegate_status_text(tid)
            self._log_event(
                {
                    "type": "delegate_action",
                    "action": "status",
                    "task_id": tid or "*",
                    "result": text,
                }
            )
            ev = {
                "type": "agent_log",
                "id": tid or "*",
                "kind": "status",
                "text": text,
            }
            self._log_event(ev)
            self.emit(ev, log=False)
            return text
        if action == "search":
            q = str(query or "").strip()
            text = (
                precomputed
                if precomputed is not None
                else _delegate_search_text(q)
            )
            self._log_event(
                {
                    "type": "delegate_action",
                    "action": "search",
                    "query": q,
                    "result": text,
                }
            )
            ev = {
                "type": "agent_log",
                "id": "search",
                "kind": "search",
                "query": q,
                "text": text,
            }
            self._log_event(ev)
            self.emit(ev, log=False)
            return text
        if action == "steer":
            msg = str(message or "").strip()
            ok = False
            if tid and msg:
                try:
                    steer = getattr(_get_subagent(), "steer", None)
                    if callable(steer):
                        ok = bool(steer(tid, msg))
                except Exception as exc:
                    LOG.warning("agent steer failed: %s", type(exc).__name__)
            text = (
                f"steer 送信: {tid}"
                if ok
                else f"steer 失敗: {tid} は実行中ではない/見つからない"
            )
            self._log_event(
                {
                    "type": "delegate_action",
                    "action": "steer",
                    "task_id": tid,
                    "message": msg,
                    "ok": ok,
                    "result": text,
                }
            )
            steer_ev = {
                "type": "agent_log",
                "id": tid,
                "kind": "steer",
                "message": msg,
                "ok": ok,
                "text": text,
            }
            self._log_event(steer_ev)
            self.emit(steer_ev, log=False)
            return text
        if not tid:
            return None
        self._log_event({"type": "delegate_action", "action": action, "task_id": tid})
        if action == "ack":
            try:
                store.ack(tid)
            except Exception as exc:
                LOG.warning("task store ack failed: %s", type(exc).__name__)
            return None
        rec = None
        try:
            rec = store.get(tid)
        except Exception as exc:
            LOG.warning("task store get failed: %s", type(exc).__name__)
        cancelled = False
        try:
            cancel = getattr(_get_subagent(), "cancel", None)
            if callable(cancel):
                cancelled = bool(cancel(tid))
        except Exception as exc:
            LOG.warning("agent cancel failed: %s", type(exc).__name__)
        if cancelled:
            return "キャンセルした"
        status = str((rec or {}).get("status") or "")
        if status == "done" and not rec.get("reported"):
            try:
                store.mark_status(tid, "cancelled")
                store.ack(tid)
            except Exception as exc:
                LOG.warning("task store cancel failed: %s", type(exc).__name__)
            self._drop_queued_report(tid)
            return "キャンセルした（報告は破棄）"
        if status == "cancelled":
            return "既に中止済み"
        return "実行中ではない/見つからない"

    def _record_compact_event(
        self,
        *,
        auto: bool,
        tokens_before: int,
        tokens_after: int,
        removed_messages: int,
        summary: str | None,
        instructions: str | None,
        error: str | None,
        emit_ws: bool,
        compacted: bool = True,
    ) -> None:
        if emit_ws:
            self.emit(
                {
                    "type": "context_compacted",
                    "auto": auto,
                    "compacted": compacted,
                    "tokens_before": tokens_before,
                    "tokens_after": tokens_after,
                    "removed_messages": removed_messages,
                    "summary_length": len(summary or ""),
                },
                log=False,
            )
        self._log_event(
            {
                "type": "compact",
                "auto": auto,
                "tokens_before": tokens_before,
                "tokens_after": tokens_after,
                "removed_messages": removed_messages,
                "instructions": _compact_instructions_for_log(instructions),
                "error": error,
            }
        )

    def _auto_compact_history(self, gen: int | None) -> list[dict]:
        with self._state_lock:
            if self._closed or self._stop.is_set():
                return list(self.history)
            if gen is not None and self._gen != gen:
                return list(self.history)
            snapshot = [dict(m) for m in self.history]
        try:
            result = maybe_compact(snapshot, summarizer=_llm_summarize)
        except Exception as exc:
            LOG.warning("auto compaction error: %s", type(exc).__name__)
            return snapshot
        if result.compacted:
            with self._state_lock:
                if (
                    self._closed
                    or self._stop.is_set()
                    or (gen is not None and self._gen != gen)
                ):
                    LOG.warning("auto compaction discarded: turn superseded")
                    return snapshot
                self.history = [dict(m) for m in result.history]
            self._save_conversation()
            self._record_compact_event(
                auto=True,
                tokens_before=result.tokens_before,
                tokens_after=result.tokens_after,
                removed_messages=result.removed_messages,
                summary=result.summary,
                instructions=None,
                error=None,
                emit_ws=True,
            )
            return [dict(m) for m in result.history]
        if result.error:
            with self._state_lock:
                if (
                    self._closed
                    or self._stop.is_set()
                    or (gen is not None and self._gen != gen)
                ):
                    LOG.warning("auto compaction failure discarded: turn superseded")
                    return snapshot
            LOG.warning("auto compaction failed: %s", result.error)
            self._record_compact_event(
                auto=True,
                tokens_before=result.tokens_before,
                tokens_after=result.tokens_after,
                removed_messages=result.removed_messages,
                summary=None,
                instructions=None,
                error=result.error,
                emit_ws=False,
            )
        return snapshot

    def _apply_manual_compaction(self, requests: list, gen: int | None) -> None:
        for req in requests[:1]:
            instructions = str((req or {}).get("instructions") or "")
            with self._state_lock:
                if self._closed or self._stop.is_set():
                    return
                if gen is not None and self._gen != gen:
                    return
                snapshot = [dict(m) for m in self.history]
            try:
                result = maybe_compact(
                    snapshot,
                    summarizer=_llm_summarize,
                    custom_instructions=instructions or None,
                    force=True,
                )
            except Exception as exc:
                with self._state_lock:
                    if (
                        self._closed
                        or self._stop.is_set()
                        or (gen is not None and self._gen != gen)
                    ):
                        LOG.warning("manual compaction discarded: turn superseded")
                        return
                LOG.warning("manual compaction error: %s", type(exc).__name__)
                error = type(exc).__name__
                tokens = history_tokens(snapshot)
                self._record_compact_event(
                    auto=False,
                    tokens_before=tokens,
                    tokens_after=tokens,
                    removed_messages=0,
                    summary=None,
                    instructions=instructions,
                    error=error,
                    emit_ws=False,
                )
                self.emit(
                    {"type": "error", "message": "会話の圧縮に失敗した"}, log=False
                )
                continue
            if result.compacted:
                with self._state_lock:
                    if (
                        self._closed
                        or self._stop.is_set()
                        or (gen is not None and self._gen != gen)
                    ):
                        LOG.warning("manual compaction discarded: turn superseded")
                        return
                    self.history = [dict(m) for m in result.history]
                self._save_conversation()
                self._record_compact_event(
                    auto=False,
                    tokens_before=result.tokens_before,
                    tokens_after=result.tokens_after,
                    removed_messages=result.removed_messages,
                    summary=result.summary,
                    instructions=instructions,
                    error=None,
                    emit_ws=True,
                )
                continue
            with self._state_lock:
                if (
                    self._closed
                    or self._stop.is_set()
                    or (gen is not None and self._gen != gen)
                ):
                    LOG.warning("manual compaction discarded: turn superseded")
                    return
            if result.error:
                LOG.warning("manual compaction failed: %s", result.error)
                self._record_compact_event(
                    auto=False,
                    tokens_before=result.tokens_before,
                    tokens_after=result.tokens_after,
                    removed_messages=result.removed_messages,
                    summary=None,
                    instructions=instructions,
                    error=result.error,
                    emit_ws=False,
                )
                self.emit(
                    {"type": "error", "message": "会話の圧縮に失敗した"}, log=False
                )
                continue
            LOG.info("manual compaction skipped: nothing to compact")
            self._record_compact_event(
                auto=False,
                tokens_before=result.tokens_before,
                tokens_after=result.tokens_after,
                removed_messages=result.removed_messages,
                summary=None,
                instructions=instructions,
                error=None,
                emit_ws=True,
                compacted=False,
            )

    def _handle_report(self, rep: dict) -> None:
        rid = rep.get("id")
        if rid:
            try:
                rec = task_store.get_task_store().get(str(rid))
            except Exception:
                rec = None
            if rec is not None and (
                rec.get("status") == "cancelled" or rec.get("reported")
            ):
                return
        with self._state_lock:
            if self._closed or self._stop.is_set():
                return
            if (
                not self.active
                or self.state != "listening"
                or self._user_busy_locked(time.time())
            ):
                self.report_q.put(rep)
                return
            gen = self._gen
        ok = bool(rep.get("ok"))
        goal = str(rep.get("goal") or "")
        result = str(rep.get("result") or "")
        error = str(rep.get("error") or "")
        partial = str(rep.get("partial_result") or "")
        attachments = attach.snapshot_attachments(rep.get("attachments"))
        if ok:
            result_text = result
            tail = "これをユーザーに簡潔に報告して。前置き不要、音声で読み上げるので1〜3文。"
        else:
            if partial:
                if error == "timeout":
                    result_text = f"タイムアウトしましたが途中経過: {partial}"
                else:
                    result_text = f"失敗（{error}） 途中経過: {partial}"
            else:
                result_text = f"失敗（{error}）"
            tail = "これをユーザーに簡潔に報告して。失敗したことを自分の言葉で短く詫びて。前置き不要、音声で読み上げるので1〜3文。"
        attach_note = ""
        if attachments:
            names = "、".join(a["name"] for a in attachments)
            attach_note = (
                f"\nユーザーに見せる添付: {len(attachments)} 件（{names}）。"
                "これらに軽く触れて報告して。"
            )
        report_text = (
            f"（システム通知：サブエージェントの調査が終わった）\n依頼ID: {rep.get('id')}\n"
            f"依頼: {goal}\n結果:\n{result_text}\n\n{tail}{attach_note}"
        )
        if not rep.get("_agent_done_emitted"):
            rep["_agent_done_emitted"] = True
            attempts = rep.get("attempts")
            depends_on = str(rep.get("depends_on") or "")
            rec_done = None
            if rid:
                try:
                    rec_done = task_store.get_task_store().get(str(rid))
                except Exception:
                    rec_done = None
            if rec_done:
                if attempts is None:
                    attempts = rec_done.get("attempts")
                if not depends_on:
                    depends_on = str(rec_done.get("depends_on") or "")
            done_msg = {
                "type": "agent_task",
                "id": rep.get("id"),
                "status": "done",
                "goal": goal,
                "result": result_text[:2000],
                "ok": ok,
                "error": error,
                "attempts": int(attempts or 0),
            }
            if depends_on:
                done_msg["depends_on"] = depends_on
            if rep.get("timeout_sec") is not None:
                done_msg["timeout_sec"] = rep["timeout_sec"]
            if partial:
                done_msg["partial_result"] = partial
            if attachments:
                done_msg["attachments"] = [dict(a) for a in attachments]
            self.emit(done_msg)
        spoken: list[str] = []
        stream = None
        requeued = False
        emitted = False
        carry = ""
        t_stream0 = time.monotonic()
        t_llm = t_stream0
        try:
            history_snapshot = self._auto_compact_history(gen)
            with self._state_lock:
                if not self._closed and not self._stop.is_set() and (
                    not self.active
                    or self._gen != gen
                    or self._user_busy_locked(time.time())
                ):
                    requeued = True
            if not requeued:
                stream = generate_reply_stream(history_snapshot, report_text)
                try:
                    for chunk in stream:
                        combined = carry + chunk
                        display = _strip_acting_tags(combined)
                        if not display:
                            carry = combined
                            continue
                        raw = combined
                        carry = ""
                        with self._state_lock:
                            if self._closed or self._stop.is_set():
                                break
                            if not self.active or self._gen != gen:
                                # Interrupted before any emit: requeue for the next listening turn.
                                if not emitted:
                                    requeued = True
                                break
                            first = not spoken
                            if first:
                                if (
                                    self.state != "listening"
                                    or self._user_busy_locked(time.time())
                                ):
                                    requeued = True
                                    break
                                t_llm = time.monotonic()
                                first_msg = {"type": "assistant_text", "text": display}
                                if attachments:
                                    first_msg["attachments"] = [dict(a) for a in attachments]
                                self.emit(first_msg)
                                emitted = True
                                if self._apply_state_locked("speaking"):
                                    self.emit({"type": "state", "value": "speaking"})
                            else:
                                self.emit(
                                    {"type": "assistant_text", "text": display, "append": True}
                                )
                        t_synth0 = time.monotonic()
                        tts_text = _tts_text_for_chunk(raw, display)
                        path = Path(synthesize_speech(tts_text))
                        t_tts = time.monotonic()
                        with self._state_lock:
                            if (
                                self._closed
                                or self._stop.is_set()
                                or not self.active
                                or self._gen != gen
                            ):
                                break
                            if first:
                                timings = {
                                    "llm_ms": round((t_llm - t_stream0) * 1000.0, 1),
                                    "tts_ms": round((t_tts - t_synth0) * 1000.0, 1),
                                    "total_ms": round((t_tts - t_stream0) * 1000.0, 1),
                                }
                            else:
                                timings = {"tts_ms": round((t_tts - t_synth0) * 1000.0, 1)}
                            self.emit(
                                {
                                    "type": "say",
                                    "id": path.stem,
                                    "text": display,
                                    "url": f"/audio/{path.name}",
                                    "timings": timings,
                                    "gen": gen if gen is not None else self._gen,
                                }
                            )
                            spoken.append(display)
                finally:
                    close = getattr(stream, "close", None)
                    if close:
                        close()
            if requeued:
                with self._state_lock:
                    if not self._closed and not self._stop.is_set():
                        self.report_q.put(rep)
                return
            if not spoken and carry.strip():
                raise LLMGenerationError("acting-tag-only reply")
        except Exception as exc:
            LOG.warning("report turn failed: %s", type(exc).__name__)
        if not spoken:
            retry = False
            acked = False
            with self._state_lock:
                closed = self._closed or self._stop.is_set()
                if not closed:
                    attempts = int(rep.get("_report_attempts") or 0) + 1
                    rep["_report_attempts"] = attempts
                    if attempts < 2 and not emitted:
                        self.report_q.put(rep)
                        retry = True
                    elif self.active and self._gen == gen:
                        self._log_event(
                            {
                                "type": "error",
                                "kind": "error",
                                "message": "応答の生成に失敗した",
                            }
                        )
                        self.emit(
                            {"type": "error", "message": "応答の生成に失敗した"}, log=False
                        )
                        if self._apply_state_locked("listening"):
                            self.emit({"type": "state", "value": "listening"})
                if not retry:
                    acked = bool(rid)
            if acked:
                try:
                    task_store.get_task_store().ack(str(rid))
                except Exception as exc:
                    LOG.warning("task store ack failed: %s", type(exc).__name__)
        else:
            history_updated = False
            notify_content = "（システム通知：サブエージェントの結果が届いた）"
            if attachments:
                root = _attach_store()
                lines = [notify_content]
                for a in attachments:
                    real = ""
                    if root is not None:
                        meta = attach.load_meta(root, a["id"])
                        if meta is not None:
                            path_obj = attach.attachment_file(root, meta, a["id"])
                            if path_obj is not None:
                                real = str(path_obj.resolve())
                    lines.append(f"- {a['name']} URL: {a['url']} 実パス: {real}")
                notify_content = "\n".join(lines)
            with self._state_lock:
                if self.active and self._gen == gen:
                    self.history.extend(
                        [
                            {
                                "role": "user",
                                "content": notify_content,
                            },
                            {"role": "assistant", "content": "".join(spoken)},
                        ]
                    )
                    history_updated = True
            if history_updated:
                self._save_conversation()
            if rid:
                try:
                    task_store.get_task_store().ack(str(rid))
                except Exception as exc:
                    LOG.warning("task store ack failed: %s", type(exc).__name__)
        self._save_conversation()

    def _turn_loop(self) -> None:
        while not self._stop.is_set():
            item = None
            try:
                item = self.turn_q.get(timeout=0.1)
            except queue.Empty:
                with self._state_lock:
                    ready = (
                        self.active
                        and not self._stop.is_set()
                        and self.state == "listening"
                        and not self._user_busy_locked(time.time())
                    )
                if ready:
                    try:
                        report = self.report_q.get_nowait()
                    except queue.Empty:
                        report = None
                    if report is not None:
                        self._handle_report(report)
                continue
            if item is None:
                break
            if len(item) == 4:
                _, text, turn_ctx, gen = item
                text_input = True
            elif len(item) == 3:
                utt, turn_ctx, gen = item
                text_input = False
            else:
                utt, turn_ctx = item
                gen = None
                text_input = False
            with self._state_lock:
                if not self.active or (gen is not None and self._gen != gen):
                    continue
            try:
                t_stt0 = time.monotonic()
                if text_input:
                    user_text = text
                else:
                    user_text = transcribe(utt)
                t_stt = time.monotonic()
                raw_attachments = turn_ctx.get("attachments") or []
                raw_paths = turn_ctx.get("paths") or []
                with self._state_lock:
                    if not self.active or (gen is not None and self._gen != gen):
                        continue
                    if not user_text and not raw_attachments:
                        self._partial_emit_text = ""
                        self._partial_emit_ts = 0.0
                        self.emit({"type": "partial_text", "text": ""})
                        dropped_reason = getattr(user_text, "dropped_reason", None)
                        if dropped_reason:
                            self.emit(
                                {
                                    "type": "stt_dropped",
                                    "reason": dropped_reason,
                                    "text": getattr(user_text, "dropped_text", "") or "",
                                    "no_speech_prob": getattr(user_text, "no_speech_prob", None),
                                    "avg_logprob": getattr(user_text, "avg_logprob", None),
                                }
                            )
                        if self._apply_state_locked("listening"):
                            self.emit({"type": "state", "value": "listening"})
                        continue
                    user_msg = {"type": "user_text", "text": user_text}
                    if raw_attachments:
                        user_msg["attachments"] = [dict(a) for a in raw_attachments]
                    nsp = getattr(user_text, "no_speech_prob", None)
                    lp = getattr(user_text, "avg_logprob", None)
                    if nsp is not None:
                        user_msg["no_speech_prob"] = nsp
                    if lp is not None:
                        user_msg["avg_logprob"] = lp
                    self.emit(user_msg)
                speech_end = float(turn_ctx.get("t_speech_end", t_stt0))
                spoken: list[str] = []
                prev_text = user_text
                llm_text = user_text
                if raw_attachments:
                    block_entries = []
                    for idx, raw_att in enumerate(raw_attachments):
                        path_val = raw_paths[idx] if idx < len(raw_paths) else ""
                        block_entries.append(
                            {
                                **raw_att,
                                "path": str(Path(path_val).resolve()) if path_val else "",
                            }
                        )
                    llm_text = user_text + "\n\n" + attach.llm_block(block_entries)
                delegations: list[dict] = []
                emotions: list[str] = []
                delegate_errors: list[str] = []
                compact_requests: list[dict] = []
                history_snapshot = self._auto_compact_history(gen)
                if generate_reply_stream is _ORIGINAL_GENERATE_REPLY_STREAM:
                    stream = generate_reply_stream(
                        history_snapshot,
                        llm_text,
                        delegations,
                        emotions=emotions,
                        delegate_errors=delegate_errors,
                        compact_requests=compact_requests,
                    )
                else:
                    stream = generate_reply_stream(history_snapshot, llm_text)
                try:
                    carry = ""
                    for chunk in stream:
                        combined = carry + chunk
                        display = _strip_acting_tags(combined)
                        if not display:
                            carry = combined
                            continue
                        raw = combined
                        carry = ""
                        with self._state_lock:
                            if not self.active or (gen is not None and self._gen != gen):
                                break
                            first = not spoken
                            if first:
                                t_llm = time.monotonic()
                            if first:
                                self.emit({"type": "assistant_text", "text": display})
                                if self._apply_state_locked("speaking"):
                                    self.emit({"type": "state", "value": "speaking"})
                            else:
                                self.emit(
                                    {
                                        "type": "assistant_text",
                                        "text": display,
                                        "append": True,
                                    }
                                )
                        t_synth0 = time.monotonic()
                        tts_text = _tts_text_for_chunk(raw, display, prev_text)
                        path = Path(synthesize_speech(tts_text))
                        prev_text = display
                        t_tts = time.monotonic()
                        with self._state_lock:
                            if not self.active or (gen is not None and self._gen != gen):
                                break
                            if first:
                                timings = {
                                    "vad_silence_ms": round((t_stt0 - speech_end) * 1000.0, 1),
                                    "stt_ms": round((t_stt - t_stt0) * 1000.0, 1),
                                    "llm_ms": round((t_llm - t_stt) * 1000.0, 1),
                                    "tts_ms": round((t_tts - t_synth0) * 1000.0, 1),
                                    "total_ms": round((t_tts - t_stt0) * 1000.0, 1),
                                    "first_audio_ms": round((t_tts - speech_end) * 1000.0, 1),
                                }
                                hold_ms_value = round(float(turn_ctx.get("hold_ms", 0.0)), 1)
                                if hold_ms_value > 0:
                                    timings["hold_ms"] = hold_ms_value
                                LOG.info("turn timings %s", timings)
                            else:
                                timings = {
                                    "tts_ms": round((t_tts - t_synth0) * 1000.0, 1),
                                }
                            self.emit(
                                {
                                    "type": "say",
                                    "id": path.stem,
                                    "text": display,
                                    "url": f"/audio/{path.name}",
                                    "timings": timings,
                                    "gen": gen if gen is not None else self._gen,
                                }
                            )
                            spoken.append(display)
                finally:
                    close = getattr(stream, "close", None)
                    if close:
                        close()
                if delegate_errors:
                    with self._state_lock:
                        still = (
                            self.active
                            and (gen is None or self._gen == gen)
                            and not self._stop.is_set()
                        )
                    if still:
                        for err in delegate_errors:
                            self._log_event(
                                {
                                    "type": "delegate_action",
                                    "action": "submit",
                                    "error": str(err),
                                }
                            )
                            self.emit(
                                {
                                    "type": "error",
                                    "message": f"依頼を受け付けられませんでした: {err}",
                                },
                                log=False,
                            )
                if emotions:
                    with self._state_lock:
                        still = (
                            self.active
                            and (gen is None or self._gen == gen)
                            and not self._stop.is_set()
                        )
                        if still:
                            for emotion in emotions:
                                self.emit({"type": "emotion", "emotion": emotion})
                        else:
                            LOG.debug("emotion dropped: turn superseded")
                if not spoken and carry.strip():
                    raise LLMGenerationError("acting-tag-only reply")
                if spoken:
                    history_updated = False
                    with self._state_lock:
                        if self.active and (gen is None or self._gen == gen):
                            self.history.extend(
                                [
                                    {"role": "user", "content": llm_text},
                                    {"role": "assistant", "content": "".join(spoken)},
                                ]
                            )
                            history_updated = True
                    if history_updated:
                        self._save_conversation()
                if compact_requests:
                    self._apply_manual_compaction(compact_requests, gen)
                if delegations:
                    with self._state_lock:
                        still = not self._closed and not self._stop.is_set()
                    if still:
                        for delegation in delegations:
                            action = str(delegation.get("action") or "submit")
                            if action in (
                                "cancel",
                                "ack",
                                "list",
                                "steer",
                                "status",
                                "search",
                            ):
                                self._handle_delegate_action(
                                    action,
                                    str(delegation.get("task_id") or ""),
                                    message=str(delegation.get("task") or ""),
                                    query=str(delegation.get("query") or ""),
                                    precomputed=delegation.get("result"),
                                )
                                continue
                            task = str(delegation.get("task") or "").strip()
                            if not task:
                                continue
                            timeout_sec = float(delegation["timeout_sec"])
                            depends_on = str(delegation.get("depends_on") or "").strip()
                            retries = delegation.get("retries")
                            with self._state_lock:
                                still = not self._closed and not self._stop.is_set()
                            if not still:
                                break
                            try:
                                tid = task_store.get_task_store().create(
                                    goal=task,
                                    task=task,
                                    timeout_sec=timeout_sec,
                                    session_id=self.session_id,
                                    depends_on=depends_on,
                                )
                            except ValueError as exc:
                                LOG.warning("delegate submit rejected: %s", exc)
                                self._log_event(
                                    {
                                        "type": "delegate_action",
                                        "action": "submit",
                                        "error": str(exc),
                                    }
                                )
                                self.emit(
                                    {
                                        "type": "error",
                                        "message": f"依頼を受け付けられませんでした: {exc}",
                                    },
                                    log=False,
                                )
                                continue
                            except Exception as exc:
                                LOG.warning("task store create failed: %s", type(exc).__name__)
                                tid = None
                            holder = {
                                "id": tid,
                                "queued": False,
                                "started": False,
                                "started_emitted": False,
                                "ready": False,
                                "pending_events": [],
                                "pending_done": None,
                                "cancelled_emitted": False,
                            }

                            def queue_report(
                                res,
                                task=task,
                                holder=holder,
                                timeout_sec=timeout_sec,
                                depends_on=depends_on,
                            ):
                                report = {
                                    "id": res.get("id") or holder["id"],
                                    "goal": task,
                                    "ok": bool(res.get("ok")),
                                    "result": str(res.get("result") or ""),
                                    "error": str(res.get("error") or ""),
                                    "task": str(res.get("task") or task),
                                    "timeout_sec": timeout_sec,
                                    "partial_result": str(res.get("partial_result") or ""),
                                    "attempts": res.get("attempts"),
                                    "depends_on": str(depends_on or ""),
                                }
                                if res.get("attachments"):
                                    report["attachments"] = [
                                        dict(a) for a in res["attachments"]
                                    ]
                                self.report_q.put(report)

                            def emit_started(
                                holder=holder,
                                task=task,
                                timeout_sec=timeout_sec,
                                queue_report=queue_report,
                                depends_on=depends_on,
                            ):
                                if not holder["ready"] or holder["started_emitted"]:
                                    return
                                if self._closed or self._stop.is_set():
                                    return
                                holder["started_emitted"] = True
                                started_msg = {
                                    "type": "agent_task",
                                    "id": holder["id"],
                                    "status": "started",
                                    "goal": task,
                                    "timeout_sec": timeout_sec,
                                    "attempts": 1,
                                }
                                if depends_on:
                                    started_msg["depends_on"] = depends_on
                                self.emit(started_msg)
                                for ev in holder["pending_events"]:
                                    self.emit(
                                        {"type": "agent_log", "id": holder["id"], **ev},
                                        log=False,
                                    )
                                holder["pending_events"].clear()
                                if holder["pending_done"] is not None:
                                    res = holder["pending_done"]
                                    holder["pending_done"] = None
                                    queue_report(res, task=task, holder=holder, timeout_sec=timeout_sec)

                            def on_started(
                                tid,
                                holder=holder,
                                task=task,
                                timeout_sec=timeout_sec,
                                emit_started=emit_started,
                            ):
                                try:
                                    task_store.get_task_store().set_attempts(tid, 1)
                                except Exception:
                                    pass
                                with self._state_lock:
                                    holder["started"] = True
                                    if holder["ready"]:
                                        emit_started(holder=holder, task=task, timeout_sec=timeout_sec)

                            # Tasks live for the WS session, not a turn generation:
                            # barge-in and stop/start (pause/resume) keep the confirmed
                            # tool call running and report its result after resume.
                            def on_event(ev, holder=holder, tid=tid):
                                if isinstance(ev, dict) and ev.get("kind") == "retry" and tid:
                                    try:
                                        task_store.get_task_store().set_attempts(
                                            tid, int(ev.get("attempt") or 0)
                                        )
                                    except Exception:
                                        pass
                                with self._state_lock:
                                    if self._closed or self._stop.is_set():
                                        return
                                    if holder["started_emitted"]:
                                        self.emit(
                                            {"type": "agent_log", "id": holder["id"], **ev},
                                            log=False,
                                        )
                                    else:
                                        holder["pending_events"].append(ev)

                            def on_done(
                                res,
                                task=task,
                                holder=holder,
                                timeout_sec=timeout_sec,
                                queue_report=queue_report,
                                tid=tid,
                            ):
                                err = str(res.get("error") or "")
                                is_cancelled = err == "cancelled"
                                if tid:
                                    try:
                                        store = task_store.get_task_store()
                                        prev = store.get(tid)
                                        if prev is not None and prev.get("status") == "cancelled":
                                            is_cancelled = True
                                        partial = str(res.get("partial_result") or "")
                                        attempts = res.get("attempts")
                                        if is_cancelled:
                                            store.mark_done(
                                                tid,
                                                ok=False,
                                                result="",
                                                error="cancelled",
                                                attempts=attempts,
                                            )
                                        else:
                                            store.mark_done(
                                                tid,
                                                ok=bool(res.get("ok")),
                                                result=str(res.get("result") or ""),
                                                error=err,
                                                partial_result=partial,
                                                attempts=attempts,
                                            )
                                        latest = store.get(tid)
                                        if (
                                            latest is not None
                                            and latest.get("status") == "cancelled"
                                        ):
                                            is_cancelled = True
                                    except Exception as exc:
                                        LOG.warning(
                                            "task store mark_done failed: %s",
                                            type(exc).__name__,
                                        )
                                if bool(res.get("ok")) and not is_cancelled:
                                    root = _attach_store()
                                    if root is not None:
                                        try:
                                            got = attach.ingest_outbox(
                                                root,
                                                str(res.get("id") or tid or holder["id"] or ""),
                                            )
                                        except Exception as exc:
                                            LOG.warning(
                                                "attachment outbox ingest failed: %s",
                                                type(exc).__name__,
                                            )
                                            got = []
                                        if got:
                                            res = dict(res)
                                            res["attachments"] = got
                                with self._state_lock:
                                    if self._closed or self._stop.is_set():
                                        if tid:
                                            try:
                                                task_store.get_task_store().ack(tid)
                                            except Exception as exc:
                                                LOG.warning(
                                                    "task store ack failed: %s",
                                                    type(exc).__name__,
                                                )
                                        return
                                    if is_cancelled:
                                        if not holder["cancelled_emitted"]:
                                            holder["cancelled_emitted"] = True
                                            self.emit(
                                                {
                                                    "type": "agent_task",
                                                    "id": tid or holder["id"] or res.get("id"),
                                                    "status": "cancelled",
                                                    "goal": task,
                                                    "timeout_sec": timeout_sec,
                                                }
                                            )
                                        return
                                    if holder["started_emitted"] or holder["ready"]:
                                        queue_report(res)
                                    else:
                                        holder["pending_done"] = res

                            try:
                                pool = _get_subagent()
                                submit_kw = {
                                    "timeout_sec": timeout_sec,
                                    "on_event": on_event,
                                    "on_done": on_done,
                                    "on_started": on_started,
                                }
                                try:
                                    params = inspect.signature(pool.submit).parameters
                                except (TypeError, ValueError):
                                    params = {}
                                if tid is not None and "task_id" in params:
                                    submit_kw["task_id"] = tid
                                if retries is not None and "retries" in params:
                                    submit_kw["retries"] = retries
                                if depends_on and "depends_on" in params:
                                    submit_kw["depends_on"] = depends_on
                                    if "dep_resolver" in params:

                                        def dep_resolver(dep_id):
                                            try:
                                                return task_store.get_task_store().get(
                                                    str(dep_id)
                                                )
                                            except Exception:
                                                return None

                                        submit_kw["dep_resolver"] = dep_resolver
                                task_id = pool.submit(task, **submit_kw)
                            except Exception as exc:
                                LOG.warning("agent submit failed: %s", type(exc).__name__)
                                if tid:
                                    try:
                                        task_store.get_task_store().mark_done(
                                            tid, ok=False, error="submit failed"
                                        )
                                    except Exception:
                                        pass
                                continue
                            holder["id"] = tid or task_id
                            with self._state_lock:
                                allowed = not self._closed and not self._stop.is_set()
                                if allowed:
                                    holder["queued"] = True
                                    self.emit(
                                        {
                                            "type": "agent_task",
                                            "id": task_id,
                                            "status": "queued",
                                            "goal": task,
                                            "timeout_sec": timeout_sec,
                                        }
                                    )
                                    holder["ready"] = True
                                    if holder["started"]:
                                        emit_started(
                                            holder=holder, task=task, timeout_sec=timeout_sec
                                        )
                                    elif holder["pending_done"] is not None:
                                        res = holder["pending_done"]
                                        holder["pending_done"] = None
                                        queue_report(
                                            res, task=task, holder=holder, timeout_sec=timeout_sec
                                        )
            except Exception as exc:
                LOG.warning("turn failed: %s", type(exc).__name__)
                with self._state_lock:
                    if self.active and (gen is None or self._gen == gen):
                        self._log_event(
                            {
                                "type": "error",
                                "kind": "error",
                                "message": "応答の生成に失敗した",
                            }
                        )
                        self.emit(
                            {"type": "error", "message": "応答の生成に失敗した"},
                            log=False,
                        )
                        if self.state != "idle":
                            if self._apply_state_locked("listening"):
                                self.emit({"type": "state", "value": "listening"})
            self._save_conversation()

    async def _sender_loop(self, conn: _ClientConn) -> None:
        try:
            while True:
                msg = await conn.q.get()
                if msg is None:
                    break
                msg = dict(msg)
                if "_t_arrival" in msg:
                    t_arrival = msg.pop("_t_arrival")
                    msg["latency_ms"] = round((time.monotonic() - t_arrival) * 1000.0, 2)
                try:
                    await conn.ws.send_json(msg)
                except Exception as exc:
                    LOG.warning("ws send failed cid=%s type=%s: %s", conn.id, msg.get("type"), type(exc).__name__)
                    try:
                        await conn.ws.close()
                    except Exception:
                        pass
                    break
        except asyncio.CancelledError:
            pass

    def _init_workers_once(self) -> bool:
        with self._start_lock:
            if self._started:
                return True
            try:
                self.engine, self._owns_engine = _acquire_bc_engine(self)
            except Exception as exc:
                if isinstance(exc, RuntimeError) and "shutting down" in str(exc):
                    LOG.warning("BC engine unavailable: %s", type(exc).__name__)
                    return False
                LOG.warning("BC engine unavailable: %s", type(exc).__name__)
                self.engine = None
            self._partial_enabled = self._partial_thread_enabled()
            if not os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("BC_TEXT", "1") != "0":
                self._text_bc_preload_started = True
                threading.Thread(target=self._preload_text_bc, daemon=True).start()
            self.analysis_thread = threading.Thread(target=self._analysis_loop, daemon=True)
            self.turn_thread = threading.Thread(target=self._turn_loop, daemon=True)
            self.analysis_thread.start()
            self.turn_thread.start()
            if self._partial_enabled:
                timeout_sec = env_float_guarded(
                    "BC_TEXT_PARTIAL_TIMEOUT_SEC", 2.0, min_value=0.0, exclusive_min=True
                )
                self._partial_thread = threading.Thread(
                    target=partial_stt_loop,
                    kwargs={
                        "buffer": self._partial_buf,
                        "stop_event": self._stop,
                        "is_listening": lambda: self.active and self.get_state() == "listening",
                        "transcribe_fn": lambda audio: transcribe_partial(
                            audio, timeout_sec=timeout_sec
                        ),
                        "on_text": self._set_partial_text,
                        "get_epoch": lambda: self._partial_epoch,
                    },
                    daemon=True,
                )
                self._partial_thread.start()
            self._started = True
            return True

    async def start_client(self, cid: int) -> bool:
        ok = await asyncio.to_thread(self._init_workers_once)
        if not ok:
            return False
        with self._clients_lock:
            conn = self.clients.get(cid)
        if conn is None:
            return False
        if conn.sender_task is None or conn.sender_task.done():
            conn.sender_task = asyncio.create_task(self._sender_loop(conn))
        return True

    async def serve(self, ws: WebSocket, cid: int) -> None:
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    with self._state_lock:
                        accept_frames = (
                            self.active and self.capturing and self._mic_owner == cid
                        )
                    if accept_frames:
                        frame = pcm16_to_float32(msg["bytes"])
                        if frame.size:
                            self.mic_q.put((time.monotonic(), frame))
                elif msg.get("text") is not None:
                    self._handle_json(msg["text"], cid)
        except WebSocketDisconnect:
            pass

    async def detach(self, cid: int) -> None:
        with self._clients_lock:
            conn = self.clients.pop(cid, None)
        if conn is not None and conn.sender_task is not None:
            conn.sender_task.cancel()
            try:
                await conn.sender_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        with self._state_lock:
            prev_state = self.state
            was_owner = self._mic_owner == cid
            changed_idle = False
            if was_owner:
                self._mic_owner = None
                self._gen += 1
                self.active = False
                self.capturing = False
                self.mic_q.put(("playback_stop", None))
                self._reset_partial_locked()
                changed_idle = self._apply_state_locked("idle")
            with self._clients_lock:
                live_ids = set(self.clients.keys())
            with self._pending_lock:
                for pending in self._playback_pending.values():
                    pending.discard(cid)
                    pending.intersection_update(live_ids)
                current_pending = self._playback_pending.get(self._gen)
                pending_empty = current_pending is not None and not current_pending
                if pending_empty:
                    self._playback_pending.pop(self._gen, None)
            changed_listening = False
            if self.state == "speaking" and pending_empty:
                changed_listening = self._apply_state_locked("listening")
        if was_owner and prev_state == "speaking":
            self.emit({"type": "flush", "silent": True})
        if changed_idle:
            self.emit({"type": "state", "value": "idle"})
        elif changed_listening:
            self.emit({"type": "state", "value": "listening"})

    async def run(self, ws: WebSocket) -> None:
        cid = self.register_client(ws)
        try:
            ok = await self.start_client(cid)
            if not ok:
                try:
                    await ws.close(code=1011)
                except Exception:
                    pass
                return
            await self.serve(ws, cid)
        finally:
            await self.detach(cid)
            if self.client_count() == 0:
                await self.close()

    async def close(self) -> None:
        if self._close_lock is None:
            self._close_lock = asyncio.Lock()
        async with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._stop.set()
            with self._state_lock:
                self.active = False
                self._gen += 1
            self._discard_reports()
            self.turn_q.put(None)
            threads = (self.analysis_thread, self.turn_thread, self._partial_thread)
            cancelled = False
            try:
                for thread in threads:
                    if thread is not None and thread.is_alive():
                        await asyncio.to_thread(thread.join, 2.0)
            except asyncio.CancelledError:
                cancelled = True
                for thread in threads:
                    if thread is not None and thread.is_alive():
                        try:
                            thread.join(timeout=2.0)
                        except Exception:
                            pass
            finally:
                if self.engine is not None:
                    engine, self.engine = self.engine, None
                    if self._owns_engine:
                        if cancelled:
                            _close_quietly(engine)
                        else:
                            try:
                                await asyncio.to_thread(engine.close)
                            except asyncio.CancelledError:
                                cancelled = True
                                _close_quietly(engine)
                            except Exception:
                                pass
                    else:
                        healthy = self.analysis_thread is None or not self.analysis_thread.is_alive()
                        _release_bc_engine(engine, healthy, self)
                self._save_conversation()
            if cancelled:
                return


_LOCAL_ORIGIN_HOSTS = {"localhost", "127.0.0.1", "::1"}
_current: Session | None = None
_session_lock = threading.Lock()


def _origin_allowed(origin: str | None, host: str | None = None) -> bool:
    if not origin:
        return True
    try:
        parts = urlsplit(origin)
    except Exception:
        return False
    if parts.scheme not in ("http", "https") or parts.path not in ("", "/"):
        return False
    override = os.environ.get("AIZUCHI_ALLOWED_ORIGINS", "")
    if override.strip():
        allowed = {o.strip().rstrip("/") for o in override.split(",") if o.strip()}
        return origin.strip().rstrip("/") in allowed
    if host and parts.netloc.lower() == host.strip().lower():
        return True
    return parts.scheme == "http" and parts.hostname in _LOCAL_ORIGIN_HOSTS


@app.middleware("http")
async def _nosniff(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    return response


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    global _current
    if not _origin_allowed(ws.headers.get("origin"), ws.headers.get("host")):
        await ws.close(code=1008)
        return
    await ws.accept()
    while True:
        wait_sess = None
        with _session_lock:
            session = _current
            if session is None:
                session = Session()
                _current = session
            if session._closing or session._closed:
                wait_sess = session
                session = None
            else:
                cid = session.register_client(ws)
        if session is not None:
            break
        await asyncio.to_thread(wait_sess.done.wait)
    try:
        ok = await session.start_client(cid)
        if not ok:
            try:
                await ws.close(code=1011)
            except Exception:
                pass
            return
        await session.serve(ws, cid)
    finally:
        await session.detach(cid)
        should_close = False
        with _session_lock:
            if session.client_count() == 0 and _current is session and not session._closing:
                session._closing = True
                should_close = True
        if should_close:
            try:
                await session.close()
            finally:
                session.done.set()
                with _session_lock:
                    if _current is session:
                        _current = None


@app.on_event("startup")
def _mark_stale_tasks() -> None:
    # Tasks left pending by a previous process can never finish; mark them cancelled.
    try:
        task_store.get_task_store().mark_stale_on_startup()
    except Exception as exc:
        LOG.warning("task store startup cleanup failed: %s", type(exc).__name__)


@app.on_event("startup")
def _preload_stt() -> None:
    # Start the ASR worker at boot so the first utterance skips the cold model load.
    # Skipped under pytest / when disabled so tests never spawn a real worker.
    if os.environ.get("AIZUCHI_STT_PRELOAD", "1") == "0" or os.environ.get("PYTEST_CURRENT_TEST"):
        return
    try:
        preload_stt()
    except Exception as exc:
        LOG.warning("STT preload failed: %s: %s", type(exc).__name__, exc)


def _warmup_acting() -> None:
    try:
        get_acting_tagger().warmup()
    except Exception as exc:
        LOG.warning("acting preload failed: %s: %s", type(exc).__name__, exc)


@app.on_event("startup")
def _preload_acting() -> None:
    # Load the acting-tag worker in the background when enabled so the first
    # utterance skips the cold model load. Skipped under pytest.
    if os.environ.get("AIZUCHI_ACTING_PRELOAD", "1") == "0" or os.environ.get("PYTEST_CURRENT_TEST"):
        return
    if not acting_available() or not get_acting_tags_enabled() or not _acting_backend_supported():
        return
    threading.Thread(target=_warmup_acting, daemon=True).start()


@app.on_event("startup")
def _preload_models() -> None:
    # Load the shared BC engine and TTS worker in the background so uvicorn
    # listens immediately and the first session skips the cold loads.
    global _preload_thread
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    thread = threading.Thread(target=preload_workers, daemon=True)
    _preload_thread = thread
    thread.start()


def _signal_tts_closing(tts) -> None:
    if tts is None:
        return
    closing = getattr(tts, "_closing", None)
    if closing is not None:
        try:
            closing.set()
        except Exception:
            pass


@app.on_event("shutdown")
def _shutdown_workers() -> None:
    # Else the speech workers outlive uvicorn when it is stopped.
    global _tts, _tts_current_backend, _shared_bc_engine, _shared_bc_engine_fresh, _shared_bc_owner, _preload_thread
    global _subagent
    _shutting_down.set()
    with _subagent_lock:
        subagent, _subagent = _subagent, None
    if subagent is not None:
        try:
            subagent.close()
        except Exception:
            pass
    with _shared_bc_engine_cond:
        _shared_bc_engine_cond.notify_all()
    with _tts_lock:
        tts, _tts = _tts, None
        _tts_current_backend = None
        retired = [entry[0] for entry in _tts_inflight.values() if entry[0] is not tts]
        _tts_inflight.clear()
    _signal_tts_closing(tts)
    for obj in retired:
        _signal_tts_closing(obj)
    thread = _preload_thread
    if thread is not None and thread is not threading.current_thread() and thread.is_alive():
        thread.join(timeout=2.0)
    _preload_thread = None
    _close_quietly(tts)
    for obj in retired:
        _close_quietly(obj)
    with _shared_bc_engine_cond:
        engine, _shared_bc_engine = _shared_bc_engine, None
        _shared_bc_engine_fresh = False
        _shared_bc_owner = None
        _shared_bc_engine_cond.notify_all()
    _close_quietly(engine)
    try:
        close_stt()
    except Exception:
        pass
    try:
        close_acting_tagger()
    except Exception:
        pass


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
