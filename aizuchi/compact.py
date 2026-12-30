"""チャット履歴のコンパクション（会話圧縮）コアモジュール。

pi agent の ACP 方式を流用した設計:
- 推定トークン数が context_window - reserve_tokens を超えたら自動圧縮
- 直近 keep_recent_tokens 分のメッセージを残し、古い範囲を LLM 要約に置換
- 前回の要約（履歴先頭の SUMMARY_PREFIX 付き user メッセージ）は次回の要約入力に含めて反復更新
- 手動圧縮は force=True + custom_instructions

履歴の型は server の history と同じ `[{"role": "user"|"assistant", "content": str}, ...]`。
入力を破壊せず、新しい list[dict] を返す。

server 統合方法:
1. 返答生成前に `maybe_compact(history_snapshot, summarizer=llm_summarizer, custom_instructions=...)`
   を呼び、`result.history` を messages に使う。summarizer は
   `lambda messages: call_llm(messages)`（build_summary_prompt の戻り値をそのまま LLM に渡す）。
2. 自動圧縮はユーザーターンごとに1回だけ（同一スナップショットで needs_compaction を再判定して
   重複圧縮しない）。圧縮後は `result.compacted` を見て self.history を置き換える。
3. エージェント側からの圧縮は `maybe_compact(..., force=True, custom_instructions="...",`
   `keep_recent_tokens=...)` を呼ぶだけ。要約メッセージにメタデータを足さず、
   content 接頭辞 `【これまでの会話の要約】`（SUMMARY_PREFIX）だけで識別する。
   前回要約が先頭にあれば compact_history が自動で previous_summary として取り込む。
4. 圧縮失敗時は `compacted=False` / `error` 付きで元の履歴がそのまま返るので、呼び出し側は
   履歴を差し替えずに通常会話を継続できる。
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Callable

LOG = logging.getLogger(__name__)

DEFAULT_RESERVE_TOKENS = 16384
DEFAULT_KEEP_RECENT_TOKENS = 20000
DEFAULT_CONTEXT_WINDOW = 128000

SUMMARY_MARKER = "【これまでの会話の要約】"
SUMMARY_PREFIX = SUMMARY_MARKER + "\n"

ENV_RESERVE_TOKENS = "AIZUCHI_COMPACT_RESERVE_TOKENS"
ENV_KEEP_RECENT_TOKENS = "AIZUCHI_COMPACT_KEEP_RECENT_TOKENS"
ENV_CONTEXT_WINDOW = "AIZUCHI_CONTEXT_WINDOW"

_SUMMARY_SYSTEM_PROMPT = """あなたは会話履歴を圧縮する要約器である。以下の会話を、今後の会話の文脈として引き継げるよう日本語の見出し付き箇条書きに要約せよ。
出力は見出しと箇条書きのみとし、前置き・後書き・コードフェンスは書かないこと。
見出しは以下を使うこと:
## 目的
## 制約・好み
## 進捗
## 重要な決定
## 次のステップ
## 重要な文脈
"""


def estimate_tokens(text: str) -> int:
    """日本語混在テキストのトークン数ヒューリスティック（非ASCII=1文字1token, ASCII=4文字1token）。"""
    if not text:
        return 0
    ascii_chars = sum(1 for ch in text if ord(ch) < 128)
    non_ascii = len(text) - ascii_chars
    return non_ascii + (ascii_chars + 3) // 4


def history_tokens(history: list[dict]) -> int:
    """history 全体の推定トークン数（各メッセージの content の合計）。"""
    total = 0
    for msg in history:
        content = msg.get("content", "")
        if not isinstance(content, str):
            content = "" if content is None else str(content)
        total += estimate_tokens(content)
    return total


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except (TypeError, ValueError):
        LOG.warning("invalid %s=%r; falling back to default %d", name, raw, default)
        return default
    if value <= 0:
        LOG.warning("invalid %s=%r (must be > 0); falling back to default %d", name, raw, default)
        return default
    return value


def _resolve_context_window(context_window: int | None) -> int:
    if context_window is not None:
        return context_window
    return _env_int(ENV_CONTEXT_WINDOW, DEFAULT_CONTEXT_WINDOW)


def _resolve_reserve_tokens(reserve_tokens: int | None) -> int:
    if reserve_tokens is not None:
        return reserve_tokens
    return _env_int(ENV_RESERVE_TOKENS, DEFAULT_RESERVE_TOKENS)


def _resolve_keep_recent_tokens(keep_recent_tokens: int | None) -> int:
    if keep_recent_tokens is not None:
        return keep_recent_tokens
    return _env_int(ENV_KEEP_RECENT_TOKENS, DEFAULT_KEEP_RECENT_TOKENS)


def needs_compaction(
    history: list[dict],
    *,
    context_window: int | None = None,
    reserve_tokens: int | None = None,
) -> bool:
    """推定トークン数が context_window - reserve_tokens を超えていれば True。"""
    window = _resolve_context_window(context_window)
    reserve = _resolve_reserve_tokens(reserve_tokens)
    return history_tokens(history) > window - reserve


@dataclass
class CompactResult:
    history: list[dict]
    compacted: bool
    summary: str | None = None
    removed_messages: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    error: str | None = None


def _format_history(history_to_summarize: list[dict]) -> str:
    lines = []
    for msg in history_to_summarize:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        if not isinstance(content, str):
            content = "" if content is None else str(content)
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


def build_summary_prompt(
    history_to_summarize: list[dict],
    *,
    previous_summary: str | None = None,
    custom_instructions: str | None = None,
) -> list[dict]:
    """要約用の LLM messages（system + user）を組み立てる。

    エージェント側の手動圧縮でもこのプロンプトをそのまま使える。custom_instructions は
    ユーザーメッセージ末尾に追加される。
    """
    parts = ["以下は圧縮対象の会話履歴である。", "", _format_history(history_to_summarize)]
    if previous_summary and previous_summary.strip():
        parts += [
            "",
            "## 既存の要約",
            previous_summary.strip(),
            "",
            "上記の既存の要約を更新する形で、今回の会話内容と統合・圧縮した最新の要約を出力せよ。",
        ]
    if custom_instructions and custom_instructions.strip():
        parts += ["", "追加指示:", custom_instructions.strip()]
    return [
        {"role": "system", "content": _SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(parts)},
    ]


def _is_summary_message(msg: dict) -> bool:
    content = msg.get("content")
    return (
        msg.get("role") == "user"
        and isinstance(content, str)
        and content.startswith(SUMMARY_MARKER)
    )


def _strip_summary(content: str) -> str:
    if content.startswith(SUMMARY_PREFIX):
        return content[len(SUMMARY_PREFIX):].strip()
    if content.startswith(SUMMARY_MARKER):
        return content[len(SUMMARY_MARKER):].strip()
    return content.strip()


def _split_index(messages: list[dict], keep_recent_tokens: int) -> int:
    """直近 keep_recent_tokens 分を残す境界。kept は user 発言から始まるよう1つ手前まで広げる。"""
    if not messages:
        return 0
    budget = max(0, int(keep_recent_tokens))
    if budget <= 0:
        return len(messages)
    idx = len(messages)
    used = 0
    while idx > 0:
        tokens = history_tokens([messages[idx - 1]])
        if used + tokens > budget and idx < len(messages):
            break
        used += tokens
        idx -= 1
    if idx == len(messages):
        idx = len(messages) - 1
    while idx > 0 and messages[idx].get("role") != "user":
        idx -= 1
    if idx == 0 and messages[0].get("role") != "user":
        for j in range(1, len(messages)):
            if messages[j].get("role") == "user":
                return j
        if len(messages) > 1:
            return 1
    return idx


def compact_history(
    history: list[dict],
    *,
    summarizer: Callable[[list[dict]], str],
    keep_recent_tokens: int | None = None,
    custom_instructions: str | None = None,
) -> CompactResult:
    """履歴を圧縮して新しい履歴を返す（入力を破壊しない）。

    履歴先頭が SUMMARY_PREFIX 付きの要約メッセージなら previous_summary として取り込み、
    古い範囲と統合・更新する。kept は user 発言から始まるよう境界を調整する。
    summarizer が例外または空文字を返した場合は元の履歴を無変更で返す。
    """
    original = [dict(m) for m in history]
    tokens_before = history_tokens(original)
    if not original:
        return CompactResult(
            history=[], compacted=False, summary=None, removed_messages=0,
            tokens_before=tokens_before, tokens_after=tokens_before, error=None,
        )

    keep = _resolve_keep_recent_tokens(keep_recent_tokens)
    messages = [dict(m) for m in original]
    previous_summary: str | None = None
    if _is_summary_message(messages[0]):
        previous_summary = _strip_summary(messages[0]["content"])
        messages = messages[1:]

    split = _split_index(messages, keep)
    old_messages = messages[:split]
    kept = messages[split:]

    if not old_messages:
        return CompactResult(
            history=original, compacted=False, summary=None, removed_messages=0,
            tokens_before=tokens_before, tokens_after=tokens_before, error=None,
        )

    prompt = build_summary_prompt(
        old_messages,
        previous_summary=previous_summary,
        custom_instructions=custom_instructions,
    )
    try:
        raw_summary = summarizer(prompt)
    except Exception as exc:  # noqa: BLE001 - 失敗時は元履歴で継続させる
        LOG.warning("compaction summarizer failed: %s: %s", type(exc).__name__, exc)
        return CompactResult(
            history=original, compacted=False, summary=None, removed_messages=0,
            tokens_before=tokens_before, tokens_after=tokens_before,
            error=f"{type(exc).__name__}: {exc}",
        )
    if not isinstance(raw_summary, str) or not raw_summary.strip():
        return CompactResult(
            history=original, compacted=False, summary=None, removed_messages=0,
            tokens_before=tokens_before, tokens_after=tokens_before,
            error="empty summary from summarizer",
        )

    summary = raw_summary.strip()
    new_history = [
        {"role": "user", "content": SUMMARY_PREFIX + summary},
        *[dict(m) for m in kept],
    ]
    return CompactResult(
        history=new_history,
        compacted=True,
        summary=summary,
        removed_messages=max(0, len(original) - len(kept)),
        tokens_before=tokens_before,
        tokens_after=history_tokens(new_history),
        error=None,
    )


def maybe_compact(
    history: list[dict],
    *,
    summarizer: Callable[[list[dict]], str],
    context_window: int | None = None,
    reserve_tokens: int | None = None,
    keep_recent_tokens: int | None = None,
    custom_instructions: str | None = None,
    force: bool = False,
) -> CompactResult:
    """閾値超過時（または force=True の手動圧縮時）のみ compact_history を実行する。

    エージェント側からの圧縮は force=True + custom_instructions で呼ぶ。
    前回要約が履歴先頭にあれば compact_history が previous_summary として取り込む。
    """
    tokens_before = history_tokens(history)
    if not history:
        return CompactResult(
            history=[], compacted=False, summary=None, removed_messages=0,
            tokens_before=0, tokens_after=0, error=None,
        )
    if not force and not needs_compaction(
        history, context_window=context_window, reserve_tokens=reserve_tokens
    ):
        return CompactResult(
            history=[dict(m) for m in history], compacted=False, summary=None,
            removed_messages=0, tokens_before=tokens_before, tokens_after=tokens_before,
            error=None,
        )
    keep = keep_recent_tokens
    if force and keep is None:
        default_keep = _resolve_keep_recent_tokens(None)
        if tokens_before <= default_keep:
            keep = max(1, tokens_before // 2)
    result = compact_history(
        history,
        summarizer=summarizer,
        keep_recent_tokens=keep,
        custom_instructions=custom_instructions,
    )
    if force and not result.compacted and result.error is None and len(history) > 1:
        # 2メッセージ程度で直近を残すと古い範囲が空になる場合、全文を要約対象にする。
        result = compact_history(
            history,
            summarizer=summarizer,
            keep_recent_tokens=0,
            custom_instructions=custom_instructions,
        )
    return result

