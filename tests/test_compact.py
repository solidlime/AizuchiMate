import logging

import pytest

from aizuchi import compact
from aizuchi.compact import (
    DEFAULT_CONTEXT_WINDOW,
    DEFAULT_KEEP_RECENT_TOKENS,
    DEFAULT_RESERVE_TOKENS,
    SUMMARY_PREFIX,
    CompactResult,
    build_summary_prompt,
    compact_history,
    estimate_tokens,
    history_tokens,
    maybe_compact,
    needs_compaction,
)


def _msg(role, content):
    return {"role": role, "content": content}


def _four_messages():
    return [
        _msg("user", "あ" * 10),
        _msg("assistant", "い" * 10),
        _msg("user", "う" * 10),
        _msg("assistant", "え" * 10),
    ]


def test_estimate_tokens_monotonic_and_heuristic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("こんにちは") == 5
    assert estimate_tokens("abこんc") == 3  # ceil(3/4)=1 + 2
    samples = ["", "a", "ab", "abcd", "abcde", "こ", "こんにちは", "hello世界"]
    for prefix in samples:
        assert estimate_tokens(prefix + "a") >= estimate_tokens(prefix)
        assert estimate_tokens(prefix + "追") >= estimate_tokens(prefix)
    assert estimate_tokens("a" * 400) >= estimate_tokens("a" * 399)


def test_history_tokens_sums_contents():
    history = [_msg("user", "こんにちは"), _msg("assistant", "abcd")]
    assert history_tokens(history) == 5 + 1
    assert history_tokens([]) == 0


def test_default_constants():
    assert DEFAULT_RESERVE_TOKENS == 16384
    assert DEFAULT_KEEP_RECENT_TOKENS == 20000
    assert DEFAULT_CONTEXT_WINDOW == 128000


def test_needs_compaction_threshold():
    small = [_msg("user", "短い")]
    assert needs_compaction(small) is False
    # threshold 100: 100 tokens is not over, 101 is
    assert needs_compaction([_msg("user", "あ" * 100)], context_window=150, reserve_tokens=50) is False
    assert needs_compaction([_msg("user", "あ" * 101)], context_window=150, reserve_tokens=50) is True
    assert needs_compaction([_msg("user", "あ" * 100)], context_window=200, reserve_tokens=50) is False


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("AIZUCHI_CONTEXT_WINDOW", "149")
    monkeypatch.setenv("AIZUCHI_COMPACT_RESERVE_TOKENS", "50")
    assert needs_compaction([_msg("user", "あ" * 100)]) is True
    assert needs_compaction([_msg("user", "あ" * 50)]) is False


@pytest.mark.parametrize(
    "name",
    [
        "AIZUCHI_CONTEXT_WINDOW",
        "AIZUCHI_COMPACT_RESERVE_TOKENS",
        "AIZUCHI_COMPACT_KEEP_RECENT_TOKENS",
    ],
)
def test_invalid_env_warns_and_falls_back(monkeypatch, caplog, name):
    monkeypatch.setenv(name, "not-a-number")
    with caplog.at_level(logging.WARNING, logger="aizuchi.compact"):
        if name == "AIZUCHI_CONTEXT_WINDOW":
            assert needs_compaction([_msg("user", "短い")]) is False
        elif name == "AIZUCHI_COMPACT_RESERVE_TOKENS":
            assert needs_compaction([_msg("user", "短い")]) is False
        else:
            out = compact_history(
                _four_messages(), summarizer=lambda prompt: "## 目的\n- テスト"
            )
            assert out.compacted is False
    assert any(name in rec.getMessage() or "invalid" in rec.getMessage().lower() for rec in caplog.records)


def test_invalid_nonpositive_env_falls_back(monkeypatch, caplog):
    monkeypatch.setenv("AIZUCHI_CONTEXT_WINDOW", "0")
    with caplog.at_level(logging.WARNING, logger="aizuchi.compact"):
        assert needs_compaction([_msg("user", "短い")]) is False
    assert caplog.records


def test_build_summary_prompt_structure():
    prompt = build_summary_prompt(
        [_msg("user", "こんにちは"), _msg("assistant", "やあ")],
        previous_summary="## 目的\n- 旧目的",
        custom_instructions="決定事項だけ残して",
    )
    assert [m["role"] for m in prompt] == ["system", "user"]
    system = prompt[0]["content"]
    for heading in ("## 目的", "## 制約", "## 進捗", "## 重要な決定", "## 次のステップ", "## 重要な文脈"):
        assert heading in system
    assert "箇条書き" in system
    user = prompt[1]["content"]
    assert "こんにちは" in user and "やあ" in user
    assert "旧目的" in user
    assert "更新" in user or "統合" in user
    assert "決定事項だけ残して" in user
    # custom instructions at the end of the user message
    assert user.rstrip().endswith("決定事項だけ残して")


def test_build_summary_prompt_without_optional_parts():
    prompt = build_summary_prompt([_msg("user", "hi")])
    assert "旧目的" not in prompt[1]["content"]
    assert "追加指示" not in prompt[1]["content"]


def test_compact_history_noop_for_empty_and_single():
    called = []

    def summarizer(prompt):
        called.append(prompt)
        return "## 目的\n- テスト"

    empty = compact_history([], summarizer=summarizer)
    assert isinstance(empty, CompactResult)
    assert empty.compacted is False
    assert empty.history == []
    assert empty.error is None
    assert empty.removed_messages == 0
    assert empty.tokens_before == empty.tokens_after == 0

    single = [_msg("user", "短い")]
    out = compact_history(single, summarizer=summarizer)
    assert out.compacted is False
    assert out.history == single
    assert called == []


def test_compact_history_keeps_recent_and_starts_kept_at_user():
    history = _four_messages()
    original = [dict(m) for m in history]
    seen = {}

    def summarizer(prompt):
        seen["prompt"] = prompt
        return "## 目的\n- 要約"

    out = compact_history(history, summarizer=summarizer, keep_recent_tokens=15)
    assert out.compacted is True
    assert history == original
    assert out.error is None
    assert out.history[0]["role"] == "user"
    assert out.history[0]["content"] == SUMMARY_PREFIX + "## 目的\n- 要約"
    kept = out.history[1:]
    assert kept == history[-2:]  # assistant alone would be index -1; pulled preceding user
    assert out.removed_messages == 2
    assert out.tokens_before == 40
    assert out.tokens_after == history_tokens(out.history)
    user_prompt = seen["prompt"][1]["content"]
    assert "あ" * 10 in user_prompt and "い" * 10 in user_prompt
    assert "う" * 10 not in user_prompt and "え" * 10 not in user_prompt


def test_compact_history_respects_keep_recent_tokens():
    history = _four_messages()
    seen = {}

    def summarizer(prompt):
        seen["prompt"] = prompt
        return "要約"

    out = compact_history(history, summarizer=summarizer, keep_recent_tokens=20)
    assert out.history[1:] == history[-2:]
    assert out.removed_messages == 2
    assert "あ" * 10 in seen["prompt"][1]["content"]
    assert "い" * 10 in seen["prompt"][1]["content"]


def test_compact_history_custom_instructions_reach_summarizer():
    seen = {}

    def summarizer(prompt):
        seen["prompt"] = prompt
        return "要約"

    compact_history(
        _four_messages(),
        summarizer=summarizer,
        keep_recent_tokens=15,
        custom_instructions="タスクIDを必ず残す",
    )
    assert "タスクIDを必ず残す" in seen["prompt"][1]["content"]


def test_compact_history_recompacts_previous_summary():
    previous = "## 目的\n- 旧目的"
    history = [_msg("user", SUMMARY_PREFIX + previous), *_four_messages()]
    seen = {}

    def summarizer(prompt):
        seen["prompt"] = prompt
        return "## 目的\n- 新目的"

    out = compact_history(history, summarizer=summarizer, keep_recent_tokens=15)
    assert out.compacted is True
    user_prompt = seen["prompt"][1]["content"]
    assert "旧目的" in user_prompt
    assert "あ" * 10 in user_prompt and "い" * 10 in user_prompt
    summary_msgs = [m for m in out.history if m["content"].startswith(SUMMARY_PREFIX)]
    assert len(summary_msgs) == 1
    assert "新目的" in summary_msgs[0]["content"]
    assert out.history[1:] == _four_messages()[-2:]
    assert out.removed_messages == 3


def test_compact_history_summarizer_exception_leaves_history_unchanged():
    history = _four_messages()
    original = [dict(m) for m in history]

    def summarizer(prompt):
        raise RuntimeError("boom")

    out = compact_history(history, summarizer=summarizer, keep_recent_tokens=15)
    assert out.compacted is False
    assert out.history == original
    assert out.summary is None
    assert out.error and "boom" in out.error
    assert out.removed_messages == 0
    assert out.tokens_before == out.tokens_after == history_tokens(original)
    assert history == original


@pytest.mark.parametrize("bad_summary", ["", "   \n  "])
def test_compact_history_empty_summary_leaves_history_unchanged(bad_summary):
    history = _four_messages()
    out = compact_history(history, summarizer=lambda p: bad_summary, keep_recent_tokens=15)
    assert out.compacted is False
    assert out.history == history
    assert out.summary is None
    assert out.error
    assert out.removed_messages == 0


def test_env_keep_recent_override(monkeypatch):
    monkeypatch.setenv("AIZUCHI_COMPACT_KEEP_RECENT_TOKENS", "15")
    history = _four_messages()
    seen = {}

    def summarizer(prompt):
        seen["prompt"] = prompt
        return "要約"

    out = compact_history(history, summarizer=summarizer)
    assert out.compacted is True
    assert out.history[1:] == history[-2:]
    assert "あ" * 10 in seen["prompt"][1]["content"]


def test_maybe_compact_noop_below_threshold():
    called = []

    def summarizer(prompt):
        called.append(prompt)
        return "要約"

    history = _four_messages()
    out = maybe_compact(history, summarizer=summarizer)
    assert out.compacted is False
    assert out.history == history
    assert out.tokens_before == out.tokens_after == history_tokens(history)
    assert called == []


def test_maybe_compact_triggers_above_threshold():
    called = []

    def summarizer(prompt):
        called.append(prompt)
        return "## 目的\n- 圧縮"

    history = _four_messages()
    out = maybe_compact(
        history,
        summarizer=summarizer,
        context_window=30,
        reserve_tokens=0,
        keep_recent_tokens=15,
    )
    assert out.compacted is True
    assert len(called) == 1
    assert out.history[0]["content"].startswith(SUMMARY_PREFIX)
    assert out.history[1:] == history[-2:]
    assert out.tokens_after < out.tokens_before


def test_maybe_compact_force_bypasses_threshold_and_recompacts():
    history = _four_messages()
    first = maybe_compact(
        history,
        summarizer=lambda p: "## 目的\n- 初回",
        force=True,
        keep_recent_tokens=15,
    )
    assert first.compacted is True
    seen = {}

    def summarizer(prompt):
        seen["prompt"] = prompt
        return "## 目的\n- 二回目"

    extended = [*first.history, _msg("user", "さ" * 10), _msg("assistant", "し" * 10)]
    second = maybe_compact(
        extended,
        summarizer=summarizer,
        force=True,
        keep_recent_tokens=15,
    )
    assert second.compacted is True
    assert "初回" in seen["prompt"][1]["content"]
    assert second.history[0]["content"] == SUMMARY_PREFIX + "## 目的\n- 二回目"
    assert len([m for m in second.history if m["content"].startswith(SUMMARY_PREFIX)]) == 1


def test_maybe_compact_input_not_mutated():
    history = _four_messages()
    snapshot = [dict(m) for m in history]
    maybe_compact(
        history,
        summarizer=lambda p: "要約",
        force=True,
        keep_recent_tokens=15,
    )
    assert history == snapshot



def test_compact_history_leading_assistant_still_compacts():
    history = [
        _msg("assistant", "先頭の応答"),
        _msg("user", "調べて"),
        _msg("assistant", "結果"),
    ]
    seen = {}

    def summarizer(prompt):
        seen["prompt"] = prompt
        return "要約"

    out = compact_history(history, summarizer=summarizer, keep_recent_tokens=1000)
    assert out.compacted is True
    assert out.removed_messages >= 1
    assert out.history[0]["content"].startswith(SUMMARY_PREFIX)
    assert out.history[1]["role"] == "user"
    assert "先頭の応答" in seen["prompt"][1]["content"]



def test_maybe_compact_force_short_two_messages_summarizes_all():
    history = [_msg("user", "あ" * 100), _msg("assistant", "い" * 100)]
    seen = {}

    def summarizer(prompt):
        seen["prompt"] = prompt
        return "要約"

    out = maybe_compact(history, summarizer=summarizer, force=True)
    assert out.compacted is True
    assert out.history == [_msg("user", SUMMARY_PREFIX + "要約")]
    assert out.removed_messages == 2
    assert "あ" * 100 in seen["prompt"][1]["content"]
    assert "い" * 100 in seen["prompt"][1]["content"]


def test_maybe_compact_force_short_four_messages_keeps_recent_by_default_keep():
    history = [
        _msg("user", "あ" * 100),
        _msg("assistant", "い" * 100),
        _msg("user", "う" * 100),
        _msg("assistant", "え" * 100),
    ]
    out = maybe_compact(history, summarizer=lambda p: "要約", force=True)
    assert out.compacted is True
    assert out.history[0]["content"] == SUMMARY_PREFIX + "要約"
    assert out.history[1:] == history[-2:]
    assert out.removed_messages == 2


def test_maybe_compact_auto_does_not_adjust_default_keep():
    history = [
        _msg("user", "あ" * 100),
        _msg("assistant", "い" * 100),
        _msg("user", "う" * 100),
        _msg("assistant", "え" * 100),
    ]
    called = []
    out = maybe_compact(
        history,
        summarizer=lambda p: called.append(p) or "要約",
        context_window=150,
        reserve_tokens=0,
    )
    assert called == []
    assert out.compacted is False
