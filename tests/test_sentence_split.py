from aizuchi.tts import split_sentences


def test_splits_japanese_sentences_keeping_punctuation():
    assert split_sentences("こんにちは。元気？今日はいい天気ですね！") == [
        "こんにちは。",
        "元気？",
        "今日はいい天気ですね！",
    ]


def test_text_without_punctuation_is_one_sentence():
    assert split_sentences("句点なしの文") == ["句点なしの文"]


def test_empty_and_whitespace():
    assert split_sentences("") == []
    assert split_sentences("   \n ") == []


def test_newlines_and_consecutive_punctuation():
    assert split_sentences("えっ！？\n本当に…。") == ["えっ！？", "本当に…。"]
