"""Truncation strategies."""

from __future__ import annotations

import pytest

from ctxpack import ELLIPSIS, truncate

from conftest import CharCounter


TEXT = "hello world this is a test"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SENTENCES = "Alpha sentence. Beta sentence. Gamma goes on and on."


def test_head_keeps_a_prefix_inside_the_budget():
    counter = CharCounter()
    out = truncate(TEXT, 11, "head", counter)
    assert out == "hello world"
    assert TEXT.startswith(out)
    assert counter.count(out) <= 11


def test_tail_keeps_a_suffix_inside_the_budget():
    counter = CharCounter()
    out = truncate(TEXT, 6, "tail", counter)
    assert out == "a test"
    assert TEXT.endswith(out)
    assert counter.count(out) <= 6


def test_middle_ellipsis_keeps_both_ends():
    counter = CharCounter()
    out = truncate(LETTERS, 11, "middle-ellipsis", counter)
    assert out == "ABCD" + ELLIPSIS + "WXYZ"
    assert counter.count(out) <= 11


def test_middle_alias_matches_middle_ellipsis():
    counter = CharCounter()
    assert truncate(LETTERS, 11, "middle", counter) == truncate(
        LETTERS, 11, "middle-ellipsis", counter
    )


def test_middle_falls_back_to_head_when_the_ellipsis_does_not_fit():
    assert truncate(LETTERS, 2, "middle-ellipsis", CharCounter()) == "AB"


def test_sentence_cuts_on_the_last_boundary_that_fits():
    counter = CharCounter()
    second = "Alpha sentence. Beta sentence."
    first = "Alpha sentence."
    assert truncate(SENTENCES, len(second), "sentence", counter) == second
    assert truncate(SENTENCES, len(first) + 5, "sentence", counter) == first


def test_sentence_falls_back_to_head_without_a_boundary():
    counter = CharCounter()
    text = "no punctuation anywhere in this text"
    assert truncate(text, 10, "sentence", counter) == truncate(text, 10, "head", counter)
    assert counter.count(truncate(text, 10, "sentence", counter)) <= 10


def test_truncate_is_a_no_op_when_the_text_fits():
    for strategy in ("head", "tail", "middle-ellipsis", "sentence"):
        assert truncate(TEXT, 10_000, strategy, CharCounter()) == TEXT


def test_zero_budget_returns_empty_and_negative_budget_errors():
    assert truncate("hello", 0, "head") == ""
    with pytest.raises(ValueError):
        truncate("hello", -1)


def test_every_strategy_respects_the_budget():
    counter = CharCounter()
    text = "Sentence one. Sentence two is a bit longer. Tail end here."
    for strategy in ("head", "tail", "middle", "middle-ellipsis", "sentence"):
        for limit in range(0, len(text) + 1):
            out = truncate(text, limit, strategy, counter)
            assert counter.count(out) <= limit


def test_unknown_strategy_errors():
    with pytest.raises(ValueError, match="truncate"):
        truncate("hello", 2, "center")


def test_head_snaps_back_to_a_word_boundary():
    counter = CharCounter()
    out = truncate("lorem ipsum dolor sit", 8, "head", counter)
    assert out == "lorem"
    assert counter.count(out) <= 8
