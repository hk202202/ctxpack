"""Token counter tests."""

from __future__ import annotations

import sys

import pytest

from ctxpack import HeuristicTokenCounter, get_counter


def test_heuristic_empty_is_zero():
    assert HeuristicTokenCounter().count("") == 0


def test_heuristic_rounds_up_every_four_characters():
    counter = HeuristicTokenCounter()
    assert counter.count("a") == 1
    assert counter.count("abcd") == 1
    assert counter.count("abcde") == 2
    assert counter.count("a" * 400) == 100


def test_heuristic_is_monotonic_over_prefixes():
    counter = HeuristicTokenCounter()
    text = "RAG chunks, chat history, and tool outputs."
    previous = 0
    for end in range(len(text) + 1):
        current = counter.count(text[:end])
        assert current >= previous
        previous = current


def test_heuristic_rejects_non_strings():
    with pytest.raises(TypeError):
        HeuristicTokenCounter().count(b"abcd")  # type: ignore[arg-type]


def test_get_counter_heuristic_name():
    counter = get_counter("heuristic")
    assert counter.count("abcd") == 1
    assert getattr(counter, "name") == "heuristic"


def test_unknown_counter_name():
    with pytest.raises(ValueError, match="unknown token counter"):
        get_counter("words")


def test_tiktoken_import_error_when_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "tiktoken", None)
    with pytest.raises(ImportError, match="tiktoken"):
        get_counter("tiktoken")
