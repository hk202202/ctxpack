"""Shingle Jaccard and near-duplicate selection."""

from __future__ import annotations

import pytest

from ctxpack import jaccard, shingles
from ctxpack.models import Item
from ctxpack.pack import pack
from ctxpack.shingles import find_duplicates

from conftest import CharCounter


LEFT = "one two three four five six"
RIGHT = "one two three four five seven"


def test_identical_text_has_jaccard_one():
    grams = shingles(LEFT)
    assert jaccard(grams, set(grams)) == 1.0


def test_disjoint_text_has_jaccard_zero():
    assert jaccard(shingles(LEFT), shingles("alpha beta gamma delta")) == 0.0


def test_empty_sets_are_identical_and_mixed_sets_are_not():
    assert jaccard(set(), set()) == 1.0
    assert jaccard({"only"}, set()) == 0.0


def test_partial_overlap_is_three_fifths():
    left = shingles(LEFT)
    right = shingles(RIGHT)
    assert left & right == {"one two three", "two three four", "three four five"}
    assert jaccard(left, right) == pytest.approx(0.6)


def test_short_text_falls_back_to_unigrams():
    assert shingles("Hello") == {"hello"}
    assert shingles("!!!") == set()


def test_shingle_size_must_be_positive():
    with pytest.raises(ValueError):
        shingles("one two three", 0)


def test_dedupe_drops_the_lower_value_copy():
    items = [
        Item("keep", LEFT, value=5, kind="rag"),
        Item("drop", LEFT, value=1, kind="rag"),
        Item("other", "alpha beta gamma delta epsilon zeta", value=4, kind="rag"),
    ]
    result = pack(
        items,
        budget=500,
        separator="",
        counter=CharCounter(),
        dedupe=0.8,
        min_keep_tokens=1,
    )
    by_id = {d.id: d for d in result.decisions}
    assert by_id["drop"].status == "drop"
    assert by_id["drop"].reason == "duplicate"
    assert by_id["drop"].duplicate_of == "keep"
    assert by_id["keep"].status == "keep"
    assert by_id["other"].status == "keep"


def test_dedupe_keeps_both_below_the_threshold():
    items = [Item("a", LEFT, value=5), Item("b", RIGHT, value=4)]
    result = pack(
        items,
        budget=500,
        separator="",
        counter=CharCounter(),
        dedupe=0.61,
        min_keep_tokens=1,
    )
    assert {d.status for d in result.decisions} == {"keep"}


def test_dedupe_drops_at_exact_threshold():
    items = [Item("a", LEFT, value=5), Item("b", RIGHT, value=4)]
    result = pack(
        items,
        budget=500,
        separator="",
        counter=CharCounter(),
        dedupe=0.6,
        min_keep_tokens=1,
    )
    dropped = result.dropped
    assert len(dropped) == 1
    assert dropped[0].id == "b"
    assert dropped[0].duplicate_of == "a"


def test_pinned_item_is_never_dropped_as_a_duplicate():
    items = [
        Item("plain", LEFT, value=9),
        Item("pinned", LEFT, value=1, pinned=True),
    ]
    result = pack(
        items,
        budget=500,
        separator="",
        counter=CharCounter(),
        dedupe=0.8,
        min_keep_tokens=1,
    )
    by_id = {d.id: d for d in result.decisions}
    assert by_id["pinned"].status == "keep"
    assert by_id["plain"].status == "drop"
    assert by_id["plain"].duplicate_of == "pinned"


def test_two_pinned_duplicates_both_stay():
    items = [
        Item("p1", LEFT, value=2, pinned=True),
        Item("p2", LEFT, value=2, pinned=True),
    ]
    result = pack(
        items,
        budget=500,
        separator="",
        counter=CharCounter(),
        dedupe=1.0,
        min_keep_tokens=1,
    )
    assert len(result.kept) == 2
    assert result.dropped == []


def test_find_duplicates_reports_exemplar_ids():
    items = [Item("a", LEFT, value=1), Item("b", LEFT, value=3)]
    dropped = find_duplicates(
        items,
        0.8,
        text_of=lambda it: it.text,
        pinned_of=lambda it: it.pinned,
        value_of=lambda it: it.value,
        index_of=lambda it: it.index,
        id_of=lambda it: it.id,
    )
    assert dropped == {"a": "b"}

