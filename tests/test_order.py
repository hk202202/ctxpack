"""Prompt orderings."""

from __future__ import annotations

from dataclasses import dataclass

import pytest

from ctxpack import order_items


@dataclass
class Row:
    id: str
    value: float
    pinned: bool = False
    index: int = 0


def _rows():
    values = [10, 9, 8, 7, 6]
    return [Row(str(value), value, index=index) for index, value in enumerate(values)]


def test_original_order_follows_input_index():
    rows = list(reversed(_rows()))
    for index, row in enumerate(rows):
        row.index = index
    ordered = order_items(rows, "original")
    assert [row.id for row in ordered] == [row.id for row in rows]


def test_best_first_sorts_by_value():
    rows = [
        Row("a", 1, index=0),
        Row("b", 5, index=1),
        Row("c", 3, index=2),
        Row("d", 4, index=3),
        Row("e", 2, index=4),
    ]
    assert [row.id for row in order_items(rows, "best-first")] == ["b", "d", "c", "e", "a"]


def test_edges_puts_the_best_items_on_the_ends():
    ordered = order_items(_rows(), "edges")
    assert [row.id for row in ordered] == ["10", "8", "6", "7", "9"]
    assert ordered[0].value == 10
    assert ordered[-1].value == 9
    assert ordered[len(ordered) // 2].value == 6


def test_edges_of_one_and_two_items():
    only = [Row("only", 3, index=0)]
    assert order_items(only, "edges") == only
    pair = [Row("low", 1, index=0), Row("high", 4, index=1)]
    assert [row.id for row in order_items(pair, "edges")] == ["high", "low"]


def test_ties_prefer_pinned_then_earlier_input():
    rows = [
        Row("late", 2, pinned=False, index=1),
        Row("pin", 2, pinned=True, index=2),
        Row("early", 2, pinned=False, index=0),
    ]
    assert [row.id for row in order_items(rows, "best-first")] == ["pin", "early", "late"]


def test_unknown_order_errors():
    with pytest.raises(ValueError, match="order"):
        order_items([Row("a", 1)], "middle")
