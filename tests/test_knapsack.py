"""Greedy density and exact DP."""

from __future__ import annotations

import pytest

from ctxpack.knapsack import KnapsackItem, solve_knapsack


def _item(name: str, value: float, weight: int, index: int = 0) -> KnapsackItem:
    return KnapsackItem(name, value=value, weight=weight, index=index)


def test_greedy_takes_the_higher_density_item():
    items = [_item("dense", 10, 2, 0), _item("bulky", 12, 3, 1)]
    picked, name = solve_knapsack(items, 3, mode="greedy")
    assert name == "greedy"
    assert [item.id for item in picked] == ["dense"]


def test_dp_beats_greedy_on_the_density_trap():
    items = [_item("dense", 10, 2, 0), _item("bulky", 12, 3, 1)]
    picked, name = solve_knapsack(items, 3, mode="dp")
    assert name == "dp"
    assert [item.id for item in picked] == ["bulky"]


def test_classic_trap_prefers_two_medium_items():
    # Greedy takes the 6-token item (density 7/6) and cannot fit another.
    # DP takes the two 5-token items for value 10.
    items = [
        _item("big", 7, 6, 0),
        _item("mid-a", 5, 5, 1),
        _item("mid-b", 5, 5, 2),
    ]
    greedy, _ = solve_knapsack(items, 10, mode="greedy")
    exact, _ = solve_knapsack(items, 10, mode="dp")
    assert {item.id for item in greedy} == {"big"}
    assert {item.id for item in exact} == {"mid-a", "mid-b"}


def test_auto_uses_dp_for_a_small_instance():
    items = [_item("dense", 10, 2, 0), _item("bulky", 12, 3, 1)]
    picked, name = solve_knapsack(items, 3, mode="auto")
    assert name == "dp"
    assert [item.id for item in picked] == ["bulky"]


def test_auto_uses_greedy_when_there_are_many_items():
    items = [_item(str(i), 1, 1, i) for i in range(19)]
    picked, name = solve_knapsack(items, 10, mode="auto", dp_max_items=18)
    assert name == "greedy"
    assert len(picked) == 10
    assert sum(item.weight for item in picked) <= 10


def test_capacity_zero_selects_nothing():
    items = [_item("a", 5, 1), _item("b", 5, 1, 1)]
    picked, name = solve_knapsack(items, 0, mode="auto")
    assert picked == []
    assert name == "dp"


def test_all_items_fit():
    items = [_item("a", 1, 2, 0), _item("b", 3, 2, 1), _item("c", 2, 2, 2)]
    picked, name = solve_knapsack(items, 10)
    assert name == "dp"
    assert {item.id for item in picked} == {"a", "b", "c"}


def test_negative_capacity_and_unknown_mode_error():
    with pytest.raises(ValueError):
        solve_knapsack([_item("a", 1, 1)], -1)
    with pytest.raises(ValueError, match="mode"):
        solve_knapsack([_item("a", 1, 1)], 1, mode="branch-and-bound")
