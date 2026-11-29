"""Prompt orderings, including a lost-in-the-middle edge placement."""

from __future__ import annotations

from typing import Sequence, TypeVar

ORDERINGS = ("edges", "best-first", "original")

T = TypeVar("T")


def normalize_order(strategy: str) -> str:
    if strategy not in ORDERINGS:
        choices = ", ".join(ORDERINGS)
        raise ValueError(f"unknown order {strategy!r}; expected one of: {choices}")
    return strategy


def _rank_key(item: T):
    return (-float(item.value), -int(bool(item.pinned)), int(item.index))  # type: ignore[attr-defined]


def order_items(items: Sequence[T], strategy: str = "edges") -> list[T]:
    """Return ``items`` in prompt order.

    - ``original``: input order (``index`` ascending).
    - ``best-first``: highest value first. Ties prefer pinned items, then
      earlier input.
    - ``edges``: lost-in-the-middle placement. Walk the best-first ranking and
      deal items alternately to the front and the back. The most important
      item leads, the second-most ends the prompt, and the least important
      lands in the middle.

    For ranked values ``[10, 9, 8, 7, 6]`` the edge order is
    ``[10, 8, 6, 7, 9]``.
    """

    name = normalize_order(strategy)
    pool = list(items)
    if name == "original":
        return sorted(pool, key=lambda it: int(it.index))  # type: ignore[attr-defined]
    ranked = sorted(pool, key=_rank_key)
    if name == "best-first":
        return ranked
    left: list[T] = []
    right: list[T] = []
    for offset, item in enumerate(ranked):
        if offset % 2 == 0:
            left.append(item)
        else:
            right.append(item)
    right.reverse()
    return left + right
