"""0/1 knapsack: greedy by value/weight, exact DP for small instances."""

from __future__ import annotations

from dataclasses import dataclass


DEFAULT_DP_MAX_ITEMS = 18
DEFAULT_DP_MAX_CAPACITY = 5000
_MAX_DP_CELLS = 2_000_000


@dataclass(frozen=True)
class KnapsackItem:
    """One candidate. ``weight`` is the cost charged against capacity."""

    id: str
    value: float
    weight: int
    index: int = 0

    @property
    def density(self) -> float:
        if self.weight <= 0:
            return float("inf")
        return self.value / self.weight


def solve_knapsack(
    items: list[KnapsackItem],
    capacity: int,
    *,
    mode: str = "auto",
    dp_max_items: int = DEFAULT_DP_MAX_ITEMS,
    dp_max_capacity: int = DEFAULT_DP_MAX_CAPACITY,
) -> tuple[list[KnapsackItem], str]:
    """Pick a value-maximizing subset that fits in ``capacity``.

    ``mode="auto"`` uses exact DP when both the item count and the capacity
    are within the limits, and greedy by value/weight otherwise. Returns the
    chosen items (input order is not preserved) and the strategy name
    ``"dp"`` or ``"greedy"``.

    On equal value, DP keeps the solution found first (it only replaces a
    cell when the new value is strictly greater). Greedy breaks density ties
    by higher value, then by lower index.
    """

    if mode not in {"auto", "dp", "greedy"}:
        raise ValueError(f"unknown knapsack mode {mode!r}")
    if capacity < 0:
        raise ValueError("capacity must be >= 0")
    for item in items:
        if item.weight < 0:
            raise ValueError(f"item {item.id} has a negative weight")
        if item.value < 0:
            raise ValueError(f"item {item.id} has a negative value")

    if mode == "greedy":
        use_dp = False
    elif mode == "dp":
        cells = len(items) * (capacity + 1)
        if cells > _MAX_DP_CELLS:
            raise ValueError(
                "DP table would be too large "
                f"({len(items)} items x {capacity} capacity); use greedy or auto"
            )
        use_dp = True
    else:
        use_dp = len(items) <= dp_max_items and capacity <= dp_max_capacity

    if not items or capacity == 0:
        # Nothing fits. Honor a forced greedy mode; otherwise report the
        # strategy auto would have used for this problem size.
        if mode == "greedy" or not use_dp:
            return [], "greedy"
        return [], "dp"

    if use_dp:
        return _dp(items, capacity), "dp"
    return _greedy(items, capacity), "greedy"


def _greedy(items: list[KnapsackItem], capacity: int) -> list[KnapsackItem]:
    ordered = sorted(items, key=lambda it: (-it.density, -it.value, it.index))
    chosen: list[KnapsackItem] = []
    used = 0
    for item in ordered:
        if item.weight == 0 or used + item.weight <= capacity:
            chosen.append(item)
            used += item.weight
    return chosen


def _dp(items: list[KnapsackItem], capacity: int) -> list[KnapsackItem]:
    """Classic 0/1 DP. ``prev[w]`` is the best value using at most ``w``."""

    count = len(items)
    choice = [[False] * (capacity + 1) for _ in range(count)]
    prev = [0.0] * (capacity + 1)
    for index, item in enumerate(items):
        weight = item.weight
        if weight > capacity:
            continue
        if weight == 0:
            # Free items are taken when they add value. Zero-value free items
            # are left for the caller; taking them does not change the optimum.
            if item.value > 0:
                for cap in range(capacity + 1):
                    prev[cap] += item.value
                    choice[index][cap] = True
            continue
        current = prev[:]
        value = item.value
        for cap in range(capacity, weight - 1, -1):
            candidate = prev[cap - weight] + value
            if candidate > current[cap]:
                current[cap] = candidate
                choice[index][cap] = True
        prev = current

    cap = capacity
    picked: list[KnapsackItem] = []
    for index in range(count - 1, -1, -1):
        if choice[index][cap]:
            picked.append(items[index])
            cap -= items[index].weight
            if cap < 0:
                break
    picked.reverse()
    return picked
