"""Pack items into a token budget.

The pipeline is:

1. Drop near-duplicates (word-shingle Jaccard). Pinned items are exemplars
   and are never dropped for being similar to something else.
2. Place pinned items. They are kept whole when they fit. When they overflow,
   the lowest-value pinned items are truncated, and only dropped if they
   still cannot fit at ``min_keep_tokens``.
3. Fill the remaining capacity with a 0/1 knapsack over unpinned items.
   Exact DP is used for small instances; otherwise greedy by value/token.
4. If capacity remains, truncate the single highest-density leftover so it
   fills the gap (at most one unpinned item is cut this way).
5. Order the survivors (``edges``, ``best-first``, or ``original``).
6. Recount the rendered prompt and, if a non-additive counter ran over the
   budget, shrink or drop the lowest-value item until it fits.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from ctxpack.knapsack import (
    DEFAULT_DP_MAX_CAPACITY,
    DEFAULT_DP_MAX_ITEMS,
    KnapsackItem,
    solve_knapsack,
)
from ctxpack.models import Decision, Item, PackResult, coerce_item
from ctxpack.order import normalize_order, order_items
from ctxpack.shingles import find_duplicates
from ctxpack.tokens import HeuristicTokenCounter, TokenCounter, get_counter
from ctxpack.truncate import normalize_strategy, truncate

DEFAULT_MIN_KEEP = 8


@dataclass
class _Slot:
    item: Item
    tokens_original: int
    status: str = "drop"
    reason: str = "over-budget"
    text: str = ""
    duplicate_of: str | None = None

    @property
    def value(self) -> float:
        return self.item.value

    @property
    def pinned(self) -> bool:
        return self.item.pinned

    @property
    def index(self) -> int:
        return self.item.index


def pack(
    items: Iterable[Item | Mapping[str, Any]],
    *,
    budget: int,
    reserve: int = 0,
    order: str = "edges",
    dedupe: float | None = None,
    truncate_strategy: str = "head",
    counter: TokenCounter | str | None = None,
    separator: str = "\n\n",
    min_keep_tokens: int = DEFAULT_MIN_KEEP,
    solver: str = "auto",
    shingle_size: int = 3,
    dp_max_items: int = DEFAULT_DP_MAX_ITEMS,
    dp_max_capacity: int = DEFAULT_DP_MAX_CAPACITY,
    encoding: str = "cl100k_base",
) -> PackResult:
    """Pack ``items`` into ``budget - reserve`` tokens.

    ``dedupe`` is a Jaccard threshold in ``[0, 1]``. ``None`` disables
    near-duplicate removal. ``solver`` is ``"auto"``, ``"dp"``, or
    ``"greedy"``. ``counter`` is a :class:`TokenCounter`, ``"heuristic"``,
    or ``"tiktoken"``.
    """

    budget_i = _non_negative_int("budget", budget)
    reserve_i = _non_negative_int("reserve", reserve)
    if reserve_i > budget_i:
        raise ValueError("reserve exceeds budget")
    if min_keep_tokens < 0 or isinstance(min_keep_tokens, bool):
        raise ValueError("min_keep_tokens must be >= 0")
    order_name = normalize_order(order)
    strategy = normalize_strategy(truncate_strategy)
    if solver not in {"auto", "dp", "greedy"}:
        raise ValueError(f"unknown solver {solver!r}")
    if shingle_size < 1:
        raise ValueError("shingle_size must be >= 1")
    threshold = _threshold(dedupe)
    token_counter = _resolve_counter(counter, encoding)
    effective = budget_i - reserve_i

    prepared = [coerce_item(raw, index) for index, raw in enumerate(items)]
    seen: set[str] = set()
    for item in prepared:
        if item.id in seen:
            raise ValueError(f"duplicate item id {item.id!r}")
        seen.add(item.id)

    slots = [
        _Slot(item=item, tokens_original=token_counter.count(item.text))
        for item in prepared
    ]
    by_id = {slot.item.id: slot for slot in slots}

    if threshold is not None and slots:
        dupes = find_duplicates(
            slots,
            threshold,
            shingle_size=shingle_size,
            text_of=lambda slot: slot.item.text,
            pinned_of=lambda slot: slot.item.pinned,
            value_of=lambda slot: slot.item.value,
            index_of=lambda slot: slot.item.index,
            id_of=lambda slot: slot.item.id,
        )
        for dropped_id, kept_id in dupes.items():
            slot = by_id[dropped_id]
            slot.status = "drop"
            slot.reason = "duplicate"
            slot.duplicate_of = kept_id
            slot.text = ""

    survivors = [slot for slot in slots if slot.reason != "duplicate"]
    pinned = [slot for slot in survivors if slot.item.pinned]
    rest = [slot for slot in survivors if not slot.item.pinned]
    sep_tokens = token_counter.count(separator) if separator else 0

    _place_pinned(
        pinned,
        capacity=effective,
        sep_tokens=sep_tokens,
        min_keep=min_keep_tokens,
        strategy=strategy,
        counter=token_counter,
    )
    live = [slot for slot in pinned if slot.status != "drop"]
    solver_name = _fill_rest(
        live,
        rest,
        capacity=effective,
        sep_tokens=sep_tokens,
        min_keep=min_keep_tokens,
        strategy=strategy,
        counter=token_counter,
        solver=solver,
        dp_max_items=dp_max_items,
        dp_max_capacity=dp_max_capacity,
    )

    prompt_slots, tokens_used = _enforce_budget(
        [slot for slot in slots if slot.status != "drop"],
        effective=effective,
        separator=separator,
        strategy=strategy,
        counter=token_counter,
        min_keep=min_keep_tokens,
        order_name=order_name,
    )

    decisions = [_decision(slot, token_counter) for slot in slots]
    return PackResult(
        decisions=decisions,
        prompt_ids=[slot.item.id for slot in prompt_slots if slot.text],
        order=order_name,
        solver=solver_name,
        truncate=strategy,
        budget=budget_i,
        reserve=reserve_i,
        dedupe=threshold,
        separator=separator,
        tokens_used=tokens_used,
        counter=getattr(token_counter, "name", type(token_counter).__name__),
    )


def load_jsonl(path: str | Path) -> list[Item]:
    """Load items from a JSONL file. Blank lines and ``#`` comments are skipped."""

    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"file not found: {file_path}") from exc
    return loads_jsonl(text, source=str(file_path))


def loads_jsonl(text: str, *, source: str = "<jsonl>") -> list[Item]:
    """Parse JSONL text into items."""

    items: list[Item] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source}:{lineno}: {exc.msg}") from exc
        if not isinstance(payload, Mapping):
            raise ValueError(f"{source}:{lineno}: each line must be a JSON object")
        try:
            items.append(coerce_item(payload, len(items)))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source}:{lineno}: {exc}") from exc
    return items


def _non_negative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _threshold(dedupe: float | None) -> float | None:
    if dedupe is None:
        return None
    if isinstance(dedupe, bool) or not isinstance(dedupe, (int, float)):
        raise TypeError("dedupe must be a number between 0 and 1, or None")
    number = float(dedupe)
    if number != number or number < 0.0 or number > 1.0:
        raise ValueError("dedupe threshold must be between 0 and 1")
    return number


def _resolve_counter(counter: TokenCounter | str | None, encoding: str) -> TokenCounter:
    if counter is None or counter == "heuristic":
        return HeuristicTokenCounter()
    if isinstance(counter, str):
        return get_counter(counter, encoding=encoding)
    if not hasattr(counter, "count"):
        raise TypeError("counter must be a TokenCounter or a counter name")
    return counter


def _additive_cost(token_counts: list[int], sep_tokens: int) -> int:
    live = token_counts
    if not live:
        return 0
    return sum(live) + sep_tokens * (len(live) - 1)


def _sync(slot: _Slot, counter: TokenCounter) -> None:
    """Set status from the current text. Does not touch duplicate drops."""

    if slot.reason == "duplicate":
        return
    if slot.text == slot.item.text:
        slot.status = "keep"
        slot.reason = "pinned" if slot.item.pinned else "selected"
        return
    if slot.text:
        slot.status = "cut"
        slot.reason = "truncated"
        return
    slot.status = "drop"
    slot.reason = "pinned-overflow" if slot.item.pinned else "over-budget"


def _place_pinned(
    pinned: list[_Slot],
    *,
    capacity: int,
    sep_tokens: int,
    min_keep: int,
    strategy: str,
    counter: TokenCounter,
) -> None:
    for slot in pinned:
        slot.text = slot.item.text
        _sync(slot, counter)

    def cost() -> int:
        # Empty pieces are omitted from the prompt, so they must not pay for
        # a separator or count toward the pinned budget.
        counts = [
            counter.count(slot.text)
            for slot in pinned
            if slot.status != "drop" and slot.text
        ]
        return _additive_cost(counts, sep_tokens)

    guard = 0
    limit = sum(slot.tokens_original for slot in pinned) + len(pinned) + 5
    while cost() > capacity and guard <= max(limit, 1):
        guard += 1
        live = [slot for slot in pinned if slot.status != "drop"]
        if not live:
            break
        shrinkable = [
            slot for slot in live if counter.count(slot.text) > min_keep and slot.item.text
        ]
        if shrinkable:
            victim = min(shrinkable, key=lambda slot: (slot.value, -counter.count(slot.text), slot.index))
            overflow = cost() - capacity
            current = counter.count(victim.text)
            target = max(min_keep, current - max(overflow, 1))
            if target >= current:
                target = current - 1
            if target < min_keep:
                _drop(victim, pinned_overflow=True)
                continue
            updated = truncate(victim.item.text, target, strategy, counter)
            if counter.count(updated) >= current:
                updated = truncate(victim.item.text, max(target - 1, 0), "head", counter)
            if not updated or counter.count(updated) >= current:
                _drop(victim, pinned_overflow=True)
                continue
            victim.text = updated
            _sync(victim, counter)
            continue
        victim = min(live, key=lambda slot: (slot.value, -slot.tokens_original, slot.index))
        _drop(victim, pinned_overflow=True)
    if cost() > capacity:
        # Last resort: drop lowest-value pinned items until the additive model fits.
        for slot in sorted(pinned, key=lambda item: (item.value, item.index)):
            if cost() <= capacity:
                break
            if slot.status != "drop":
                _drop(slot, pinned_overflow=True)


def _drop(slot: _Slot, *, pinned_overflow: bool) -> None:
    slot.text = ""
    slot.status = "drop"
    slot.reason = "pinned-overflow" if pinned_overflow or slot.item.pinned else "over-budget"


def _fill_rest(
    live_pinned: list[_Slot],
    rest: list[_Slot],
    *,
    capacity: int,
    sep_tokens: int,
    min_keep: int,
    strategy: str,
    counter: TokenCounter,
    solver: str,
    dp_max_items: int,
    dp_max_capacity: int,
) -> str:
    """Select unpinned items into the capacity left by pinned items.

    Every candidate is charged its token count plus one separator. When the
    prompt is still empty, the knapsack capacity is inflated by one separator
    so the first selected item does not pay for a join that is not there.
    """

    base_tokens = [counter.count(slot.text) for slot in live_pinned if slot.text]
    base_cost = _additive_cost(base_tokens, sep_tokens)
    remaining = max(0, capacity - base_cost)
    # A non-empty pinned prefix means every later item pays for a separator.
    # With no prefix, charge every candidate for a separator and inflate the
    # capacity by one separator so the first selected item is not charged.
    have_prefix = bool(base_tokens)

    def weight_of(slot: _Slot) -> int:
        return slot.tokens_original + sep_tokens

    knapsack_capacity = remaining if have_prefix else remaining + sep_tokens

    valued: list[_Slot] = []
    zero_value: list[_Slot] = []
    for slot in rest:
        if slot.item.text == "":
            # Nothing to pack. Pinned empty items are handled with the pinned
            # group; unpinned empty items are reported and left out.
            slot.text = ""
            slot.status = "drop"
            slot.reason = "empty"
            continue
        if slot.value == 0:
            zero_value.append(slot)
        else:
            valued.append(slot)

    fitting = [
        slot
        for slot in valued
        if slot.tokens_original > 0 and 0 < weight_of(slot) <= knapsack_capacity
    ]
    oversize = [
        slot
        for slot in valued
        if slot.tokens_original > 0 and weight_of(slot) > knapsack_capacity
    ]
    problem = [
        KnapsackItem(
            id=slot.item.id,
            value=slot.value,
            weight=weight_of(slot),
            index=slot.index,
        )
        for slot in fitting
    ]
    chosen, solver_name = solve_knapsack(
        problem,
        knapsack_capacity,
        mode=solver,
        dp_max_items=dp_max_items,
        dp_max_capacity=dp_max_capacity,
    )
    chosen_ids = {item.id for item in chosen}
    for slot in fitting:
        if slot.item.id in chosen_ids:
            slot.text = slot.item.text
            _sync(slot, counter)
        else:
            _drop(slot, pinned_overflow=False)
    for slot in oversize:
        _drop(slot, pinned_overflow=False)

    selected = [slot for slot in live_pinned if slot.status != "drop"]
    selected += [slot for slot in fitting if slot.item.id in chosen_ids]
    used_weight = sum(weight_of(slot) for slot in fitting if slot.item.id in chosen_ids)
    weight_left = knapsack_capacity - used_weight
    for slot in sorted(zero_value, key=lambda item: item.index):
        extra = weight_of(slot)
        if extra <= weight_left and slot.tokens_original <= remaining:
            slot.text = slot.item.text
            _sync(slot, counter)
            weight_left -= extra
            selected.append(slot)
        else:
            _drop(slot, pinned_overflow=False)

    # One truncated filler: the highest-density item that did not fit whole.
    text_tokens = [counter.count(slot.text) for slot in selected if slot.text]
    leftover = capacity - _additive_cost(text_tokens, sep_tokens)
    text_budget = leftover - (sep_tokens if text_tokens else 0)
    if text_budget >= min_keep:
        pool = [slot for slot in fitting if slot.item.id not in chosen_ids] + oversize
        pool.sort(key=lambda slot: (-(slot.value / slot.tokens_original), -slot.value, slot.index))
        for slot in pool:
            if slot.tokens_original <= text_budget:
                continue
            updated = truncate(slot.item.text, text_budget, strategy, counter)
            kept = counter.count(updated)
            if updated and min_keep <= kept <= text_budget:
                slot.text = updated
                _sync(slot, counter)
                break
    return solver_name


def _enforce_budget(
    selected: list[_Slot],
    *,
    effective: int,
    separator: str,
    strategy: str,
    counter: TokenCounter,
    min_keep: int,
    order_name: str,
) -> tuple[list[_Slot], int]:
    """Reorder and shrink until the rendered prompt fits.

    Returns the prompt-ordered slots that still contribute text, and the
    measured token count. Empty texts stay in the report but are omitted
    from the prompt.
    """

    live = [slot for slot in selected if slot.status != "drop"]
    limit = sum(max(slot.tokens_original, 1) for slot in live) + len(live) + 8
    for _ in range(max(limit, 1)):
        ordered = order_items([slot for slot in live if slot.status != "drop"], order_name)
        prompt = separator.join(slot.text for slot in ordered if slot.text)
        used = counter.count(prompt) if prompt else 0
        if used <= effective:
            visible = [slot for slot in ordered if slot.text]
            return visible, used
        if not _repair_once(ordered, used - effective, strategy, counter, min_keep):
            break
        live = [slot for slot in ordered if slot.status != "drop"]
    ordered = order_items([slot for slot in live if slot.status != "drop"], order_name)
    prompt = separator.join(slot.text for slot in ordered if slot.text)
    used = counter.count(prompt) if prompt else 0
    if used > effective:
        raise RuntimeError("could not fit the packed prompt into the budget")
    return [slot for slot in ordered if slot.text], used


def _repair_once(
    slots: list[_Slot],
    overflow: int,
    strategy: str,
    counter: TokenCounter,
    min_keep: int,
) -> bool:
    """Shrink or drop one item. Return False when no change is possible."""

    live = [slot for slot in slots if slot.status != "drop" and slot.text]
    if not live:
        return False

    def shrink_key(slot: _Slot):
        return (slot.pinned, slot.value, -counter.count(slot.text), slot.index)

    for victim in sorted(live, key=shrink_key):
        current = counter.count(victim.text)
        # Fragments below min_keep are not kept. Pinned items stop at that floor
        # and are dropped only when they cannot shrink any further.
        floor = min_keep
        if current > floor:
            target = max(floor, current - max(overflow, 1))
            if target >= current:
                target = current - 1
            if target < floor:
                continue
            updated = truncate(victim.item.text, target, strategy, counter)
            if counter.count(updated) >= current:
                updated = truncate(victim.text, max(current - 1, 0), "head", counter)
            if updated and counter.count(updated) < current:
                victim.text = updated
                _sync(victim, counter)
                return True
        if not victim.pinned:
            _drop(victim, pinned_overflow=False)
            return True
        if victim.pinned and current <= floor:
            _drop(victim, pinned_overflow=True)
            return True
    return False


def _decision(slot: _Slot, counter: TokenCounter) -> Decision:
    tokens_kept = counter.count(slot.text) if slot.text else 0
    return Decision(
        id=slot.item.id,
        status=slot.status,
        reason=slot.reason,
        kind=slot.item.kind,
        pinned=slot.item.pinned,
        value=slot.item.value,
        index=slot.item.index,
        tokens_original=slot.tokens_original,
        tokens_kept=tokens_kept,
        text=slot.text if slot.status != "drop" else "",
        role=slot.item.role,
        duplicate_of=slot.duplicate_of,
        meta=slot.item.meta,
    )

