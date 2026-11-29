"""Items that go into a context pack, and the keep/cut/drop decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


def _reject_bad_value(value: float, item_id: str) -> float:
    number = float(value)
    if number < 0 or number != number or number == float("inf"):
        raise ValueError(f"value must be a finite number >= 0 (item {item_id})")
    return number


@dataclass(frozen=True)
class Item:
    """One chunk of context: a RAG passage, a chat turn, or a tool output."""

    id: str
    text: str
    kind: str = "text"
    value: float = 1.0
    pinned: bool = False
    role: str | None = None
    index: int = 0
    meta: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("item id must be a non-empty string")
        if not isinstance(self.text, str):
            raise TypeError(f"item {self.id} text must be a str")
        object.__setattr__(self, "value", _reject_bad_value(self.value, self.id))
        if not isinstance(self.kind, str) or not self.kind:
            raise ValueError(f"item {self.id} kind must be a non-empty string")


@dataclass(frozen=True)
class Decision:
    """What happened to one input item."""

    id: str
    status: str  # keep, cut, drop
    reason: str
    kind: str
    pinned: bool
    value: float
    index: int
    tokens_original: int
    tokens_kept: int
    text: str
    role: str | None = None
    duplicate_of: str | None = None
    meta: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "status": self.status,
            "reason": self.reason,
            "kind": self.kind,
            "role": self.role,
            "pinned": self.pinned,
            "value": _json_number(self.value),
            "index": self.index,
            "tokens_original": self.tokens_original,
            "tokens_kept": self.tokens_kept,
            "duplicate_of": self.duplicate_of,
            "text": self.text,
        }
        if self.meta is not None:
            payload["meta"] = self.meta
        return payload


@dataclass
class PackResult:
    """The packed prompt and the keep/cut/drop report.

    ``decisions`` follows input order. ``prompt_ids`` is the subset that was
    emitted, in prompt order. ``tokens_used`` is the counter's count of
    ``prompt`` and is always <= ``effective_budget``.
    """

    decisions: list[Decision]
    prompt_ids: list[str]
    order: str
    solver: str
    truncate: str
    budget: int
    reserve: int
    dedupe: float | None
    separator: str
    tokens_used: int
    counter: str
    _by_id: dict[str, Decision] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._by_id = {decision.id: decision for decision in self.decisions}

    @property
    def effective_budget(self) -> int:
        return self.budget - self.reserve

    @property
    def kept(self) -> list[Decision]:
        return [d for d in self.decisions if d.status == "keep"]

    @property
    def cut(self) -> list[Decision]:
        return [d for d in self.decisions if d.status == "cut"]

    @property
    def dropped(self) -> list[Decision]:
        return [d for d in self.decisions if d.status == "drop"]

    @property
    def selected(self) -> list[Decision]:
        """Kept and cut items in prompt order."""

        return [self._by_id[item_id] for item_id in self.prompt_ids]

    @property
    def prompt(self) -> str:
        parts = [decision.text for decision in self.selected if decision.text]
        return self.separator.join(parts)

    @property
    def pinned_dropped(self) -> list[Decision]:
        return [d for d in self.dropped if d.pinned]

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget": self.budget,
            "reserve": self.reserve,
            "effective_budget": self.effective_budget,
            "tokens_used": self.tokens_used,
            "tokens_remaining": self.effective_budget - self.tokens_used,
            "order": self.order,
            "solver": self.solver,
            "truncate": self.truncate,
            "dedupe": self.dedupe,
            "counter": self.counter,
            "separator": self.separator,
            "kept": len(self.kept),
            "cut": len(self.cut),
            "dropped": len(self.dropped),
            "pinned_dropped": len(self.pinned_dropped),
            "prompt_ids": list(self.prompt_ids),
            "prompt": self.prompt,
            "decisions": [decision.to_dict() for decision in self.decisions],
        }


def _json_number(value: float) -> int | float:
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _as_bool(value: object, item_id: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y"}:
            return True
        if lowered in {"0", "false", "no", "n", ""}:
            return False
    raise ValueError(f"item {item_id} has an invalid pinned value: {value!r}")


def coerce_item(raw: Item | Mapping[str, Any], index: int) -> Item:
    """Normalize an :class:`Item` or a JSON object into an :class:`Item`.

    Accepted aliases: ``content`` for ``text``, and ``priority`` or ``score``
    for ``value``. Missing ids become ``item-<index>``.
    """

    if isinstance(raw, Item):
        return Item(
            id=raw.id,
            text=raw.text,
            kind=raw.kind,
            value=raw.value,
            pinned=raw.pinned,
            role=raw.role,
            index=index,
            meta=dict(raw.meta) if raw.meta else None,
        )
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"item {index} must be an Item or a mapping, got {type(raw).__name__}"
        )
    item_id = str(raw["id"]) if "id" in raw and raw["id"] is not None else f"item-{index}"
    if "text" in raw:
        text = raw["text"]
    elif "content" in raw:
        text = raw["content"]
    else:
        raise ValueError(f"item {item_id} is missing text")
    if not isinstance(text, str):
        raise ValueError(f"item {item_id} text must be a string")
    if "value" in raw and raw["value"] is not None:
        value = raw["value"]
    elif "priority" in raw and raw["priority"] is not None:
        value = raw["priority"]
    elif "score" in raw and raw["score"] is not None:
        value = raw["score"]
    else:
        value = 1.0
    kind = raw.get("kind", raw.get("type", "text"))
    if not isinstance(kind, str):
        raise ValueError(f"item {item_id} kind must be a string")
    role = raw.get("role")
    if role is not None and not isinstance(role, str):
        raise ValueError(f"item {item_id} role must be a string")
    meta = raw.get("meta")
    if meta is not None and not isinstance(meta, Mapping):
        raise ValueError(f"item {item_id} meta must be an object")
    pinned = _as_bool(raw["pinned"], item_id) if "pinned" in raw else False
    return Item(
        id=item_id,
        text=text,
        kind=kind,
        value=value,  # type: ignore[arg-type]
        pinned=pinned,
        role=role,
        index=index,
        meta=dict(meta) if meta is not None else None,
    )
