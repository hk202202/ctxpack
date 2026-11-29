"""Word-shingle Jaccard near-duplicate detection."""

from __future__ import annotations

import re
from typing import Iterable, TypeVar

_WORDS = re.compile(r"\w+", re.UNICODE)

T = TypeVar("T")


def shingles(text: str, n: int = 3) -> set[str]:
    """Return the set of word n-grams in ``text``.

    Text is lowercased and split on word characters. When the text has fewer
    than ``n`` words, the set of individual words is used so short strings
    still compare. A string with no words yields an empty set.
    """

    if n < 1:
        raise ValueError("shingle size must be >= 1")
    words = _WORDS.findall(text.lower())
    if len(words) < n:
        return set(words)
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def jaccard(left: set[str], right: set[str]) -> float:
    """Jaccard similarity ``|A ∩ B| / |A ∪ B``.

    Two empty sets are treated as identical (similarity 1). An empty set
    against a non-empty set is 0.
    """

    if not left and not right:
        return 1.0
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    if intersection == 0:
        return 0.0
    return intersection / len(left | right)


def find_duplicates(
    items: Iterable[T],
    threshold: float,
    *,
    shingle_size: int = 3,
    text_of,
    pinned_of,
    value_of,
    index_of,
    id_of,
) -> dict[str, str]:
    """Return ``{dropped_id: kept_id}`` for items at or above ``threshold``.

    Exemplars are chosen pinned-first, then by descending value, then by input
    order. A pinned item is never dropped as a duplicate. Later items whose
    shingle set meets the threshold against any exemplar are dropped in favor
    of that exemplar.
    """

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("dedupe threshold must be between 0 and 1")
    ordered = sorted(
        list(items),
        key=lambda it: (-int(bool(pinned_of(it))), -float(value_of(it)), int(index_of(it))),
    )
    exemplars: list[tuple[str, set[str]]] = []
    dropped: dict[str, str] = {}
    for item in ordered:
        item_id = str(id_of(item))
        grams = shingles(str(text_of(item)), shingle_size)
        match: str | None = None
        for exemplar_id, exemplar_grams in exemplars:
            if jaccard(grams, exemplar_grams) >= threshold:
                match = exemplar_id
                break
        if match is not None and not pinned_of(item):
            dropped[item_id] = match
            continue
        exemplars.append((item_id, grams))
    return dropped
