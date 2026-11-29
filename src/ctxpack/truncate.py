"""Truncation strategies that honor a token counter."""

from __future__ import annotations

import re

from ctxpack.tokens import HeuristicTokenCounter, TokenCounter

TRUNCATE_STRATEGIES = ("head", "tail", "middle-ellipsis", "sentence")
_ALIASES = {"middle": "middle-ellipsis"}

# Spaces keep the marker from gluing to the surrounding words.
ELLIPSIS = " … "

_SENTENCE = re.compile(r"[.!?。！？][\"')\]]*")


def normalize_strategy(strategy: str) -> str:
    name = _ALIASES.get(strategy, strategy)
    if name not in TRUNCATE_STRATEGIES:
        choices = ", ".join(TRUNCATE_STRATEGIES)
        raise ValueError(f"unknown truncate strategy {strategy!r}; expected one of: {choices}")
    return name


def _counter(counter: TokenCounter | None) -> TokenCounter:
    return counter if counter is not None else HeuristicTokenCounter()


def fit_prefix(text: str, max_tokens: int, counter: TokenCounter) -> str:
    """Longest prefix of ``text`` whose token count is <= ``max_tokens``."""

    if max_tokens <= 0 or not text:
        return ""
    if counter.count(text) <= max_tokens:
        return text
    lo = 0
    hi = len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if counter.count(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return _snap_head(text, lo)


def fit_suffix(text: str, max_tokens: int, counter: TokenCounter) -> str:
    """Longest suffix of ``text`` whose token count is <= ``max_tokens``."""

    if max_tokens <= 0 or not text:
        return ""
    if counter.count(text) <= max_tokens:
        return text
    lo = 0
    hi = len(text)
    while lo < hi:
        mid = (lo + hi) // 2
        if counter.count(text[mid:]) <= max_tokens:
            hi = mid
        else:
            lo = mid + 1
    return _snap_tail(text, lo)


def _snap_head(text: str, cut: int) -> str:
    """Retreat a mid-word cut to the previous space, within 16 characters."""

    if cut <= 0:
        return ""
    if cut >= len(text):
        return text
    raw = text[:cut]
    if raw[-1].isspace() or text[cut].isspace():
        return raw.rstrip()
    window_start = max(0, cut - 16)
    rel = text.rfind(" ", window_start, cut)
    if rel <= window_start:
        return raw
    snapped = text[:rel].rstrip()
    return snapped if snapped else raw


def _snap_tail(text: str, start: int) -> str:
    """Advance a mid-word cut to the next space, within 16 characters."""

    if start <= 0:
        return text
    if start >= len(text):
        return ""
    raw = text[start:]
    if text[start - 1].isspace() or text[start].isspace():
        return raw.lstrip()
    window = text[start : start + 16]
    rel = window.find(" ")
    if rel == -1:
        return raw
    snapped = text[start + rel :].lstrip()
    return snapped if snapped else raw


def _sentence_ends(text: str) -> list[int]:
    ends: list[int] = []
    for match in _SENTENCE.finditer(text):
        end = match.end()
        if end == len(text) or text[end].isspace():
            ends.append(end)
    for index, char in enumerate(text):
        if char == "\n":
            ends.append(index + 1)
    return sorted(set(ends))


def truncate(
    text: str,
    max_tokens: int,
    strategy: str = "head",
    counter: TokenCounter | None = None,
) -> str:
    """Shorten ``text`` to at most ``max_tokens``.

    Strategies:

    - ``head``: keep the beginning.
    - ``tail``: keep the end.
    - ``middle-ellipsis`` (alias ``middle``): keep both ends and join them
      with an ellipsis.
    - ``sentence``: keep the longest head that ends on a sentence or line
      boundary. Falls back to ``head`` when no boundary fits.

    Head and tail cuts snap to a nearby word boundary when one is close.
    """

    if max_tokens < 0:
        raise ValueError("max_tokens must be >= 0")
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    name = normalize_strategy(strategy)
    tokens = _counter(counter)
    if max_tokens == 0 or text == "":
        return ""
    if tokens.count(text) <= max_tokens:
        return text
    if name == "head":
        return fit_prefix(text, max_tokens, tokens)
    if name == "tail":
        return fit_suffix(text, max_tokens, tokens)
    if name == "middle-ellipsis":
        return _truncate_middle(text, max_tokens, tokens)
    return _truncate_sentence(text, max_tokens, tokens)


def _truncate_middle(text: str, max_tokens: int, counter: TokenCounter) -> str:
    ellipsis_tokens = counter.count(ELLIPSIS)
    if max_tokens <= ellipsis_tokens:
        return fit_prefix(text, max_tokens, counter)
    remain = max_tokens - ellipsis_tokens
    head_budget = remain // 2
    tail_budget = remain - head_budget
    head = fit_prefix(text, head_budget, counter)
    tail = fit_suffix(text, tail_budget, counter)
    if not head and not tail:
        return fit_prefix(text, max_tokens, counter)
    if len(head) + len(tail) >= len(text):
        # The two sides met. The whole string did not fit, so keep the head.
        return fit_prefix(text, max_tokens, counter)
    combined = head + ELLIPSIS + tail
    # Neighboring pieces can share a token on some counters. Shrink until the
    # real combined count fits, preserving both sides as long as possible.
    while counter.count(combined) > max_tokens and (head or tail):
        if len(head) >= len(tail) and head:
            head = head[:-1].rstrip()
        elif tail:
            tail = tail[1:].lstrip() if len(tail) > 1 else ""
        else:
            head = head[:-1]
        if not head and not tail:
            break
        combined = head + ELLIPSIS + tail
    if counter.count(combined) > max_tokens:
        return fit_prefix(text, max_tokens, counter)
    return combined


def _truncate_sentence(text: str, max_tokens: int, counter: TokenCounter) -> str:
    best = ""
    best_len = -1
    for end in _sentence_ends(text):
        piece = text[:end].rstrip()
        if not piece:
            continue
        if counter.count(piece) <= max_tokens and len(piece) > best_len:
            best = piece
            best_len = len(piece)
    if best:
        return best
    return fit_prefix(text, max_tokens, counter)
