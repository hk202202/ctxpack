"""Shared counters for packing tests."""

from __future__ import annotations


class CharCounter:
    """One character, one token. Makes budget math exact."""

    name = "char"

    def count(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError("token counter expected str")
        return len(text)


class SquareCounter:
    """Superadditive counter: joining text costs more than the parts."""

    name = "square"

    def count(self, text: str) -> int:
        if not isinstance(text, str):
            raise TypeError("token counter expected str")
        return len(text) ** 2
