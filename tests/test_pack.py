"""End-to-end packing."""

from __future__ import annotations

import pytest

from ctxpack import Item, format_report, loads_jsonl, pack

from conftest import CharCounter, SquareCounter


def _pack(items, **kwargs):
    kwargs.setdefault("separator", "")
    kwargs.setdefault("counter", CharCounter())
    kwargs.setdefault("min_keep_tokens", 1)
    return pack(items, **kwargs)


def test_pinned_item_beats_a_higher_value_neighbor():
    items = [
        Item("useful", "U" * 8, value=100, kind="rag"),
        Item("policy", "P" * 4, value=1, kind="chat", pinned=True, role="system"),
    ]
    result = _pack(items, budget=6, min_keep_tokens=3)
    by_id = {d.id: d for d in result.decisions}
    assert by_id["policy"].status == "keep"
    assert by_id["policy"].reason == "pinned"
    assert by_id["policy"].text == "P" * 4
    assert by_id["useful"].status == "drop"
    assert by_id["useful"].reason == "over-budget"
    assert result.prompt == "P" * 4
    assert result.tokens_used <= result.effective_budget


def test_reserve_shrinks_the_effective_budget():
    items = [Item("a", "12345", value=1), Item("b", "abcde", value=1)]
    # min_keep above the 1-token remainder so the second item is dropped
    # rather than trimmed into a one-character sliver.
    result = _pack(items, budget=10, reserve=4, min_keep_tokens=5)
    assert result.effective_budget == 6
    assert len(result.kept) == 1
    assert len(result.dropped) == 1
    assert result.tokens_used <= 6
    both = _pack(items, budget=10, reserve=0, min_keep_tokens=5)
    assert len(both.kept) == 2


def test_filler_truncates_one_leftover_item():
    items = [Item("a", "AAAAAA", value=10), Item("b", "B" * 10, value=9)]
    result = _pack(items, budget=10, truncate_strategy="head")
    by_id = {d.id: d for d in result.decisions}
    assert by_id["a"].status == "keep"
    assert by_id["a"].tokens_kept == 6
    assert by_id["b"].status == "cut"
    assert by_id["b"].reason == "truncated"
    assert by_id["b"].text == "BBBB"
    assert by_id["b"].tokens_kept == 4
    assert result.prompt == "AAAAAABBBB"
    assert result.tokens_used == 10
    assert result.solver == "dp"


def test_pinned_overflow_truncates_then_drops_the_cheapest():
    items = [
        Item("hi", "A" * 8, value=5, pinned=True),
        Item("lo", "B" * 8, value=1, pinned=True),
    ]
    result = _pack(items, budget=6, min_keep_tokens=4, truncate_strategy="head")
    by_id = {d.id: d for d in result.decisions}
    assert by_id["hi"].status == "cut"
    assert by_id["hi"].text == "AAAA"
    assert by_id["lo"].status == "drop"
    assert by_id["lo"].reason == "pinned-overflow"
    assert result.pinned_dropped[0].id == "lo"
    assert result.tokens_used <= 6


def test_report_lists_keep_cut_and_drop():
    items = [
        Item("keep", "AAAAAA", value=10, kind="rag"),
        Item("cut", "B" * 10, value=9, kind="tool"),
        Item("copy", "AAAAAA", value=1, kind="rag"),
    ]
    result = _pack(items, budget=10, dedupe=0.8, truncate_strategy="head")
    text = format_report(result)
    assert "KEEP" in text
    assert "CUT" in text
    assert "DROP" in text
    assert "duplicate of keep" in text
    assert result.prompt in text
    assert len(result.kept) >= 1
    assert len(result.cut) == 1
    assert len(result.dropped) == 1


def test_edges_order_is_applied_to_the_prompt():
    items = [Item(str(value), "x", value=value) for value in (10, 9, 8, 7, 6)]
    result = _pack(items, budget=10, order="edges")
    assert result.prompt_ids == ["10", "8", "6", "7", "9"]
    assert result.prompt == "xxxxx"


def test_best_first_and_original_orders():
    items = [
        Item("a", "a", value=1),
        Item("b", "b", value=5),
        Item("c", "c", value=3),
        Item("d", "d", value=4),
        Item("e", "e", value=2),
    ]
    best = _pack(items, budget=10, order="best-first")
    original = _pack(items, budget=10, order="original")
    assert best.prompt_ids == ["b", "d", "c", "e", "a"]
    assert original.prompt_ids == ["a", "b", "c", "d", "e"]
    assert best.prompt == "bdcea"
    assert original.prompt == "abcde"


def test_separator_counts_against_the_budget():
    items = [Item("a", "aaaa", value=2), Item("b", "bbbb", value=1)]
    counter = CharCounter()
    result = pack(
        items,
        budget=8,
        separator="\n",
        counter=counter,
        min_keep_tokens=1,
        truncate_strategy="head",
    )
    assert result.prompt == "aaaa\nbbb"
    assert result.tokens_used == counter.count(result.prompt) == 8
    assert {d.id: d.status for d in result.decisions} == {"a": "keep", "b": "cut"}


def test_superadditive_counter_still_respects_the_budget():
    counter = SquareCounter()
    items = [Item("a", "abcd", value=2), Item("b", "efgh", value=1)]
    result = pack(
        items,
        budget=40,
        separator="",
        counter=counter,
        min_keep_tokens=1,
        truncate_strategy="head",
    )
    assert result.tokens_used == counter.count(result.prompt)
    assert result.tokens_used <= 40
    assert counter.count("abcdefgh") > 40
    assert result.prompt != "abcdefgh"


def test_default_heuristic_counter():
    result = pack([Item("a", "abcd")], budget=10, separator="", min_keep_tokens=1)
    assert result.counter == "heuristic"
    assert result.tokens_used == 1
    assert result.decisions[0].status == "keep"


def test_kinds_roles_and_meta_are_preserved():
    items = [
        Item("c", "hi", kind="chat", role="user", meta={"source": "thread"}),
        {"id": "t", "text": "ok", "kind": "tool", "value": 2},
    ]
    result = _pack(items, budget=20)
    by_id = {d.id: d for d in result.decisions}
    assert by_id["c"].kind == "chat"
    assert by_id["c"].role == "user"
    assert by_id["c"].meta == {"source": "thread"}
    assert by_id["t"].kind == "tool"
    payload = result.to_dict()
    assert payload["kept"] == 2
    assert payload["tokens_remaining"] == payload["effective_budget"] - payload["tokens_used"]
    assert payload["decisions"][0]["meta"]["source"] == "thread"


def test_jsonl_aliases_comments_and_blank_lines():
    text = """
# a comment

{"id": "a", "content": "hello", "priority": 3, "kind": "chat", "role": "user"}
{"text": "tool", "score": 2, "type": "tool", "pinned": "no"}
{"id": "p", "text": "stay", "pinned": "yes", "value": 4}
"""
    items = loads_jsonl(text)
    assert [(item.id, item.text, item.value, item.kind, item.pinned) for item in items] == [
        ("a", "hello", 3.0, "chat", False),
        ("item-1", "tool", 2.0, "tool", False),
        ("p", "stay", 4.0, "text", True),
    ]
    assert items[0].role == "user"


def test_jsonl_reports_the_bad_line():
    with pytest.raises(ValueError, match=r":2:"):
        loads_jsonl('{"text": "ok"}\nnot-json\n')
    with pytest.raises(ValueError, match="missing text"):
        loads_jsonl('{"id": "a"}\n')


def test_duplicate_ids_and_invalid_budget_error():
    with pytest.raises(ValueError, match="duplicate item id"):
        _pack([Item("a", "x"), Item("a", "y")], budget=10)
    with pytest.raises(ValueError, match="reserve exceeds budget"):
        _pack([Item("a", "x")], budget=5, reserve=6)
    with pytest.raises(ValueError, match="budget"):
        _pack([Item("a", "x")], budget=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Item("a", "x", value=-1)
    with pytest.raises(ValueError, match="dedupe"):
        _pack([Item("a", "x")], budget=5, dedupe=1.5)
    with pytest.raises(ValueError, match="order"):
        _pack([Item("a", "x")], budget=5, order="shuffle")


def test_empty_input_and_empty_text():
    empty = _pack([], budget=10)
    assert empty.prompt == ""
    assert empty.tokens_used == 0
    assert empty.decisions == []

    result = _pack([Item("a", ""), Item("b", "hi")], budget=10)
    by_id = {d.id: d for d in result.decisions}
    assert by_id["a"].status == "drop"
    assert by_id["a"].reason == "empty"
    assert by_id["b"].status == "keep"
    assert result.prompt == "hi"


def test_generator_input_and_zero_value_leftover():
    result = _pack((Item(str(i), "q", value=1) for i in range(3)), budget=10)
    assert len(result.kept) == 3

    filled = _pack(
        [Item("a", "AAAA", value=5), Item("z", "ZZ", value=0)],
        budget=10,
    )
    assert {d.status for d in filled.decisions} == {"keep"}

    blocked = _pack(
        [Item("a", "AAAAAA", value=5), Item("z", "ZZZZ", value=0)],
        budget=6,
    )
    assert next(d for d in blocked.decisions if d.id == "z").status == "drop"


def test_forced_greedy_solver_on_the_density_trap():
    # Char weights equal the knapsack weights when the separator is empty.
    # min_keep blocks the 1-token filler, so the solver choice is visible:
    # greedy keeps the dense 2-token item, DP keeps the bulky 3-token item.
    items = [Item("dense", "AA", value=10), Item("bulky", "BBB", value=12)]
    greedy = _pack(items, budget=3, solver="greedy", min_keep_tokens=2)
    exact = _pack(items, budget=3, solver="dp", min_keep_tokens=2)
    assert greedy.solver == "greedy"
    assert [d.id for d in greedy.selected] == ["dense"]
    assert exact.solver == "dp"
    assert [d.id for d in exact.selected] == ["bulky"]


def test_many_items_use_the_greedy_solver():
    items = [Item(str(i), "x", value=1) for i in range(19)]
    result = _pack(items, budget=10, dp_max_items=18)
    assert result.solver == "greedy"
    assert len(result.kept) == 10
    assert result.tokens_used == 10


def test_decisions_stay_in_input_order():
    items = [Item("a", "a", value=1), Item("b", "b", value=5), Item("c", "c", value=3)]
    result = _pack(items, budget=10, order="best-first")
    assert [d.id for d in result.decisions] == ["a", "b", "c"]
    assert result.prompt_ids[0] == "b"


def test_budget_holds_for_every_strategy():
    from ctxpack import HeuristicTokenCounter

    items = [
        Item("policy", "Pinned policy text that must stay.", pinned=True, value=1, kind="chat"),
        Item("a", "migration window details " * 12, value=5, kind="rag"),
        Item("b", "tool output row " * 10, value=3, kind="tool"),
        Item("copy", "migration window details " * 12, value=2, kind="rag"),
        Item("noise", "unrelated changelog note " * 8, value=1, kind="rag"),
    ]
    counter = HeuristicTokenCounter()
    for order in ("edges", "best-first", "original"):
        for strategy in ("head", "tail", "middle-ellipsis", "sentence"):
            for budget in (40, 90, 220):
                result = pack(
                    items,
                    budget=budget,
                    reserve=8,
                    order=order,
                    dedupe=0.8,
                    truncate_strategy=strategy,
                    counter=counter,
                    min_keep_tokens=8,
                )
                assert result.tokens_used == counter.count(result.prompt)
                assert result.tokens_used <= result.effective_budget
                assert any(d.id == "copy" and d.reason == "duplicate" for d in result.decisions)


def test_sentence_truncation_inside_pack():
    text = "Alpha sentence. Beta sentence. Gamma goes on and on without stopping."
    items = [Item("only", text, value=1)]
    result = _pack(items, budget=len("Alpha sentence."), truncate_strategy="sentence")
    decision = result.decisions[0]
    assert decision.status == "cut"
    assert decision.text == "Alpha sentence."
    assert decision.text.endswith(".")
