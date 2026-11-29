# ctxpack

ctxpack packs RAG chunks, chat history, and tool outputs into an LLM token budget.

Pinned items always go in. Everything else is a priority knapsack: exact dynamic programming when the input is small, greedy by value per token otherwise. Near-duplicates come out, a leftover gap can be filled by truncating one more item, and what remains is ordered so the important parts sit at the edges rather than lost in the middle.

The library and the `ctxpack` CLI have no required dependencies. Python 3.10 or newer.

## Install

```bash
pip install -e .
```

Accurate BPE counts are optional:

```bash
pip install tiktoken
# or
pip install "ctxpack[tiktoken]"
```

## CLI

```text
ctxpack pack items.jsonl --budget 4000 --reserve 500 --order edges --dedupe 0.8 [--json] [--fail-if-dropped-pinned]
```

| Flag | Meaning |
| --- | --- |
| `--budget` | Total token budget. Required. |
| `--reserve` | Tokens held back for the reply or other instructions. The packer spends `budget - reserve`. |
| `--order` | `edges` (default), `best-first`, or `original`. |
| `--dedupe` | Drop a later item when its word-shingle Jaccard similarity to a kept item is at least this threshold (0 to 1). Omit to disable. |
| `--truncate` | `head` (default), `tail`, `middle-ellipsis`, or `sentence`. |
| `--json` | Print the machine-readable report instead of the text report. |
| `--fail-if-dropped-pinned` | Exit 1 when a pinned item is dropped. Truncating a pinned item is not a failure. |
| `--counter` | `heuristic` (default) or `tiktoken`. |
| `--encoding` | tiktoken encoding or model name. Default `cl100k_base`. |
| `--min-keep` | Shortest fragment that may be kept when cutting. Default 8. |
| `--solver` | `auto` (default), `dp`, or `greedy`. |

Each input line is a JSON object. `text` is required (`content` is accepted). `value` ranks the item (`priority` and `score` are accepted). `kind` is a label such as `rag`, `chat`, or `tool`. `pinned` keeps the item out of the knapsack. `role` is stored for chat turns. Blank lines and `#` comments are skipped.

## Demo

`examples/items.jsonl` is a billing-migration question: a pinned instruction, the user turn, a passage, a near-copy of that passage, a long ledger tool result, and a low-value facilities note. The file is small, so the interesting budget is 240 with 30 tokens held in reserve (210 tokens to spend), not a 4,000-token window that would swallow every line.

```bash
ctxpack pack examples/items.jsonl --budget 240 --reserve 30 --order edges --dedupe 0.8
```

<!-- demo:start -->
```text
ctxpack  kept=3  cut=1  dropped=2  tokens=206/210  budget=240  reserve=30  order=edges  solver=dp  truncate=head  dedupe=0.8

SELECTED
   1. KEEP  chat  policy              36 tok  value=10  pinned
   2. KEEP  rag   migration           63 tok  value=8
   3. CUT   tool  ledger          83/380 tok  value=6  truncated
   4. KEEP  chat  question            23 tok  value=9

DROPPED
      DROP  rag   migration-copy      64 tok  value=2  duplicate of migration
      DROP  rag   changelog          113 tok  value=1  over-budget

----- prompt -----
Answer only from the packed context. Cite the source id on every figure. If a fact is missing, say so. Do not invent invoice amounts or dates.

April billing migration: enterprise invoices INV-104, INV-118, and INV-133 move from Net-15 to Net-30. INV-107 stays on Net-15 because the contract rider expires in June. Proration uses the March close snapshot. Credits already issued are not reopened.

ledger.search results:
INV-201 acme-01 status=open balance=1217.40 currency=USD terms=Net-15 issued=2026-03-01
INV-202 acme-02 status=open balance=1234.40 currency=USD terms=Net-15 issued=2026-03-02
INV-203 acme-03 status=open balance=1251.40 currency=USD terms=Net-15 issued=2026-03-03
INV-204 acme-04 status=open balance=1268.40

Which invoices move to Net-30 in the April billing migration, and which ones stay on Net-15?
```
<!-- demo:end -->

What the report is showing:

- `policy` is pinned, so it is kept whole even though a higher-density chunk could have used those tokens. It also opens the prompt because it has the highest value.
- `question` is the second most valuable item, so `edges` places it last. The two strongest items bracket the prompt.
- `migration` is kept whole. `migration-copy` differs by a few words (Jaccard about 0.95) and is dropped as a duplicate of `migration`. Pinned items are never dropped for being similar.
- `ledger` does not fit. Head truncation keeps the first 83 of its 380 tokens, and the row stops mid-record at `1268.40`.
- `changelog` is low value and does not fit, so it is dropped.
- Six items is inside the exact-DP limit, so `solver=dp`. 206 of the 210 spendable tokens are used. The blank lines between blocks are part of that count.

`--json` prints the same decisions, the prompt, and token totals as one object. `--fail-if-dropped-pinned` would exit 0 here, because the pinned item was kept.

## Library

```python
from ctxpack import Item, pack

result = pack(
    [
        Item("policy", "Cite the source id.", kind="chat", role="system", pinned=True, value=10),
        Item("migration", "INV-104 moves to Net-30.", kind="rag", value=8),
        Item("ledger", "..." * 200, kind="tool", value=6),
    ],
    budget=240,
    reserve=30,
    order="edges",
    dedupe=0.8,
)
print(result.prompt)
for decision in result.decisions:
    print(decision.status, decision.id, decision.reason, decision.tokens_kept)
```

`result.decisions` is in input order. `result.selected` and `result.prompt` are in prompt order. `result.tokens_used` is the counter's count of the prompt and is always at most `budget - reserve`. `result.to_dict()` is the `--json` payload.

A counter is any object with `count(text) -> int`. Counts must be monotonic over prefixes and suffixes. Pass one with `counter=`.

```python
from ctxpack import get_counter, pack, load_jsonl

result = pack(load_jsonl("examples/items.jsonl"), budget=240, reserve=30, counter=get_counter("tiktoken"))
```

## How a pack is built

1. **Near-duplicates.** Text is lowercased and split into words. Similarity is the Jaccard index of word trigrams (shorter texts compare their words). Items are considered pinned-first, then by value. A pinned item is never the one that gets dropped. `--dedupe 0.8` drops an unpinned item at similarity 0.8 or higher.
2. **Pinned items.** They are placed before anyone else competes. If they overflow the budget, the lowest-value pinned items are truncated with the selected strategy down to `--min-keep`. A pinned item is dropped only when it still cannot fit, with reason `pinned-overflow`.
3. **Knapsack.** The remaining capacity is a 0/1 knapsack over unpinned items. The objective is total value. `auto` uses exact DP when there are at most 18 candidates and the capacity is at most 5,000 tokens; otherwise it sorts by value/token and takes items greedily. Ties prefer the higher value, then the earlier input. On a pure value tie, DP keeps the solution it found first.
4. **One cut to fill the gap.** After the whole items are chosen, the single highest-density leftover is truncated to the remaining tokens if that fragment is at least `--min-keep` tokens. At most one unpinned item is cut this way.
5. **Order.** `original` keeps input order. `best-first` sorts by value. `edges` walks that ranking and deals items alternately to the front and the back, then reverses the back half so the second-best item closes the prompt. Ranked values `[10, 9, 8, 7, 6]` become `[10, 8, 6, 7, 9]`.
6. **Render check.** The prompt is the kept texts joined by a blank line (the separator counts toward the budget). If a counter is not additive across that join, the lowest-value item is shortened or dropped until the measured prompt fits.

Decision reasons are `pinned`, `selected`, `truncated`, `duplicate`, `over-budget`, `pinned-overflow`, and `empty`.

## Token counters

The default heuristic is `ceil(len(text) / 4)`, which is 0 for an empty string. It matches the usual English average for BPE tokenizers and does not need a model file. It is deterministic: the same text always yields the same budget.

`tiktoken` is imported only when `--counter tiktoken` (or `get_counter("tiktoken")`) is requested. If it is not installed, that request raises `ImportError`.

## Development

```bash
pip install -e ".[dev]"
pytest
```

GitHub Actions runs the suite on Python 3.10, 3.11, and 3.12.

## License

MIT. See [LICENSE](LICENSE).
