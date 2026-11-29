"""Pack RAG chunks, chat history, and tool outputs into an LLM token budget."""

from ctxpack.models import Decision, Item, PackResult
from ctxpack.order import ORDERINGS, order_items
from ctxpack.pack import load_jsonl, loads_jsonl, pack
from ctxpack.report import format_report
from ctxpack.shingles import jaccard, shingles
from ctxpack.tokens import HeuristicTokenCounter, TiktokenCounter, TokenCounter, get_counter
from ctxpack.truncate import ELLIPSIS, TRUNCATE_STRATEGIES, truncate

__version__ = "0.1.0"

__all__ = [
    "Decision",
    "ELLIPSIS",
    "HeuristicTokenCounter",
    "Item",
    "ORDERINGS",
    "PackResult",
    "TRUNCATE_STRATEGIES",
    "TiktokenCounter",
    "TokenCounter",
    "format_report",
    "get_counter",
    "jaccard",
    "load_jsonl",
    "loads_jsonl",
    "order_items",
    "pack",
    "shingles",
    "truncate",
    "__version__",
]
