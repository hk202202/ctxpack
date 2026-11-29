"""Command-line interface for ctxpack."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from ctxpack import __version__
from ctxpack.pack import pack, load_jsonl
from ctxpack.report import format_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ctxpack",
        description=(
            "Pack RAG chunks, chat history, and tool outputs into an LLM token budget."
        ),
    )
    parser.add_argument("--version", action="version", version=f"ctxpack {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    pack_parser = sub.add_parser("pack", help="pack a JSONL file of items into a token budget")
    pack_parser.add_argument("items", help="JSONL file, one item per line")
    pack_parser.add_argument("--budget", type=int, required=True, help="total token budget")
    pack_parser.add_argument(
        "--reserve",
        type=int,
        default=0,
        help="tokens withheld from the budget for a reply or instructions (default: 0)",
    )
    pack_parser.add_argument(
        "--order",
        default="edges",
        choices=["edges", "best-first", "original"],
        help="prompt order (default: edges)",
    )
    pack_parser.add_argument(
        "--dedupe",
        type=float,
        default=None,
        help="drop near-duplicates at or above this Jaccard threshold, 0 to 1",
    )
    pack_parser.add_argument(
        "--truncate",
        default="head",
        choices=["head", "tail", "middle-ellipsis", "sentence"],
        help="how to shorten an item that does not fit (default: head)",
    )
    pack_parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="print the machine-readable report",
    )
    pack_parser.add_argument(
        "--fail-if-dropped-pinned",
        action="store_true",
        help="exit with status 1 if a pinned item is dropped",
    )
    pack_parser.add_argument(
        "--counter",
        default="heuristic",
        choices=["heuristic", "tiktoken"],
        help="token counter (default: heuristic)",
    )
    pack_parser.add_argument(
        "--encoding",
        default="cl100k_base",
        help="tiktoken encoding or model name (default: cl100k_base)",
    )
    pack_parser.add_argument(
        "--min-keep",
        type=int,
        default=8,
        dest="min_keep",
        help="minimum tokens to retain when truncating (default: 8)",
    )
    pack_parser.add_argument(
        "--separator",
        default="\n\n",
        help="string inserted between packed items (default: a blank line)",
    )
    pack_parser.add_argument(
        "--solver",
        default="auto",
        choices=["auto", "dp", "greedy"],
        help="knapsack solver (default: auto)",
    )
    pack_parser.add_argument(
        "--shingle-size",
        type=int,
        default=3,
        dest="shingle_size",
        help="word shingle size for near-duplicate detection (default: 3)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI. Returns a process exit code and does not call ``sys.exit``."""

    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "pack":
        return _pack_command(args)
    parser.error(f"unknown command {args.command}")
    return 2


def _pack_command(args: argparse.Namespace) -> int:
    try:
        items = load_jsonl(args.items)
        result = pack(
            items,
            budget=args.budget,
            reserve=args.reserve,
            order=args.order,
            dedupe=args.dedupe,
            truncate_strategy=args.truncate,
            counter=args.counter,
            separator=args.separator,
            min_keep_tokens=args.min_keep,
            solver=args.solver,
            shingle_size=args.shingle_size,
            encoding=args.encoding,
        )
    except FileNotFoundError as exc:
        print(f"ctxpack: {exc}", file=sys.stderr)
        return 2
    except (ValueError, TypeError, ImportError, OSError) as exc:
        print(f"ctxpack: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        json.dump(result.to_dict(), sys.stdout, indent=2, ensure_ascii=False)
        sys.stdout.write("\n")
    else:
        sys.stdout.write(format_report(result))
    if args.fail_if_dropped_pinned and result.pinned_dropped:
        return 1
    return 0


def cli() -> None:
    """Setuptools console-script entry point."""

    sys.exit(main())
