"""The documented CLI shape stays wired up, and the README demo is real output."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ctxpack import load_jsonl, pack
from ctxpack.cli import build_parser


def test_pack_command_accepts_the_documented_flags():
    parser = build_parser()
    args = parser.parse_args(
        [
            "pack",
            "items.jsonl",
            "--budget",
            "4000",
            "--reserve",
            "500",
            "--order",
            "edges",
            "--dedupe",
            "0.8",
            "--json",
            "--fail-if-dropped-pinned",
        ]
    )
    assert args.items == "items.jsonl"
    assert args.budget == 4000
    assert args.reserve == 500
    assert args.order == "edges"
    assert args.dedupe == 0.8
    assert args.as_json is True
    assert args.fail_if_dropped_pinned is True


def test_example_shows_keep_cut_and_drop():
    root = Path(__file__).resolve().parents[1]
    items = load_jsonl(root / "examples" / "items.jsonl")
    result = pack(items, budget=240, reserve=30, order="edges", dedupe=0.8)
    assert {d.id: d.status for d in result.decisions} == {
        "policy": "keep",
        "question": "keep",
        "migration": "keep",
        "migration-copy": "drop",
        "ledger": "cut",
        "changelog": "drop",
    }
    assert result.prompt_ids == ["policy", "migration", "ledger", "question"]
    assert result.solver == "dp"
    assert result.tokens_used == 206
    assert result.tokens_used <= result.effective_budget


def test_readme_demo_matches_the_cli():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text(encoding="utf-8")
    block = readme.split("<!-- demo:start -->", 1)[1].split("<!-- demo:end -->", 1)[0]
    lines = block.strip().splitlines()
    assert lines[0].startswith("```")
    assert lines[-1] == "```"
    documented = "\n".join(lines[1:-1]) + "\n"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "ctxpack",
            "pack",
            str(root / "examples" / "items.jsonl"),
            "--budget",
            "240",
            "--reserve",
            "30",
            "--order",
            "edges",
            "--dedupe",
            "0.8",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == documented
