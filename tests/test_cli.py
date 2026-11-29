"""CLI behavior."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ctxpack import __version__
from ctxpack.cli import main


def _write(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "items.jsonl"
    path.write_text(body, encoding="utf-8")
    return path


def test_human_report_includes_the_prompt(tmp_path, capsys):
    path = _write(
        tmp_path,
        "\n".join(
            [
                json.dumps({"id": "policy", "text": "Always cite sources.", "pinned": True, "value": 5, "kind": "chat", "role": "system"}),
                json.dumps({"id": "note", "text": "The migration window is Tuesday.", "value": 3, "kind": "rag"}),
            ]
        ),
    )
    code = main(["pack", str(path), "--budget", "200", "--reserve", "10", "--order", "original"])
    captured = capsys.readouterr()
    assert code == 0
    assert "SELECTED" in captured.out
    assert "Always cite sources." in captured.out
    assert "tokens=" in captured.out
    assert captured.err == ""


def test_json_report(tmp_path, capsys):
    path = _write(tmp_path, json.dumps({"id": "a", "text": "hello context", "value": 2, "kind": "tool"}) + "\n")
    code = main(["pack", str(path), "--budget", "100", "--json", "--order", "edges"])
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["budget"] == 100
    assert payload["order"] == "edges"
    assert payload["decisions"][0]["id"] == "a"
    assert payload["decisions"][0]["status"] == "keep"
    assert "hello context" in payload["prompt"]


def test_fail_if_dropped_pinned_exits_nonzero(tmp_path, capsys):
    path = _write(
        tmp_path,
        json.dumps({"id": "pin", "text": "X" * 100, "pinned": True, "value": 1}) + "\n",
    )
    code = main(
        [
            "pack",
            str(path),
            "--budget",
            "5",
            "--min-keep",
            "50",
            "--fail-if-dropped-pinned",
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "DROP" in captured.out
    assert "pinned-overflow" in captured.out


def test_truncated_pinned_item_is_not_a_failure(tmp_path, capsys):
    path = _write(
        tmp_path,
        json.dumps({"id": "pin", "text": "X" * 100, "pinned": True, "value": 1}) + "\n",
    )
    code = main(
        [
            "pack",
            str(path),
            "--budget",
            "5",
            "--min-keep",
            "1",
            "--fail-if-dropped-pinned",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["pinned_dropped"] == 0
    assert payload["decisions"][0]["status"] == "cut"


def test_missing_file_and_bad_json(tmp_path, capsys):
    code = main(["pack", str(tmp_path / "missing.jsonl"), "--budget", "10"])
    captured = capsys.readouterr()
    assert code == 2
    assert "not found" in captured.err

    bad = _write(tmp_path, "{not json}\n")
    code = main(["pack", str(bad), "--budget", "10"])
    captured = capsys.readouterr()
    assert code == 2
    assert "ctxpack:" in captured.err


def test_dedupe_flag_drops_a_near_copy(tmp_path, capsys):
    text = "alpha beta gamma delta epsilon zeta eta theta"
    path = _write(
        tmp_path,
        "\n".join(
            [
                json.dumps({"id": "a", "text": text, "value": 5}),
                json.dumps({"id": "b", "text": text, "value": 1}),
            ]
        )
        + "\n",
    )
    code = main(["pack", str(path), "--budget", "4000", "--dedupe", "0.8", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    by_id = {d["id"]: d for d in payload["decisions"]}
    assert by_id["b"]["status"] == "drop"
    assert by_id["b"]["duplicate_of"] == "a"
    assert by_id["a"]["status"] == "keep"


def test_bad_order_is_a_usage_error():
    with pytest.raises(SystemExit) as exc:
        main(["pack", "items.jsonl", "--budget", "10", "--order", "nope"])
    assert exc.value.code == 2


def test_version_flag():
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0


def test_module_help_runs():
    env = os.environ.copy()
    root = Path(__file__).resolve().parents[1]
    env["PYTHONPATH"] = str(root / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "ctxpack", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0
    assert "pack" in proc.stdout
    assert "budget" in proc.stdout


def test_package_version_matches_pyproject():
    text = Path("pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{__version__}"' in text
