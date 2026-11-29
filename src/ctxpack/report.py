"""Human-readable keep/cut/drop report."""

from __future__ import annotations

from ctxpack.models import Decision, PackResult


def _value(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def format_report(result: PackResult) -> str:
    """Render a stable text report followed by the packed prompt."""

    dedupe = "off" if result.dedupe is None else f"{result.dedupe:g}"
    header = (
        f"ctxpack  kept={len(result.kept)}  cut={len(result.cut)}  "
        f"dropped={len(result.dropped)}  "
        f"tokens={result.tokens_used}/{result.effective_budget}  "
        f"budget={result.budget}  reserve={result.reserve}  "
        f"order={result.order}  solver={result.solver}  "
        f"truncate={result.truncate}  dedupe={dedupe}"
    )
    decisions = result.decisions
    id_width = max([len(decision.id) for decision in decisions] + [4])
    kind_width = max([len(decision.kind) for decision in decisions] + [4])
    token_width = max([len(_tokens(decision)) for decision in decisions] + [3])
    lines = [header, "", "SELECTED"]
    selected = result.selected
    if not selected:
        lines.append("  (none)")
    else:
        for number, decision in enumerate(selected, 1):
            lines.append(
                f"  {number:>2}. {_status_line(decision, id_width, kind_width, token_width)}"
            )
    lines.append("")
    lines.append("DROPPED")
    dropped = result.dropped
    if not dropped:
        lines.append("  (none)")
    else:
        for decision in dropped:
            lines.append(f"      {_status_line(decision, id_width, kind_width, token_width)}")
    lines.append("")
    lines.append("----- prompt -----")
    if result.prompt:
        lines.append(result.prompt)
    return "\n".join(lines).rstrip() + "\n"


def _tokens(decision: Decision) -> str:
    if decision.status == "cut":
        return f"{decision.tokens_kept}/{decision.tokens_original}"
    if decision.status == "drop":
        return str(decision.tokens_original)
    return str(decision.tokens_kept)


def _status_line(decision: Decision, id_width: int, kind_width: int, token_width: int) -> str:
    pin = "  pinned" if decision.pinned else ""
    kind = decision.kind.ljust(kind_width)
    ident = decision.id.ljust(id_width)
    tokens = _tokens(decision).rjust(token_width)
    if decision.status == "drop":
        reason = decision.reason
        if decision.duplicate_of:
            reason = f"{reason} of {decision.duplicate_of}"
        return (
            f"DROP  {kind}  {ident}  {tokens} tok  "
            f"value={_value(decision.value)}{pin}  {reason}"
        )
    if decision.status == "cut":
        return (
            f"CUT   {kind}  {ident}  {tokens} tok  "
            f"value={_value(decision.value)}{pin}  {decision.reason}"
        )
    return f"KEEP  {kind}  {ident}  {tokens} tok  value={_value(decision.value)}{pin}"
