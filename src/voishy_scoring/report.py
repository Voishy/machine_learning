"""Writes the run result as Markdown and JSON."""

import json
from dataclasses import asdict
from pathlib import Path

from voishy_scoring.checks import CheckResult

ASR_NOTE = (
    "The 2023 app used the phone's speech-to-text service. Here an open speech-to-text "
    "model takes its place, and only one transcript is matched (the app joined all "
    "alternatives), so the 2023 result is approximate. The dataset text is all capitals, so it "
    "is changed to sentence case first. Names inside a sentence lose their capital, and "
    "punctuation still counts against a word, as in 2023."
)


def _value(value: float | None) -> str:
    return "not measured" if value is None else f"{value:.3f}"


def write_report(out: Path, meta: dict, results: list[CheckResult], passed: bool) -> None:
    out.mkdir(parents=True, exist_ok=True)
    checks = [asdict(r) for r in results]
    payload = {**meta, "passed": passed, "checks": checks}
    (out / "report.json").write_text(json.dumps(payload, indent=2))
    lines = [f"# Scoring test: {'PASS' if passed else 'FAIL'}", ""]
    lines += [f"- {key}: {value}" for key, value in meta.items()]
    lines += ["", "| # | Check | Value | Mark | Result | Note |", "|---|---|---|---|---|---|"]
    lines += [
        f"| {r.id} | {r.name} | {_value(r.value)} | {r.mark} | "
        f"{'pass' if r.passed else 'fail'}{'' if r.blocking else ' (not blocking)'} | {r.note} |"
        for r in results
    ]
    if "matching_2023" in (meta.get("method"), meta.get("baseline")):
        lines += ["", ASR_NOTE]
    (out / "report.md").write_text("\n".join(lines) + "\n")
