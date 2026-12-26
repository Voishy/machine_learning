"""voishy-score: run one method against the expert ratings."""

import argparse
import datetime
import subprocess
import sys
from pathlib import Path

from voishy_scoring import dataset
from voishy_scoring.checks import run_checks
from voishy_scoring.methods import METHODS, get_method
from voishy_scoring.report import write_report
from voishy_scoring.rubric import load_rubric


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    """Exit 0: rubric passed. 1: rubric failed. 2: anything else went wrong."""
    try:
        return _run(argv)
    except Exception as error:  # noqa: BLE001 - a crash must not look like a failed rubric
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


def _run(argv: list[str] | None) -> int:
    parser = argparse.ArgumentParser(prog="voishy-score")
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--baseline", choices=METHODS)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--split", choices=("train", "test"), default="train")
    parser.add_argument("--sample", type=int, help="size of the fixed sample")
    parser.add_argument("--rubric", type=Path, default=Path("rubric.json"))
    parser.add_argument("--out", type=Path, default=Path("reports/run"))
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args(argv)

    if args.split == "test":
        print("WARNING: using the TEST HALF. Only release runs may do this.", file=sys.stderr)
    rubric = load_rubric(args.rubric)
    if args.split == "test" and rubric.proposed:
        raise ValueError("rubric definitions are still proposed; approve them before a test run")
    if not args.no_download:
        dataset.download(args.data)
    utts = dataset.load_split(args.data, args.split)
    if args.sample:
        utts = dataset.fixed_sample(utts, args.sample)

    scorer = get_method(args.method, utts)
    baseline = get_method(args.baseline, utts) if args.baseline else None
    results = run_checks(scorer, utts, rubric, baseline)
    passed = all(r.passed for r in results if r.blocking)
    stamp = args.data / "archive.sha256"
    meta = {
        "method": args.method,
        "baseline": args.baseline,
        "split": args.split,
        "recordings": len(utts),
        "dataset_sha256": stamp.read_text() if stamp.is_file() else "unknown",
        "git_commit": _commit(),
        "date": datetime.datetime.now(datetime.UTC).date().isoformat(),
    }
    write_report(args.out, meta, results, passed)
    print((args.out / "report.md").read_text())
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
