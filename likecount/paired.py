"""Offline CLI. No private files are accessed by demo or audit."""

import argparse
import json
from pathlib import Path

from .dataset import load_custom, load_snapshot, synthetic
from .study import describe, evaluate, read_report

REPORTS = Path(__file__).resolve().parents[1] / "reports"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("audit", help="verify published paired statistics")
    check.add_argument("reports", type=Path, nargs="*")
    for name in ("demo", "study", "custom"):
        command = commands.add_parser(
            name,
            help={
                "demo": "fit with synthetic data, without an API or download",
                "study": "evaluate a local copy of the frozen private snapshot",
                "custom": "evaluate your own NPZ in the documented schema",
            }[name],
        )
        if name != "demo":
            command.add_argument("input", type=Path)
        command.add_argument("--discovery", action="store_true", help="old cohort group CV only")
        command.add_argument(
            "--extended", action="store_true", help="also run four other regressors"
        )
        command.add_argument("--out", type=Path, help="new JSON file; existing files are protected")
    args = parser.parse_args()
    if args.command == "audit":
        paths = args.reports or [REPORTS / "discovery.json", REPORTS / "holdout.json"]
        for path in paths:
            print(describe(read_report(path)))
        print("OK: paired tables, confidence intervals and exact tests agree.")
        return

    if args.command == "demo":
        dataset, label = synthetic(), "synthetic"
        print("DEMO: ratings, feature vectors and outcomes are simulated.")
    elif args.command == "study":
        dataset, label = load_snapshot(args.input), "frozen"
    else:
        dataset, label = load_custom(args.input), "custom"
    result = evaluate(dataset, label=label, discovery=args.discovery, extended=args.extended)
    print(describe(result))
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
