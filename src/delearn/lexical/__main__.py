"""``python -m delearn.lexical build|report|validate``: the packaged lexical bank and its checks."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from delearn.api.models import BankBundle
from delearn.lexical.build import DEFAULT_OUTPUT, aux_report, build_bundle, report, validate_bundle, write_bundle


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m delearn.lexical", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="build the bank from the committed inventory and lexical facts; never overwrites")
    build.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    commands.add_parser("report", help="tasks per shape, exclusions per reason, units per kind, auxiliary checks")
    check = commands.add_parser("validate", help="re-check the packaged bank against a fresh build")
    check.add_argument("--bank", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    bundle, built = build_bundle()
    if args.command == "build":
        write_bundle(bundle, args.output)
    if args.command in ("build", "report"):
        print(report(bundle, built))
        print(aux_report(built))
    else:
        packaged = args.bank.read_text(encoding="utf-8")
        validate_bundle(BankBundle.model_validate_json(packaged))
        if packaged != bundle.model_dump_json(indent=2) + "\n":
            print(f"{args.bank} differs from a fresh build", file=sys.stderr)
            return 1
        print(f"{len(bundle.entries)} tasks valid and identical to a fresh build")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
