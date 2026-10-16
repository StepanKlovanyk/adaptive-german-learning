"""Build a local, app-readable exercise bank from reviewed curriculum seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def add_bank_parser(
    app_subparsers: argparse._SubParsersAction,
) -> argparse.ArgumentParser:
    """Register ``dlab app build-bank`` without changing shared CLI dispatch."""
    parser = app_subparsers.add_parser(
        "build-bank", help="build and validate a local exercise bank"
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="private local JSON copied from configs/app-bank.example.json",
    )
    parser.add_argument(
        "--mode",
        choices=("off", "live", "record", "replay_only"),
        default="off",
    )
    parser.add_argument("--cache", type=Path)
    parser.set_defaults(handler=build_from_args)
    return parser


def build_from_args(args: argparse.Namespace) -> dict:
    """CLI boundary; the result is printed only after all local writes finish."""
    result = build_bank(args.config, mode=args.mode, cache=args.cache)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return result


def build_bank(
    config_path: Path, *, mode: str = "off", cache: Path | None = None
) -> dict:
    """Build the bank and return its local coverage/cost report.

    Implementation lives in focused ``bank_*`` helpers so the app CLI can import
    this module independently of model setup.
    """
    from delearn.app_setup.bank_build import execute_build

    return execute_build(config_path, mode=mode, cache=cache)
