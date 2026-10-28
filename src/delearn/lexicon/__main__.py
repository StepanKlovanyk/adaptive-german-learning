"""Command line: build, validate and report the lexical inventory."""
from __future__ import annotations

import argparse
from pathlib import Path

from delearn.lexicon.build import (
    DEFAULT_CACHE, DEFAULT_OUTPUT, bank_lemmas, build_inventory, load_curation, packaged_bundles, report,
    validate_inventory, write_inventory,
)
from delearn.lexicon.models import Inventory


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Fetch Wiktionary extracts into the cache and write the inventory")
    build.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    build.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    for name in ("validate", "report"):
        sub = commands.add_parser(name)
        sub.add_argument("--inventory", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    bank = bank_lemmas(packaged_bundles())
    if args.command == "build":
        if args.output.exists():
            parser.error(f"{args.output} already exists; choose a fresh --output")
        inventory = build_inventory(load_curation(), bank, args.cache)
        validate_inventory(inventory, bank)
        write_inventory(inventory, args.output)
        print(f"Built {len(inventory.senses)} senses for {len(inventory.lemmas)} lemmas")
        return
    inventory = Inventory.model_validate_json(args.inventory.read_text(encoding="utf-8"))
    if args.command == "validate":
        validate_inventory(inventory, bank)
        print(f"Valid: {len(inventory.senses)} senses for {len(inventory.lemmas)} lemmas")
    else:
        print(report(inventory))


if __name__ == "__main__":
    main()
