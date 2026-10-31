"""Export the packaged work bank, optionally joined with a trusted general bank and the packaged translation and lexical banks."""

from __future__ import annotations

import argparse
from importlib.resources import files
from pathlib import Path

from delearn.api.models import BankBundle
from delearn.app_setup.model import catalog
from delearn.domain.contracts import require


def combine_bundles(*bundles: BankBundle) -> BankBundle:
    """Validate without rewriting content, keys, certificates or revisions."""
    entries = [entry for bundle in bundles for entry in bundle.entries]
    identities = [(entry.item.item_id, entry.item.revision) for entry in entries]
    require(len(set(identities)) == len(identities), "Duplicate bank item revision")
    result = BankBundle(entries=entries)
    # The model catalog checks each material and rejects conflicting unit facts.
    catalog(result, [])
    return result


def export_bundle(output: Path, *, general: Path | None = None, translation: bool = False, lexical: bool = False) -> BankBundle:
    require(not output.exists(), "Refusing to overwrite bank output")
    work = BankBundle.model_validate_json(
        files("delearn").joinpath("data/work-bank.json").read_text(encoding="utf-8")
    )
    bundles = [work]
    if general is not None:
        bundles.insert(0, BankBundle.model_validate_json(general.read_text(encoding="utf-8")))
    if translation:
        bundles.append(BankBundle.model_validate_json(
            files("delearn").joinpath("data/translation-bank.json").read_text(encoding="utf-8")
        ))
    if lexical:
        bundles.append(BankBundle.model_validate_json(
            files("delearn").joinpath("data/lexical-bank.json").read_text(encoding="utf-8")
        ))
    result = combine_bundles(*bundles)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(result.model_dump_json(indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--general", type=Path, help="Optional trusted external general BankBundle")
    parser.add_argument("--translation", action="store_true",
                        help="Add the packaged translation tasks (meaning units need a new predictor setup and a new learner database)")
    parser.add_argument("--lexical", action="store_true",
                        help="Add the packaged lexical tasks, two-slot ones included (they share meaning units with --translation; a new predictor setup and a new learner database are needed)")
    args = parser.parse_args()
    result = export_bundle(args.output, general=args.general, translation=args.translation, lexical=args.lexical)
    print(f"Exported {len(result.entries)} validated entries")


if __name__ == "__main__":
    main()
