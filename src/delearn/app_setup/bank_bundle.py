"""Export the packaged work bank, optionally joined with a trusted general bank and the packaged translation and lexical banks."""

from __future__ import annotations

import argparse
import hashlib
import json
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


def packaged_balanced(data=None) -> BankBundle:
    """The balanced bank of the data folder (the packaged one by default), refused unless its text matches the digest its
    provenance records (line ends normalized)."""
    data = data or files("delearn").joinpath("data")
    raw = data.joinpath("balanced-bank.json").read_bytes().replace(b"\r\n", b"\n")
    recorded = json.loads(data.joinpath("balanced-bank.provenance.json").read_text(encoding="utf-8"))["bank_sha256"]
    actual = hashlib.sha256(raw).hexdigest()
    require(actual == recorded, "The balanced bank differs from the text its provenance records")
    return BankBundle.model_validate_json(raw.decode("utf-8"))


def admit_balanced(entries) -> None:
    """Every output entry of the balanced profile must be ready to serve with no database record, and a newly authored one
    must have been accepted by a judge of the openai family (a different family from its author)."""
    from delearn.trust.families import family_of
    from delearn.trust.permission import item_judges
    from delearn.trust.standing import Standing, packaged_llm_authors
    standing = Standing({}, {}, {})
    not_ready = [e.item.item_id for e in entries if standing.permission(e.item) != "ready"]
    require(not not_ready, f"Entries without ready serving permission: {not_ready[:5]} ({len(not_ready)} in all)")
    provenance = json.loads(files("delearn").joinpath("data/balanced-bank.provenance.json").read_text(encoding="utf-8"))
    new = set(provenance["authors"])
    wrong = [e.item.item_id for e in entries if e.item.item_id in new
             and not any(family_of(j) == "openai" for j in item_judges(e.item))]
    require(not wrong, f"Newly authored entries without an openai-family judge: {wrong[:5]} ({len(wrong)} in all)")
    require(new <= {e.item.item_id for e in entries} and new <= set(packaged_llm_authors()), "The authors record names entries the output lacks")


def export_bundle(output: Path, *, general: Path | None = None, translation: bool = False, lexical: bool = False,
                  balanced: bool = False) -> BankBundle:
    require(not output.exists(), "Refusing to overwrite bank output")
    require(not balanced or (translation and lexical and general is None),
            "The balanced bank replaces the work and general banks and is exported with the translation and lexical banks")
    packaged = lambda name: BankBundle.model_validate_json(files("delearn").joinpath(f"data/{name}.json").read_text(encoding="utf-8"))
    bundles = [packaged_balanced()] if balanced else [packaged("work-bank")]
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
    if balanced:
        bundles.append(packaged("lexical-extra-bank"))
    result = combine_bundles(*bundles)
    if balanced:
        # The quotas gate the balanced files and this profile only; an old build is never held to them.
        from delearn.app_setup.bank_balance import gate
        from delearn.trust.standing import packaged_llm_authors
        gate(result.entries, models=packaged_llm_authors())
        admit_balanced(result.entries)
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
    parser.add_argument("--balanced", action="store_true",
                        help="Use the balanced grammar bank instead of the work bank, with the extra lexical tasks; needs --translation and --lexical, "
                             "and the quota rules must hold (a new predictor setup and a new learner database are needed)")
    args = parser.parse_args()
    result = export_bundle(args.output, general=args.general, translation=args.translation, lexical=args.lexical, balanced=args.balanced)
    print(f"Exported {len(result.entries)} validated entries")


if __name__ == "__main__":
    main()
