"""Install authenticated frozen HLR bytes and a reproducible application catalog."""

from __future__ import annotations

import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np

from delearn.api.models import BankBundle, PredictorConfig
from delearn.domain.contracts import is_rule_cell, require
from delearn.learning.dose import load_dose_shares
from delearn.knowledge.artifacts import ModelArtifact
from delearn.knowledge.history import sign_bounds
from delearn.learning.predictor import Calibration, FrozenHLR, UnitEncoding
from delearn.repro import digest, save_json, sha256

DEFAULT_TEMPERATURE = 2.5030548448775112
# Exact semantic correspondences in the vendored lexeme reference and sourced
# tag revision. Unmapped/compound tense, mood and auxiliary values stay absent.
TAG_VALUES = {
    "gender": {"Masc": "gender:m", "Fem": "gender:f", "Neut": "gender:nt"},
    "case": {
        "Nom": "case:nom",
        "Acc": "case:acc",
        "Dat": "case:dat",
        "Gen": "case:gen",
    },
    "number": {"Sing": "number:sg", "Plur": "number:pl"},
    "person": {1: "person:p1", 2: "person:p2", 3: "person:p3"},
    "verb_form": {"Part": "tense:pp", "Inf": "tense:inf"},
}


def catalog(bundle: BankBundle, names: list[str]) -> list[UnitEncoding]:
    """No guessed training lexeme: unseen lexical coordinates are explicitly zero."""
    units, assessments = {}, {}
    supported = {
        n.removeprefix("morph_history_success|")
        for n in names
        if n.startswith("morph_history_success|")
    }
    for entry in bundle.entries:
        entry.material.validate_for(entry.item, entry.exercise)
        slots = entry.composite.task.slots if entry.composite is not None else []
        for unit in [*entry.item.answer_key.target_units, *(s.unit for s in slots)]:
            prior = units.setdefault(unit.unit_id, unit)
            require(prior == unit, "Conflicting unit definitions in bank")
            tags = assessments.setdefault(unit.unit_id, {})
            for constraint in entry.item.answer_key.tested_constraints:
                if constraint.target_lemma_id != unit.lemma_id and not is_rule_cell(unit):
                    continue
                for field in constraint.assessed_feature_names:
                    value = getattr(constraint.expected_morph, field, None)
                    mapped = TAG_VALUES.get(field, {}).get(value)
                    # A unit is a fixed morphological slot, not a union of contexts.
                    if mapped in supported and getattr(unit.form, field, None) == value:
                        tags[f"{field}:{value}"] = mapped
    require(bool(units), "Model setup requires a nonempty validated bank")
    return [
        UnitEncoding(unit=units[key], tags=assessments[key]) for key in sorted(units)
    ]


def setup_model(
    model_directory: Path,
    calibrators: Path,
    bank: Path,
    output: Path,
    *,
    encodings_file: Path | None = None,
    stacked: bool = False,
    dose_shares_file: Path | None = None,
) -> dict:
    """Copy (never refit) a selected model and validation-only map, fail closed.

    A stacked setup writes credit policy v2 and the second learning-state policy for every event of its database;
    the original setup keeps writing what it always wrote.
    A stacked setup may declare dose shares (a data file): the planner then splits its introductions by family; without
    them the setup plans as before and its predictor file has the same bytes.
    """
    require(
        not output.exists(), "Refusing to overwrite model setup; choose a new directory"
    )
    model = ModelArtifact.model_validate_json(
        (model_directory / "model.json").read_text(encoding="utf-8")
    )
    monotone = model.model_id == "hlr_history_monotone"
    require(
        monotone or model.model_id == "hlr_history",
        "Default setup requires frozen hlr_history or the monotone variant",
    )
    source_hashes = {
        name: sha256(model_directory / name)
        for name in ("model.json", "coefficients.npy", "feature_indices.npy")
    }
    map_hash, bank_hash = sha256(calibrators), sha256(bank)
    raw = json.loads(calibrators.read_text(encoding="utf-8"))
    fits = [
        f
        for f in raw["fits"]
        if f["model"] == model.model_id and f["method"] == "temperature"
    ]
    require(
        len(fits) == 1, "Expected exactly one all-validation history temperature map"
    )
    fit = fits[0]
    temperature, parameter = fit["temperature"], fit["parameter"]
    if monotone:
        # No frozen default exists for this model: the map must be the one fitted with it.
        coefficients = np.load(model_directory / "coefficients.npy", allow_pickle=False)
        bounds = sign_bounds(model.feature_names)
        require(
            fit.get("model_sha256") == source_hashes["model.json"]
            and fit.get("training_users", 0) > 0
            and fit.get("training_rows", 0) > 0
            and type(temperature) in (int, float)
            and math.isfinite(temperature)
            and type(parameter) in (int, float)
            and math.isfinite(parameter)
            and parameter > 0
            and fit["optimizer_success"] is True
            and math.isclose(1 / parameter, temperature, rel_tol=1e-14),
            "Map does not belong to this monotone model",
        )
        require(
            coefficients.shape == (len(bounds),)
            and bool(np.all((coefficients >= bounds[:, 0]) & (coefficients <= bounds[:, 1]))),
            "Monotone model coefficients violate their sign bounds",
        )
    else:
        require(
            fit.get("training_users") == 1438 and fit.get("training_rows") == 141861,
            "Map must record the complete frozen validation panel, not a fold or test fit",
        )
        require(
            type(temperature) in (int, float)
            and math.isfinite(temperature)
            and type(parameter) in (int, float)
            and math.isfinite(parameter)
            and parameter > 0
            and math.isclose(temperature, DEFAULT_TEMPERATURE, rel_tol=0, abs_tol=1e-15)
            and fit["optimizer_success"] is True
            and math.isclose(1 / parameter, temperature, rel_tol=1e-14),
            "Map does not match the frozen engineering default",
        )
    applied = temperature if monotone else DEFAULT_TEMPERATURE
    bundle = BankBundle.model_validate_json(bank.read_text(encoding="utf-8"))
    encodings = catalog(bundle, model.feature_names)
    if encodings_file is not None:
        encodings = [
            UnitEncoding.model_validate_json(json.dumps(v))
            for v in json.loads(encodings_file.read_text(encoding="utf-8"))
        ]
        expected = {
            u.unit.unit_id: u.unit for u in catalog(bundle, model.feature_names)
        }
        require(
            len(encodings) == len(expected)
            and {e.unit.unit_id: e.unit for e in encodings} == expected,
            "Reviewed encodings must cover the exact bank unit catalog",
        )
    # The original artifact uses a shorter decimal spelling. It and the
    # documented product literal parse to the same float64 value. Authenticate
    # the original bytes and record the source and configured values.
    calibration = Calibration(kind="logit_temperature", parameter=applied)
    predictor = FrozenHLR.load(
        model_directory,
        encodings,
        expected_sha256=source_hashes["model.json"],
        calibration=calibration,
    )
    require(dose_shares_file is None or stacked, "Dose shares belong to a stacked setup")
    dose = None if dose_shares_file is None else load_dose_shares(dose_shares_file)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".model-setup-", dir=output.parent))
    try:
        for name in source_hashes:
            shutil.copyfile(model_directory / name, temporary / name)
        shutil.copyfile(calibrators, temporary / "all_validation_calibrators.json")
        require(
            all(
                sha256(temporary / n) == h and sha256(model_directory / n) == h
                for n, h in source_hashes.items()
            )
            and sha256(calibrators) == map_hash
            and sha256(temporary / "all_validation_calibrators.json") == map_hash
            and sha256(bank) == bank_hash,
            "Setup inputs changed during copy",
        )
        config = PredictorConfig(
            model_directory=output.resolve().as_posix(),
            model_id=model.model_id,
            model_sha256=source_hashes["model.json"],
            encodings=encodings,
            calibration=calibration,
            learning_policy="learning_state_v2" if stacked else "learning_state_v1",
            dose_shares=dose,
        )
        save_json(temporary / "predictor.json", config.model_dump(mode="json"))
        result = {
            "model_id": model.model_id,
            "model_files": source_hashes,
            "calibrators_sha256": map_hash,
            "bank_sha256": bank_hash,
            "temperature": applied,
            "artifact_temperature": temperature,
            "units": len(encodings),
            "encodings_sha256": digest([e.model_dump(mode="json") for e in encodings]),
            "predictor_artifact_sha256": predictor.artifact_sha256,
            "feature_schema_sha256": predictor.feature_schema_sha256,
            "encoding_policy": "reviewed"
            if encodings_file
            else "assessed_exact_tags_no_lexeme_guess_v1",
            "reviewed_encodings_sha256": sha256(encodings_file)
            if encodings_file
            else None,
            "interpretation": "Exploratory sign-bounded model and its validation temperature; not independently evaluated app calibration or learning efficacy."
            if monotone
            else "Engineering default; not independently evaluated app calibration or learning efficacy.",
        }
        if stacked:
            result["learning_policy"] = config.learning_policy
        if dose is not None:
            result["dose_shares_sha256"] = sha256(dose_shares_file)
        save_json(temporary / "setup.json", result)
        temporary.rename(output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return result
