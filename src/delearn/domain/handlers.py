"""The callables behind the handler names of the kind registry, and the check that every name resolves.

A slot kind names its key validator, distractor certifier, diagnosis and credit rule; this module owns the
name tables. ``check_support`` runs for every registered registry at import, so a kind that names a missing
handler fails when the program starts, never when a learner reaches the kind.

Uniform signatures (``material`` is the private resource bundle of the item):
  validate_key(key, material)                       fail closed on a key that differs from its resources
  certify(key, tag, certificate, material)          verify one distractor certificate
  diagnose(key, answer, material, exercise)         the diagnosis of an answer
  accept(key, answer, diagnosis, material)          the answer-level acceptance, or None
  credit(answer, diagnosis, key, exercise)          the evidence atoms of the answer
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from delearn.acceptance import accept_answer
from delearn.diagnosis import diagnose as diagnose_paradigm
from delearn.diagnosis import validate_key as validate_dictionary_key
from delearn.diagnosis.distractors import verify_certificate
from delearn.domain.contracts import LEXICAL_FEATURES, AnswerKey, require
from delearn.domain.evidence import credit as credit_assessed_features
from delearn.domain.kinds import LATEST, REGISTRIES, Registry
from delearn.lexical import check as lexical
from delearn.translation import check as translation


def _diagnose_paradigm(key, answer, material, exercise):
    return diagnose_paradigm(key, answer, material.lexicon(), exercise=exercise, rules=material.rules,
                             certificates={c.choice_id: c for c in material.certificates})


def _verify_choice_certificate(key, tag, certificate, material):
    verify_certificate(key, tag, certificate, material.lexicon(), rules=material.rules)


def _credit_unit_recall(answer, diagnosis, key, exercise):
    """The unit atom alone. A meaning or lexical key may assess sub-choice features, which a plain answer does not separate."""
    allowed = {"licensed_form", *LEXICAL_FEATURES}
    require(all(set(c.assessed_feature_names) <= allowed for c in key.tested_constraints),
            "Unit-recall credit assesses no grammatical feature")
    return [atom for atom in credit_assessed_features(answer, diagnosis, key, exercise) if atom.skill is None]


@dataclass(frozen=True)
class Diagnoser:
    diagnose: Callable
    accept: Callable


KEY_VALIDATORS = {
    "dictionary_cells": lambda key, material: validate_dictionary_key(key, material.lexicon()),
    "translation_pair": translation.validate_key,
    "lexical_fact": lexical.validate_key,
}
CERTIFIERS = {"choice_certificate": _verify_choice_certificate, "lexical_option": lexical.certify}
DIAGNOSERS = {
    "paradigm_sets": Diagnoser(_diagnose_paradigm, lambda key, answer, diagnosis, material:
                               accept_answer(key, answer, diagnosis, material.lexicon())),
    "translation": Diagnoser(translation.diagnose, translation.accept),
    "lexical": Diagnoser(lexical.diagnose, lexical.accept),
}
CREDITS = {"assessed_features": credit_assessed_features, "unit_recall": _credit_unit_recall}


@dataclass(frozen=True)
class Handlers:
    validate_key: Callable
    certify: Callable | None  # None: the kind is typing only
    diagnose: Callable
    accept: Callable
    credit: Callable


def check_support(registry: Registry) -> None:
    """Every slot kind maps all four handlers, or fails naming the kind and the mapping."""
    for kind in registry.slot_kinds:
        for table, name in ((KEY_VALIDATORS, kind.key_validator), (DIAGNOSERS, kind.diagnosis), (CREDITS, kind.credit)):
            require(name in table, f"Slot kind {kind.kind!r} of {registry.registry_id} names an unknown handler {name!r}")
        require(kind.certifier is None or kind.certifier in CERTIFIERS,
                f"Slot kind {kind.kind!r} of {registry.registry_id} names an unknown certifier {kind.certifier!r}")


for _registry in REGISTRIES.values():
    check_support(_registry)


@cache
def handlers(kind: str) -> Handlers:
    """The handlers of a slot kind of the latest registry, which holds every kind of the earlier ones unchanged."""
    slot = LATEST.slot(kind)
    diagnoser = DIAGNOSERS[slot.diagnosis]
    return Handlers(KEY_VALIDATORS[slot.key_validator], CERTIFIERS.get(slot.certifier), diagnoser.diagnose,
                    diagnoser.accept, CREDITS[slot.credit])


def handlers_for(key: AnswerKey) -> Handlers:
    """The handlers of the slot kind of a one-slot key (its first tested constraint)."""
    return handlers(key.tested_constraints[0].skill)
