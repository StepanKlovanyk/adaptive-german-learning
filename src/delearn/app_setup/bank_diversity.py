"""Deterministic collection limits over already admitted, unchanged bank entries."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from delearn.api.models import BankEntry
from delearn.domain.contracts import SKILLS, require


def _words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", text.casefold()))


def _ngrams(words: tuple[str, ...], size: int) -> set[tuple[str, ...]]:
    return {words[i:i + size] for i in range(len(words) - size + 1)}


def _identity(entry: BankEntry):
    return entry.item.item_id, entry.item.revision


def _lemma(entry: BankEntry):
    return entry.item.answer_key.tested_constraints[0].target_lemma_id


def _cells(entry: BankEntry):
    return [(topic, entry.item.target_skill) for topic in entry.exercise.topics]


def _other_passive_person(entry: BankEntry):
    morph = entry.item.answer_key.tested_constraints[0].expected_morph
    return (entry.item.target_skill == "passive_aux" and morph.person is not None and
            morph.number is not None and (morph.person, morph.number) != (3, "Sing"))


def _preference(entry: BankEntry, prefer_corpus: bool = False):
    morph = entry.item.answer_key.tested_constraints[0].expected_morph
    # Prefer scarce construction variants without relaxing any admission rule.
    return (0 if entry.item.target_skill == "perfekt_aux" and morph.auxiliary == "sein" else 1,
            0 if _other_passive_person(entry) else 1,
            0 if prefer_corpus and entry.item.source_kind == "tatoeba" else 1, _identity(entry))


@dataclass(frozen=True)
class DiversitySelection:
    entries: list[BankEntry]
    rejections: list[dict]
    counts: dict
    quotas: dict


def diversity_counts(entries: list[BankEntry]) -> dict:
    """Report observed facts, including legacy two-option exceptions."""
    skills = Counter(e.item.target_skill for e in entries)
    perfect_sein = sum(e.item.target_skill == "perfekt_aux" and
        e.item.answer_key.tested_constraints[0].expected_morph.auxiliary == "sein" for e in entries)
    passive_other = sum(_other_passive_person(e) for e in entries)
    return {
        "entries": len(entries), "lemmas": len({_lemma(e) for e in entries}),
        "by_skill": dict(sorted(skills.items())),
        "by_cell": dict(sorted(Counter(f"{topic}|{skill}" for e in entries for topic, skill in _cells(e)).items())),
        "by_lemma": dict(sorted(Counter(_lemma(e) for e in entries).items())),
        "by_field_lemma": dict(sorted(Counter(f"{topic}|{_lemma(e)}" for e in entries
                                               for topic in e.exercise.topics).items())),
        "perfect_sein": perfect_sein,
        "perfect_sein_fraction": perfect_sein / skills["perfekt_aux"] if skills["perfekt_aux"] else 0.0,
        "perfect_answer_keys": dict(sorted(Counter(e.item.answer_key.canonical_answer for e in entries
                                                    if e.item.target_skill == "perfekt_aux").items())),
        "passive_answer_keys": dict(sorted(Counter(e.item.answer_key.canonical_answer for e in entries
                                                    if e.item.target_skill == "passive_aux").items())),
        "auxiliary_finite_slots": dict(sorted(Counter(
            f"{e.item.target_skill}|{e.item.answer_key.tested_constraints[0].expected_morph.person}|"
            f"{e.item.answer_key.tested_constraints[0].expected_morph.number}"
            for e in entries if e.item.target_skill in {"perfekt_aux", "passive_aux"}).items())),
        "passive_other_person": passive_other,
        "passive_other_person_fraction": passive_other / skills["passive_aux"] if skills["passive_aux"] else 0.0,
        "two_option_multiple_choice": sum(e.exercise.format == "multiple_choice" and len(e.exercise.choices) == 2
                                           for e in entries),
    }


def select_diverse_entries(entries: list[BankEntry], *, per_lemma_cap: int = 8,
                           per_field_lemma_cap: int = 2, per_cell_cap: int = 5,
                           near_duplicate_threshold: float = 0.8,
                           expected_topics: list[str] | None = None,
                           prefer_corpus: bool = False) -> DiversitySelection:
    """Balance topic/skill cells; reject with evidence, never repair keys or prose.

    Near duplicates share a normalized masked template, at least eight consecutive
    words, or a five-word-gram Jaccard score at the supplied threshold. Caps apply
    across skills; a cell means one topic and one assessed skill.
    """
    require(per_lemma_cap > 0 and per_field_lemma_cap > 0 and per_cell_cap > 0, "Diversity caps must be positive")
    require(0 < near_duplicate_threshold <= 1, "Near-duplicate threshold must be in (0, 1]")
    require(len({_identity(e) for e in entries}) == len(entries), "Repeated bank item revision")
    accepted, rejected = [], []
    lemma_counts, field_lemma_counts, cell_counts = Counter(), Counter(), Counter()
    templates, grams_five, grams_eight = {}, {}, {}
    remaining = sorted(entries, key=lambda e: _preference(e, prefer_corpus))
    while remaining:
        # Re-evaluate counts after every decision so input order cannot favor a field.
        candidate = min(remaining, key=lambda e: (max(cell_counts[c] for c in _cells(e)), _preference(e, prefer_corpus)))
        remaining.remove(candidate)
        lemma = _lemma(candidate)
        cells = _cells(candidate)
        field_lemmas = [(topic, lemma) for topic in candidate.exercise.topics]
        evidence, reason = {}, None
        template = _words(candidate.exercise.sentence_with_marker)
        words = _words(candidate.item.answer_key.canonical_sentence)
        five, eight = _ngrams(words, 5), _ngrams(words, 8)
        if any(cell_counts[c] >= per_cell_cap for c in cells):
            reason, evidence = "cell_cap", {"cells": [f"{t}|{s}" for t, s in cells], "cap": per_cell_cap}
        elif lemma_counts[lemma] >= per_lemma_cap:
            reason, evidence = "lemma_cap", {"lemma_id": lemma, "cap": per_lemma_cap}
        elif any(field_lemma_counts[c] >= per_field_lemma_cap for c in field_lemmas):
            reason, evidence = "field_lemma_cap", {"lemma_id": lemma, "topics": candidate.exercise.topics,
                                                  "cap": per_field_lemma_cap}
        elif template in templates:
            reason, evidence = "duplicate_masked_template", {"matched_item_id": templates[template]}
        else:
            for previous in accepted:
                pid = _identity(previous)
                shared = eight & grams_eight[pid]
                union = five | grams_five[pid]
                score = len(five & grams_five[pid]) / len(union) if union else 0.0
                if shared or score >= near_duplicate_threshold:
                    reason, evidence = "near_duplicate_context", {
                        "matched_item_id": pid[0], "matched_revision": pid[1], "five_gram_jaccard": score,
                        "shared_eight_word_grams": [" ".join(g) for g in sorted(shared)],
                    }
                    break
        if reason:
            rejected.append({"item_id": candidate.item.item_id, "revision": candidate.item.revision,
                             "reason": reason, "evidence": evidence})
            continue
        accepted.append(candidate)
        lemma_counts[lemma] += 1
        field_lemma_counts.update(field_lemmas)
        cell_counts.update(cells)
        templates[template] = candidate.item.item_id
        grams_five[_identity(candidate)], grams_eight[_identity(candidate)] = five, eight
    counts = diversity_counts(accepted)
    topics = sorted(set(expected_topics if expected_topics is not None else
                        [topic for entry in entries for topic in entry.exercise.topics]))
    deficits = {f"{topic}|{skill}": per_cell_cap - cell_counts[(topic, skill)]
                for topic in topics for skill in SKILLS if cell_counts[(topic, skill)] < per_cell_cap}
    quotas = {
        "contexts_per_cell": per_cell_cap, "cell_deficits": deficits,
        "perfect_sein_minimum_fraction": 0.3,
        "perfect_sein_satisfied": counts["perfect_sein_fraction"] >= 0.3,
        "passive_other_person_minimum_fraction": 0.3,
        "passive_other_person_satisfied": counts["passive_other_person_fraction"] >= 0.3,
    }
    return DiversitySelection(accepted, rejected, counts, quotas)
