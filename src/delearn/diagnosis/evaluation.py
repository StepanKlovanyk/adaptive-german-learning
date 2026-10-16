"""Portable development-only diagnosis and certificate audit artifacts.

This reader takes independently declared expectations; it cannot construct gold
labels, open sealed panels or train/tune the authoritative checker.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from delearn.domain.contracts import AnswerKey, Digest, FormCell, ID, Skill, Strict, require
from delearn.diagnosis.distractors import attach_choices, build_choices, verify_certificate
from delearn.diagnosis.engine import diagnose_text
from delearn.diagnosis.resources import EnumerationCertificate, FrozenLexicon, SlotLicense
from delearn.diagnosis.rules import RuleBook
from delearn.repro import Run, digest, load_json, save_json, verify_run


class DevelopmentCase(Strict):
    case_id: ID
    key: AnswerKey
    learner_surface: str
    cells: list[FormCell]
    licenses: list[SlotLicense]
    enumeration: list[EnumerationCertificate]
    expected_outcome: Literal['correct', 'incorrect', 'ambiguous', 'unknown']
    expected_skills: list[Skill]

    def lexicon(self):
        return FrozenLexicon(self.cells, self.key.dictionary_manifest_sha256,
                             licenses=self.licenses, enumeration=self.enumeration)


class DevelopmentPanel(Strict):
    schema_version: Literal['1.0'] = '1.0'
    dataset_id: ID
    split: Literal['development']
    cases: list[DevelopmentCase]
    # One frozen production artifact for the whole panel, never a per-answer
    # corruption rule or an independently constructed gold certificate.
    rules: RuleBook | None = None

    @model_validator(mode='after')
    def case_identity(self):
        require(bool(self.cases), 'Empty development panel')
        require(len({c.case_id for c in self.cases}) == len(self.cases), 'Duplicate development case ID')
        return self


def evaluate_panel(panel: DevelopmentPanel) -> dict:
    rows = []
    by_skill = {}
    for case in panel.cases:
        result = diagnose_text(case.key, case.learner_surface, case.lexicon(), answer_id=case.case_id, rules=panel.rules)
        # Correct controls have no diagnosed failure skill. Empty labels are not
        # enough: outcome equality is required too.
        match = result.outcome == case.expected_outcome and result.certain_skills == case.expected_skills
        rows.append({'case_id': case.case_id, 'matches_expected': match, 'diagnosis': result.model_dump(mode='json')})
        skills = {c.skill for c in case.key.tested_constraints}
        for skill in sorted(skills):
            counts = by_skill.setdefault(skill, {'correct_controls': 0, 'incorrect_controls': 0, 'abstention_controls': 0, 'matched': 0, 'total': 0})
            group = 'correct_controls' if case.expected_outcome == 'correct' else 'incorrect_controls' if case.expected_outcome == 'incorrect' else 'abstention_controls'
            counts[group] += 1
            counts['total'] += 1
            counts['matched'] += int(match)
    return {'dataset_id': panel.dataset_id, 'split': panel.split, 'panel_sha256': digest(panel.model_dump(mode='json')),
            'total': len(rows), 'matched': sum(r['matches_expected'] for r in rows), 'by_skill': by_skill, 'rows': rows}


def audit_panel(panel: DevelopmentPanel) -> dict:
    rows = []
    seen = set()
    for case in panel.cases:
        # Repeated answers under the same key do not multiply choice evidence.
        identity = digest({'key': case.key.model_dump(mode='json'),
                           'cells': [c.model_dump(mode='json') for c in case.cells],
                           'licenses': [c.model_dump(mode='json') for c in case.licenses],
                           'enumeration': [c.model_dump(mode='json') for c in case.enumeration]})
        if identity in seen:
            continue
        seen.add(identity)
        lexicon = case.lexicon()
        choices = build_choices(case.key, lexicon, rules=panel.rules)
        key = attach_choices(case.key, choices)
        for tag, certificate in zip(choices.distractors, choices.certificates):
            verify_certificate(key, tag, certificate, lexicon, rules=panel.rules)
        rows.append({'key_id': key.key_id, 'format': choices.format, 'choice_count': len(choices.choices),
                     'certificates': [c.model_dump(mode='json') for c in choices.certificates]})
    return {'dataset_id': panel.dataset_id, 'panel_sha256': digest(panel.model_dump(mode='json')),
            'keys': len(rows), 'multiple_choice_keys': sum(r['format'] == 'multiple_choice' for r in rows),
            'typing_keys': sum(r['format'] == 'type_form' for r in rows),
            'certificates': sum(len(r['certificates']) for r in rows), 'rows': rows}


def run_development(run: Run, input_file: Path, dataset_id: str | None, *, audit: bool = False) -> None:
    panel = DevelopmentPanel.model_validate(load_json(input_file))
    require(dataset_id is None or dataset_id == panel.dataset_id, 'Development dataset identity mismatch')
    # Retain portable input bytes semantically, never its machine-local location.
    save_json(run.path / 'panel.json', panel.model_dump(mode='json'))
    result = audit_panel(panel) if audit else evaluate_panel(panel)
    save_json(run.path / 'diagnosis.json', {'artifact_kind': 'distractors' if audit else 'diagnosis', **result})
    run.log(f"{panel.dataset_id}: " + (f"{result['certificates']} current distractor certificates across {result['keys']} keys" if audit else f"{result['matched']}/{result['total']} handcrafted/development expectations matched"))


def verify_development(path: Path) -> dict:
    manifest = verify_run(path)
    require(manifest.experiment in {'diagnosis', 'distractors'}, 'Not a diagnosis development/audit run')
    panel = DevelopmentPanel.model_validate(load_json(path / 'panel.json'))
    saved = load_json(path / 'diagnosis.json')
    current = audit_panel(panel) if manifest.experiment == 'distractors' else evaluate_panel(panel)
    require(saved == {'artifact_kind': manifest.experiment, **current}, 'Development artifact differs from recomputation')
    return {'artifact_kind': manifest.experiment, 'verified_run': manifest.run_id,
            'panel_sha256': current['panel_sha256'], 'recomputation': 'identical',
            **({k: current[k] for k in ('total', 'matched', 'by_skill')} if manifest.experiment == 'diagnosis'
               else {k: current[k] for k in ('keys', 'multiple_choice_keys', 'typing_keys', 'certificates')})}
