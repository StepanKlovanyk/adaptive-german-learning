"""Strict normalized results; gold is an evaluator-only, later join."""
from __future__ import annotations

from typing import Literal
from pydantic import Field, model_validator
from delearn.domain.contracts import Strict, Skill, SKILLS, require
from delearn.evaluation_data.records import ModelInput, Label

OUTCOMES = ('correct', 'incorrect', 'ambiguous', 'unknown', 'invalid_output')
BROAD = ('article_case', 'verb_form', 'auxiliary')
GROUP = {'noun_gender': 'article_case', 'prep_case': 'article_case',
         'perfekt_aux': 'auxiliary', 'passive_aux': 'auxiliary',
         'partizip_ii': 'verb_form', 'praeteritum_strong': 'verb_form', 'praesens_form': 'verb_form'}


class BaselineOutput(Strict):
    outcome: Literal['correct', 'incorrect', 'ambiguous', 'unknown']
    violated_skills: list[Skill]
    task_compatibility: Literal['compatible', 'incompatible', 'undetermined']
    grammaticality: Literal['valid', 'invalid', 'undetermined']
    reason: str = Field(max_length=240)

    @model_validator(mode='after')
    def compatible(self):
        require(not self.violated_skills or self.outcome == 'incorrect', 'Nonnegative output cannot carry violations')
        require(self.outcome != 'incorrect' or bool(self.violated_skills), 'Negative diagnosis requires certified skills')
        require(self.outcome != 'correct' or self.task_compatibility == 'compatible', 'Correct must be compatible')
        require(self.outcome != 'incorrect' or self.task_compatibility == 'incompatible', 'Incorrect must be incompatible')
        require(self.outcome not in {'unknown', 'ambiguous'} or self.task_compatibility == 'undetermined', 'Abstention cannot certify compatibility')
        return self


class Prediction(Strict):
    example_id: str
    method: str
    outcome: Literal['correct', 'incorrect', 'ambiguous', 'unknown', 'invalid_output']
    labels: list[Skill] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    parse_status: str = 'valid'
    terminal_reason: str | None = None
    raw_output_ref: str | None = None
    call_id: str | None = None
    latency_ms: float = Field(default=0, ge=0, allow_inf_nan=False)
    actual_model: str | None = None

    @model_validator(mode='after')
    def consistent(self):
        require(not self.labels or self.outcome == 'incorrect', 'Labels require incorrect status')
        require(self.outcome != 'incorrect' or bool(self.labels), 'Negative needs certified labels')
        require(self.outcome != 'invalid_output' or bool(self.terminal_reason), 'Terminal failure needs a reason')
        return self


class Gold(Strict):
    example_id: str
    cluster: str
    dataset: Literal['synthetic', 'merlin']
    outcome: Literal['correct', 'incorrect', 'ambiguous', 'unknown']
    labels: list[str]
    variant: str
    task_validity: Literal['valid', 'invalid', 'unknown']
    grammaticality: Literal['valid', 'invalid', 'unknown']
    grammar_strength: str
    focus_skill: Skill | None = None
    # These annotations must be supplied independently, never inferred from skills.
    feature_violations: dict[str, bool] = Field(default_factory=dict)
    article_group: Literal['gender', 'case', 'ambiguous'] | None = None
    nonexistent_form: bool = False

    @model_validator(mode='after')
    def supported_gold(self):
        require(set(self.labels)<=set(BROAD if self.dataset=='merlin' else SKILLS),'Unsupported gold class')
        require((self.outcome=='incorrect')==bool(self.labels),'Only certified incorrect gold carries nonempty skill labels')
        return self

    @classmethod
    def from_label(cls, label: Label):
        return cls(example_id=label.example_id, cluster=label.source_cluster_id,
                   dataset='merlin' if label.source_dataset == 'merlin' else 'synthetic',
                   outcome=label.gold_outcome,
                   labels=([label.merlin_broad_group] if label.gold_outcome == 'incorrect' and label.merlin_broad_group else list(label.gold_skills)),
                   variant=label.variant, task_validity=label.task_validity,
                   grammaticality=label.grammaticality, grammar_strength=label.grammar_label_strength,
                   focus_skill=label.rule_or_annotation_id.split(':')[0] if label.source_dataset!='merlin' and label.rule_or_annotation_id.split(':')[0] in SKILLS else None)


class Stage(Strict):
    example_id: str
    mode: Literal['normal', 'shadow']
    stage: Literal['preflight', 'analyzer', 'languagetool', 'judge']
    arrived: bool
    executed: bool
    verdict: Literal['pass', 'fail', 'abstain', 'error', 'not_run']
    task_verdict: Literal['pass', 'fail', 'abstain', 'error', 'not_run']
    grammar_verdict: Literal['pass', 'fail', 'abstain', 'error', 'not_run']
    reason: list[str]
    latency_ms: float = Field(ge=0, allow_inf_nan=False)
    call_id: str | None = None
    evidence: dict = Field(default_factory=dict)

    @model_validator(mode='after')
    def execution(self):
        require((self.verdict == 'not_run') == (not self.arrived), 'not_run is absence of arrival, not a linguistic verdict')
        require(not self.executed or self.arrived, 'Execution requires arrival')
        require(self.executed or self.verdict in {'error','not_run'}, 'Missing execution is error or not_run, never inferred pass/fail')
        require(self.arrived or self.task_verdict == self.grammar_verdict == 'not_run', 'Unarrived axes must be not_run')
        return self


def terminal(example_id, method, reason):
    return Prediction(example_id=example_id, method=method, outcome='invalid_output', parse_status='invalid', terminal_reason=reason)


def retain_attempted(ids, predictions, method):
    """Complete the frozen panel, rejecting duplicates/extraneous IDs."""
    require(len(set(ids)) == len(ids), 'Duplicate requested IDs')
    found = {}
    for prediction in predictions:
        require(prediction.method == method and prediction.example_id in ids, 'Unexpected method or ID')
        require(prediction.example_id not in found, 'Duplicate prediction')
        found[prediction.example_id] = prediction
    return [found.get(i, terminal(i, method, 'missing_planned_result')) for i in ids]


def baseline_input(item: ModelInput):
    return {'sentence_with_gap': item.canonical_sentence[:item.key_span.start] + '{gap}' + item.canonical_sentence[item.key_span.end:],
            'learner_answer': item.candidate_surface, 'accepted_answers': accepted_answers(item),
            'target_lemma': item.lemma_id.split(':', 2)[2],
            'expected_form_facts': item.expected_form.model_dump(mode='json'),
            'required_construction': item.required_construction,
            'fixed_argument_facts': safe_facts(item)}


def accepted_answers(item):
    import json
    supplied=[f.value for f in item.fixed_context_facts if f.name=='accepted_key_surfaces']
    answers=json.loads(supplied[0]) if supplied else [item.key_surface]
    require(isinstance(answers,list) and all(isinstance(a,str) and a for a in answers) and item.key_surface in answers,
            'Invalid supplied joint accepted-answer list')
    return sorted(set(answers))


def safe_facts(item):
    # Drop builder bookkeeping and focus labels. The same grammatical task facts
    # remain available to every method; no corruption or annotation identifiers.
    allowed = {'subject', 'subject_number', 'subject_person', 'subject_case',
               'perfect_auxiliary', 'preposition', 'governed_case', 'noun_number',
               'requested_form', 'requested_voice', 'anti_state_reading'}
    return {f.name: f.value for f in item.fixed_context_facts if f.name in allowed}
