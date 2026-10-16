"""Stable JSON Schema exports, including supporting record families."""
from pathlib import Path

from delearn.domain.contracts import (Exercise, AnswerKey, LearnerAnswer, Diagnosis, LearningEvent,
                                      ModelState, TaskBankItem, LLMCallRecord)
from delearn.domain.replay import EvidenceCheckpoint
from delearn.domain.supporting import (Presentation, SchedulerDecision, Job, ModelArtifact, AuditFinding,
                                       TextRequest, BudgetReservation, SplitRef)
from delearn.repro import ResourceManifest, RunManifest, save_json

REQUIRED = (Exercise, AnswerKey, LearnerAnswer, Diagnosis, LearningEvent, ModelState, TaskBankItem, LLMCallRecord)
SUPPORTING = (Presentation, SchedulerDecision, Job, ResourceManifest, ModelArtifact, RunManifest,
              AuditFinding, TextRequest, BudgetReservation, SplitRef, EvidenceCheckpoint)


def schema_for(model) -> dict:
    return {'$schema': 'https://json-schema.org/draft/2020-12/schema', **model.model_json_schema()}


def export(out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for model in REQUIRED + SUPPORTING:
        name = model.__name__ + '.schema.json'
        save_json(out / name, schema_for(model))
        names.append(name)
    return names


def inspect_public_schema(schema: dict) -> set[str]:
    """Follow only reachable local references; fail closed on remote references."""
    properties = set()
    visited = set()

    def walk(node):
        if isinstance(node, dict):
            if '$ref' in node:
                ref = node['$ref']
                if not ref.startswith('#/$defs/'):
                    raise ValueError('Unexpected external public-schema reference')
                if ref not in visited:
                    visited.add(ref)
                    walk(schema['$defs'][ref.split('/')[-1]])
            if node.get('type') == 'object':
                if node.get('additionalProperties') is not False:
                    raise ValueError('Public schema permits arbitrary properties')
                properties.update(node.get('properties', {}))
            for key, value in node.items():
                if key != '$defs':
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(schema)
    allowed = {'schema_version', 'exercise_id', 'revision', 'presentation_id', 'format',
               'sentence_with_marker', 'instruction_code', 'target_lemma', 'choices',
               'topics', 'attribution', 'estimated_seconds', 'expires_at_ms', 'choice_id', 'text'}
    if properties != allowed:
        raise ValueError(f'Public schema properties changed: {properties ^ allowed}')
    return properties
