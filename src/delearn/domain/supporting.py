"""Supporting durable records and the text-only compatible endpoint boundary."""
from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import Field, model_validator

from delearn.domain.contracts import (Count, Digest, Finite, ID, Millis, NonNeg, Prob, Strict, require)


class Presentation(Strict):
    id: ID
    item_id: ID
    revision: Annotated[int, Field(ge=1)]
    learner_id: Literal['local_user'] = 'local_user'
    presented_at_ms: Millis
    status: Literal['open', 'answered', 'expired', 'invalidated']
    scheduler_decision_id: ID
    model_revision: Count
    expires_at_ms: Millis | None
    accepted_answer_id: ID | None = None
    closed_at_ms: Millis | None = None

    @model_validator(mode='after')
    def lifecycle(self):
        require(str(UUID(self.id)) == self.id, 'Presentation must use a canonical UUID')
        require((self.status == 'answered') == (self.accepted_answer_id is not None), 'Only answered presentations have an accepted answer')
        require((self.status == 'open') == (self.closed_at_ms is None), 'Closed status requires a closing clock')
        require(self.closed_at_ms is None or self.closed_at_ms >= self.presented_at_ms, 'Closing clock predates presentation')
        require(self.expires_at_ms is None or self.expires_at_ms > self.presented_at_ms, 'Expiry predates presentation')
        return self


class SchedulerDecision(Strict):
    id: ID
    session_id: ID
    state_revision: Count
    candidate_item_ids: list[ID]
    chosen_item_id: ID | None
    retention_target: Annotated[float, Field(gt=0, lt=1, allow_inf_nan=False)]
    horizon_at_ms: Millis
    remaining_seconds: NonNeg
    estimated_cost_seconds: NonNeg
    predicted_gain: Finite
    priority_score: Finite
    new_time_remaining: NonNeg
    backlog_seconds: NonNeg
    constraint_reasons: list[ID]
    predictor_artifact_sha256: Digest
    seed: Count
    # Set by planners after the first one; absent from the serialization when unset, so its decisions keep their ids.
    policy_version: ID | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode='after')
    def chosen_candidate(self):
        require(self.chosen_item_id is None or self.chosen_item_id in self.candidate_item_ids, 'Chosen item is not a candidate')
        return self


class Job(Strict):
    id: ID
    kind: Literal['generate', 'validate', 'review', 'explain']
    payload_hash: Digest
    status: Literal['queued', 'leased', 'completed', 'failed', 'cancelled']
    attempts: Count
    lease_owner: ID | None
    lease_until_ms: Millis | None
    next_attempt_at_ms: Millis | None
    result_ref: ID | None
    last_error: str | None
    reserved_budget_usd: NonNeg | None

    @model_validator(mode='after')
    def lease(self):
        require((self.lease_owner is not None) == (self.lease_until_ms is not None), 'Lease needs owner and expiry')
        require((self.status == 'leased') == (self.lease_owner is not None), 'Only leased jobs have a lease')
        return self


class ModelArtifact(Strict):
    id: ID
    model_kind: ID
    coefficients_file: ID
    coefficients_hash: Digest
    feature_vocab_hash: Digest
    training_split_hash: Digest
    training_config_hash: Digest
    data_manifest_hash: Digest
    optimizer_status: ID
    selected_on_validation: bool
    parameter_origin: Literal['prior', 'fitted']
    created_at: Millis


class AuditFinding(Strict):
    finding_id: ID
    severity: Literal['info', 'warning', 'blocking']
    check_id: ID
    count: Count
    example_record_ids: list[ID]
    evidence_hash: Digest
    resolution: str | None
    approved_by: ID | None
    approved_at: Millis | None


class TextMessage(Strict):
    role: Literal['system', 'developer', 'user', 'assistant']
    content: str


class TextRequest(Strict):
    model: ID
    messages: Annotated[list[TextMessage], Field(min_length=1)]
    max_tokens: Annotated[int, Field(gt=0)] | None = None
    top_p: Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)] | None = None
    temperature: Annotated[float, Field(ge=0, le=2, allow_inf_nan=False)] | None = None
    stream: bool = False

    @model_validator(mode='after')
    def instruction_prefix(self):
        conversation_started = False
        for message in self.messages:
            if message.role in {'system', 'developer'}:
                require(not conversation_started, 'Instruction messages must be a leading prefix')
            else:
                conversation_started = True
        require(conversation_started, 'Conversation text is required')
        return self


class BudgetReservation(Strict):
    reservation_id: ID
    logical_request_id: ID
    maximum_usd: NonNeg
    created_at_ms: Millis
    status: Literal['reserved', 'settled', 'released']
    accrued_usd: NonNeg | None

    @model_validator(mode='after')
    def settlement(self):
        require((self.status == 'settled') == (self.accrued_usd is not None), 'Only settled reservations carry accrued cost')
        return self


class SplitRef(Strict):
    experiment: Literal['e1', 'e2', 'e3', 'e4']
    split: Literal['train', 'validation', 'development', 'test', 'simulation']
    manifest_sha256: Digest
    policy_version: ID
    seed: Count
