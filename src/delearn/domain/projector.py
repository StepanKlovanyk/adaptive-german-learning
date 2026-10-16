"""Ownership boundary: storage commits state; knowledge owns its mathematics."""
from typing import Protocol
from delearn.domain.contracts import LearningEvent, ModelState


class ModelProjector(Protocol):
    policy_version: str
    model_artifact_sha256: str
    feature_schema_sha256: str

    def project(self, previous: ModelState | None, event: LearningEvent,
                evidence_prefix: list[LearningEvent]) -> ModelState:
        """Pure, bounded local computation; voiding must rebuild from the prefix.

        Never perform network calls, analyzer work or financial retries here.
        The artifact and policy identifiers are immutable for a store instance.
        """
        ...
