"""Active-time reservations, stratified by action kind AND response format."""
from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import Field

from delearn.domain.contracts import Format, ID, NonNeg, Strict, require

ActionKind = Literal['review', 'introduction']
ACTIVE_TIME_POLICY = 'answer_and_feedback_active_excluding_interruptions_v1'


class CompletionDuration(Strict):
    action_id: ID
    action_kind: ActionKind
    format: Format
    reservation_seconds: NonNeg
    active_seconds: NonNeg
    interrupted_seconds: NonNeg = 0.
    active_time_policy: Literal['answer_and_feedback_active_excluding_interruptions_v1'] = ACTIVE_TIME_POLICY


class DurationHistory(Strict):
    completions: list[CompletionDuration] = Field(default_factory=list)

    def estimate(self, action_kind: ActionKind, format: Format) -> float:
        require(action_kind in {'review', 'introduction'} and format in {'multiple_choice', 'type_form'},
                'Unknown duration stratum')
        durations = [c.active_seconds for c in self.completions if c.action_kind == action_kind and c.format == format]
        if len(durations) < 30:
            return 60. if action_kind == 'introduction' else 20. if format == 'multiple_choice' else 35.
        return float(np.clip(np.quantile(durations[-200:], .90, method='linear'), 5., 180.))

    def add(self, completion: CompletionDuration) -> DurationHistory:
        prior = next((c for c in self.completions if c.action_id == completion.action_id), None)
        if prior is not None:
            require(prior == completion, 'Conflicting duration completion')
            return self.model_copy(deep=True)
        return DurationHistory(completions=[*self.completions, completion])
