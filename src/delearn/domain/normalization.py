"""Immutable answer normalization, with code-point boundary provenance."""
from __future__ import annotations

import unicodedata
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from delearn.repro import digest


class NormalizationPolicy(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    policy_id: str = 'nfc_outer_trim_v1'
    unicode_form: Literal['NFC'] = 'NFC'
    outer_trim: Literal[True] = True
    collapse_internal_space: bool = False
    # Explicit spellings, not a blanket case-insensitive comparison.
    surface_aliases: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode='after')
    def canonical_aliases(self):
        if not self.policy_id or len(self.policy_id) > 200:
            raise ValueError('Normalization policy needs a bounded identity')
        for source, target in self.surface_aliases.items():
            if not source or not target or any(s != unicodedata.normalize('NFC', s).strip() for s in (source, target)):
                raise ValueError('Aliases must be nonempty trimmed NFC surfaces')
            if self.collapse_internal_space and any(re.sub(r'\s+', ' ', s) != s for s in (source, target)):
                raise ValueError('Aliases must follow the licensed space policy')
            if self.surface_aliases.get(target, target) != target:
                raise ValueError('Normalization aliases must be idempotent')
        return self

    @property
    def sha256(self) -> str:
        return digest(self.model_dump(mode='json'))


DEFAULT_POLICY = NormalizationPolicy()


def normalize_answer(raw: str, policy: NormalizationPolicy = DEFAULT_POLICY) -> tuple[str, list[int]]:
    """Return text and raw-boundary -> normalized-boundary map (len(raw)+1).

    A composed sequence's interior boundaries can map to the same boundary.
    Trimmed prefixes map to zero and trimmed suffixes to the final length.
    """
    nfc = unicodedata.normalize('NFC', raw)
    left = len(nfc) - len(nfc.lstrip())
    trimmed = nfc.strip()

    def collapse(text: str) -> str:
        return re.sub(r'\s+', ' ', text) if policy.collapse_internal_space else text

    base = collapse(trimmed)
    offsets = []
    for i in range(len(raw) + 1):
        boundary = len(unicodedata.normalize('NFC', raw[:i]))
        boundary = min(max(0, boundary - left), len(trimmed))
        offsets.append(min(len(base), len(collapse(trimmed[:boundary]))))
    result = policy.surface_aliases.get(base, base)
    if result != base:
        # Aliases are whole-surface licenses; preserve endpoints without inventing
        # character-level correspondence through a spelling substitution.
        offsets = [0 if n == 0 else len(result) if n == len(base) else min(n, len(result)) for n in offsets]
    return result, offsets


def check_collisions(surfaces: list[str], policy: NormalizationPolicy) -> None:
    values = [normalize_answer(s, policy)[0] for s in surfaces]
    if len(values) != len(set(values)):
        raise ValueError('Normalized surface collision')
