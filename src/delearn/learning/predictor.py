"""Frozen HLR adapter with explicit app-to-training coordinates and calibration."""
from __future__ import annotations

import math
from collections import OrderedDict
from pathlib import Path
from threading import RLock
from typing import Annotated, Literal, Protocol

import numpy as np
from pydantic import Field, model_validator
from scipy.special import expit, logit

from delearn.domain.contracts import Digest, ID, ModelState, Strict, UnitRef, require
from delearn.knowledge.artifacts import ModelArtifact
from delearn.knowledge.hlr import H_MIN, H_MAX
from delearn.knowledge.pfa import DAY_MS
from delearn.repro import digest, sha256


class Calibration(Strict):
    kind: Literal['identity', 'power', 'logit_temperature'] = 'identity'
    parameter: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 1.

    @model_validator(mode='after')
    def identity_parameter(self):
        require(self.kind != 'identity' or self.parameter == 1., 'Identity has no adjustable parameter')
        return self

    def apply(self, p: float) -> float:
        require(math.isfinite(p) and 0 <= p <= 1, 'Invalid raw probability')
        if p in (0., 1.) or self.kind == 'identity':
            return p
        return p ** self.parameter if self.kind == 'power' else float(expit(logit(p) / self.parameter))

    def inverse(self, p: float) -> float:
        require(math.isfinite(p) and 0 < p < 1, 'Retention target must be interior')
        if self.kind == 'power':
            return p ** (1 / self.parameter)
        if self.kind == 'logit_temperature':
            return float(expit(logit(p) * self.parameter))
        return p


class UnitEncoding(Strict):
    unit: UnitRef
    lexeme_key: ID | None = None
    model_lemma_id: ID | None = None
    # Canonical assessed-history tag -> documented training tag. No inferred tags.
    tags: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode='after')
    def unambiguous_tags(self):
        require(len(set(self.tags.values())) == len(self.tags), 'Multiple history keys map to one coordinate')
        require(all(k and v for k, v in self.tags.items()), 'Empty tag mapping')
        return self


class RecallPredictor(Protocol):
    artifact_sha256: str
    feature_schema_sha256: str
    encodings: dict[str, UnitEncoding]

    def half_life(self, state: ModelState, unit_id: str) -> tuple[float, str]: ...
    def probability(self, state: ModelState, unit_id: str, at_ms: int) -> float: ...
    def due_at_ms(self, state: ModelState, unit_id: str, target: float = .9) -> float: ...


class FrozenHLR:
    def __init__(self, feature_names: tuple[str, ...], coefficients: tuple[float, ...],
                 encodings: list[UnitEncoding], *, model_sha256: str,
                 calibration: Calibration = Calibration()):
        require(len(feature_names) == len(coefficients) and len(set(feature_names)) == len(feature_names),
                'Feature and coefficient inventory differs')
        require(feature_names[:3] == ('bias', 'unit_success', 'unit_failure')
                and all(math.isfinite(c) for c in coefficients), 'Invalid HLR coefficients')
        require(len(encodings) == len({e.unit.unit_id for e in encodings}) and bool(encodings), 'Invalid unit catalog')
        # Validate external pin even when constructing an adapter directly.
        from pydantic import TypeAdapter
        TypeAdapter(Digest).validate_python(model_sha256)
        self.names, self.coefficients, self.calibration = feature_names, coefficients, calibration
        self._columns = {name: i for i, name in enumerate(feature_names)}
        self._cache_lock = RLock()
        # Cache by the actual immutable numeric feature vector, not state revision
        # or wall time. Equivalent cloned counterfactual states share a half-life.
        # A bounded cache avoids retaining learner checkpoints or event histories.
        self._half_lives: OrderedDict[tuple, tuple[float, str]] = OrderedDict()
        # ModelState is an immutable input to this API. Hold references so object
        # identities cannot be recycled while indexed; bound retained snapshots.
        self._state_views: OrderedDict[int, tuple[ModelState, dict, dict]] = OrderedDict()
        self.encodings = {e.unit.unit_id: e.model_copy(deep=True) for e in encodings}
        mapping = [e.model_dump(mode='json') for e in sorted(encodings, key=lambda e: e.unit.unit_id)]
        self.feature_schema_sha256 = digest({'names': feature_names, 'mapping': mapping, 'history': 'app_assessed_v1'})
        self.artifact_sha256 = digest({'model': model_sha256, 'coefficients': coefficients,
                                     'schema': self.feature_schema_sha256, 'calibration': calibration.model_dump()})

    @classmethod
    def load(cls, directory: Path, encodings: list[UnitEncoding], *, expected_sha256: str,
             calibration: Calibration = Calibration()) -> FrozenHLR:
        require(sha256(directory / 'model.json') == expected_sha256, 'Frozen model artifact changed')
        model = ModelArtifact.model_validate_json((directory / 'model.json').read_text(encoding='utf-8'))
        require(model.model_kind == 'modern_hlr' and model.selected_on_validation and model.optimizer.accepted,
                'Predictor requires a frozen accepted HLR artifact')
        require(sha256(directory / model.coefficients_file) == model.coefficients_sha256, 'Coefficient hash mismatch')
        require(sha256(directory / model.feature_indices_file) == model.feature_indices_sha256, 'Feature-index hash mismatch')
        coefficients = np.load(directory / model.coefficients_file, allow_pickle=False)
        indices = np.load(directory / model.feature_indices_file, allow_pickle=False)
        require(coefficients.dtype == np.float64 and coefficients.shape == (len(model.feature_names),)
                and indices.shape == coefficients.shape and np.issubdtype(indices.dtype, np.integer)
                and (indices >= 0).all() and len(set(indices.tolist())) == len(indices), 'Invalid parameter arrays')
        return cls(tuple(model.feature_names), tuple(float(c) for c in coefficients), encodings,
                   model_sha256=expected_sha256, calibration=calibration)

    def _validate_state(self, state: ModelState, unit_id: str) -> None:
        require(unit_id in self.encodings, 'Unit is outside the frozen model catalog')
        require(state.model_artifact_sha256 == self.artifact_sha256
                and state.feature_schema_sha256 == self.feature_schema_sha256, 'State uses another predictor artifact')

    def _values(self, state: ModelState, unit_id: str) -> dict[str, float]:
        self._validate_state(state, unit_id)
        encoding = self.encodings[unit_id]
        identity = id(state)
        with self._cache_lock:
            view = self._state_views.get(identity)
            if view is None:
                units = {u.unit_id: u for u in state.units}
                history = {(h.namespace, h.key): (h.successes, h.failures) for h in state.aggregate_history}
                self._state_views[identity] = (state, units, history)
                if len(self._state_views) > 8:
                    self._state_views.popitem(last=False)
            else:
                self._state_views.move_to_end(identity)
                _, units, history = view
        unit = units.get(unit_id)
        ls, lf = history.get(('lemma', encoding.unit.lemma_id), (0., 0.))
        values = {'bias': 1., 'unit_success': math.sqrt(1 + (unit.weighted_successes if unit else 0.)),
                  'unit_failure': math.sqrt(1 + (unit.weighted_failures if unit else 0.)),
                  'lemma_success': math.sqrt(1 + ls), 'lemma_failure': math.sqrt(1 + lf)}
        if encoding.lexeme_key is not None:
            values['lexeme|' + encoding.lexeme_key] = 1.
        if encoding.model_lemma_id is not None:
            values['lemma_indicator|' + encoding.model_lemma_id] = 1.
        for canonical, mapped in encoding.tags.items():
            s, f = history.get(('morph', canonical), (0., 0.))
            values['morph_history_success|' + mapped] = math.sqrt(1 + s)
            values['morph_history_failure|' + mapped] = math.sqrt(1 + f)
            values['morph_indicator|' + mapped] = 1.
        return values

    def features(self, state: ModelState, unit_id: str) -> tuple[float, ...]:
        values = self._values(state, unit_id)
        return tuple(values.get(name, 0.) for name in self.names)

    def half_life(self, state: ModelState, unit_id: str) -> tuple[float, str]:
        values = self._values(state, unit_id)
        coordinates = tuple(sorted((self._columns[name], value) for name, value in values.items()
                                   if name in self._columns and value != 0.))
        with self._cache_lock:
            cached = self._half_lives.get(coordinates)
            if cached is not None:
                self._half_lives.move_to_end(coordinates)
                return cached
        z = math.fsum(self.coefficients[index] * value for index, value in coordinates)
        result = (2 ** min(math.log2(H_MAX), max(math.log2(H_MIN), z)),
                  digest(tuple(values.get(name, 0.) for name in self.names)))
        with self._cache_lock:
            self._half_lives[coordinates] = result
            if len(self._half_lives) > 16384:
                self._half_lives.popitem(last=False)
        return result

    def probability(self, state: ModelState, unit_id: str, at_ms: int) -> float:
        self._validate_state(state, unit_id)
        require(type(at_ms) is int and at_ms >= 0, 'Prediction time must be nonnegative integer milliseconds')
        unit = next((u for u in state.units if u.unit_id == unit_id), None)
        if unit is None or not unit.introduced:
            return 0.
        require(unit.last_exposure_at_ms is not None and unit.last_exposure_at_ms <= at_ms,
                'Impossible future exposure clock')
        h, _ = self.half_life(state, unit_id)
        return self.calibration.apply(2 ** (-(at_ms - unit.last_exposure_at_ms) / DAY_MS / h))

    def due_at_ms(self, state: ModelState, unit_id: str, target: float = .9) -> float:
        self._validate_state(state, unit_id)
        raw_target = self.calibration.inverse(target)
        require(0 < raw_target < 1, 'Calibrated threshold is numerically outside the open interval')
        unit = next((u for u in state.units if u.unit_id == unit_id), None)
        if unit is None or not unit.introduced:
            return math.inf
        require(unit.last_exposure_at_ms is not None, 'Introduced unit has no exposure clock')
        h, _ = self.half_life(state, unit_id)
        return unit.last_exposure_at_ms - h * math.log2(raw_target) * DAY_MS
