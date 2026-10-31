"""Frozen HLR adapter with explicit app-to-training coordinates and calibration."""
from __future__ import annotations

import hashlib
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
        self._half_lives: OrderedDict[tuple, tuple[float, str | None]] = OrderedDict()
        # ModelState is an immutable input to this API. Hold references so object
        # identities cannot be recycled while indexed; bound retained snapshots.
        self._state_views: OrderedDict[int, tuple[ModelState, dict, dict, dict]] = OrderedDict()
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
        if model.model_id == 'hlr_history_monotone':
            from delearn.knowledge.history import check_signs
            check_signs(model.feature_names, coefficients)
        return cls(tuple(model.feature_names), tuple(float(c) for c in coefficients), encodings,
                   model_sha256=expected_sha256, calibration=calibration)

    def _validate_state(self, state: ModelState, unit_id: str) -> None:
        require(unit_id in self.encodings, 'Unit is outside the frozen model catalog')
        require(state.model_artifact_sha256 == self.artifact_sha256
                and state.feature_schema_sha256 == self.feature_schema_sha256, 'State uses another predictor artifact')

    def _view(self, state: ModelState) -> tuple[dict, dict, dict]:
        identity = id(state)
        with self._cache_lock:
            view = self._state_views.get(identity)
            if view is None:
                units = {u.unit_id: u for u in state.units}
                history = {(h.namespace, h.key): h for h in state.aggregate_history}
                estimates = {}
                self._state_views[identity] = (state, units, history, estimates)
                if len(self._state_views) > 8:
                    self._state_views.popitem(last=False)
            else:
                self._state_views.move_to_end(identity)
                _, units, history, estimates = view
        return units, history, estimates

    def unit_state(self, state: ModelState, unit_id: str):
        self._validate_state(state, unit_id)
        return self._view(state)[0].get(unit_id)

    def transition_key(self, state: ModelState, unit_id: str) -> tuple:
        """Raw complete HLR dependencies; no rounding or clock in the key."""
        self._validate_state(state, unit_id)
        units, history, _ = self._view(state)
        unit = units[unit_id]
        result = [unit.weighted_successes, unit.weighted_failures]
        encoding = self.encodings[unit_id]
        for key in [('lemma', encoding.unit.lemma_id), *(('morph', tag) for tag in encoding.tags)]:
            row = history.get(key)
            result.extend((row.successes, row.failures) if row is not None else (0., 0.))
        return tuple(result)

    def retention(self, h: float, lag_ms: int) -> float:
        return self.calibration.apply(2 ** (-lag_ms / DAY_MS / h))

    def restricted_state(self, state: ModelState, unit_ids) -> ModelState:
        """The given units with their lemma and morph aggregates; skills and cursor stay whole."""
        units, history, _ = self._view(state)
        dependencies = set()
        for unit_id in unit_ids:
            self._validate_state(state, unit_id)
            encoding = self.encodings[unit_id]
            dependencies.update([('lemma', encoding.unit.lemma_id), *(('morph', tag) for tag in encoding.tags)])
        return state.model_copy(update={'units': [units[u] for u in sorted(unit_ids)],
            'aggregate_history': [history[k] for k in sorted(dependencies) if k in history],
            'pending_feedback_answer_ids': []})

    def direct_state(self, state: ModelState, unit_id: str) -> ModelState:
        return self.restricted_state(state, (unit_id,))

    def _values(self, state: ModelState, unit_id: str) -> dict[str, float]:
        self._validate_state(state, unit_id)
        encoding = self.encodings[unit_id]
        units, history, _ = self._view(state)
        unit = units.get(unit_id)
        lemma = history.get(('lemma', encoding.unit.lemma_id))
        ls, lf = (lemma.successes, lemma.failures) if lemma is not None else (0., 0.)
        values = {'bias': 1., 'unit_success': math.sqrt(1 + (unit.weighted_successes if unit else 0.)),
                  'unit_failure': math.sqrt(1 + (unit.weighted_failures if unit else 0.)),
                  'lemma_success': math.sqrt(1 + ls), 'lemma_failure': math.sqrt(1 + lf)}
        if encoding.lexeme_key is not None:
            values['lexeme|' + encoding.lexeme_key] = 1.
        if encoding.model_lemma_id is not None:
            values['lemma_indicator|' + encoding.model_lemma_id] = 1.
        for canonical, mapped in encoding.tags.items():
            row = history.get(('morph', canonical))
            s, f = (row.successes, row.failures) if row is not None else (0., 0.)
            values['morph_history_success|' + mapped] = math.sqrt(1 + s)
            values['morph_history_failure|' + mapped] = math.sqrt(1 + f)
            values['morph_indicator|' + mapped] = 1.
        return values

    def features(self, state: ModelState, unit_id: str) -> tuple[float, ...]:
        values = self._values(state, unit_id)
        return tuple(values.get(name, 0.) for name in self.names)

    def _estimate(self, state: ModelState, unit_id: str) -> tuple[float, tuple]:
        self._validate_state(state, unit_id)
        estimates = self._view(state)[2]
        cached = estimates.get(unit_id)
        if cached is not None:
            return cached
        values = self._values(state, unit_id)
        coordinates = tuple(sorted((self._columns[name], value) for name, value in values.items()
                                   if name in self._columns and value != 0.))
        with self._cache_lock:
            cached_half = self._half_lives.get(coordinates)
            if cached_half is not None:
                self._half_lives.move_to_end(coordinates)
                h = cached_half[0]
            else:
                z = math.fsum(self.coefficients[index] * value for index, value in coordinates)
                h = 2 ** min(math.log2(H_MAX), max(math.log2(H_MIN), z))
                self._half_lives[coordinates] = (h, None)
                if len(self._half_lives) > 16384:
                    self._half_lives.popitem(last=False)
        estimates[unit_id] = (h, coordinates)
        return h, coordinates

    def half_life(self, state: ModelState, unit_id: str) -> tuple[float, str]:
        h, coordinates = self._estimate(state, unit_id)
        with self._cache_lock:
            cached = self._half_lives.get(coordinates)
            if cached is not None and cached[1] is not None:
                return h, cached[1]
        # Hash the exact same canonical dense JSON, without constructing or
        # visiting its thousands of zero coordinates in Python.
        pieces, previous = [b'['], -1
        for index, value in coordinates:
            pieces.extend((b'0.0,'*(index-previous-1), repr(value).encode('ascii'), b','))
            previous = index
        pieces.append(b'0.0,'*(len(self.names)-previous-1))
        dense = b''.join(pieces)
        feature_hash = hashlib.sha256(dense[:-1]+b']').hexdigest()
        result = (h, feature_hash)
        with self._cache_lock:
            self._half_lives[coordinates] = result
            if len(self._half_lives) > 16384:
                self._half_lives.popitem(last=False)
        return result

    def validate_query(self, state: ModelState, unit_id: str, at_ms: int):
        self._validate_state(state, unit_id)
        require(type(at_ms) is int and at_ms >= 0, 'Prediction time must be nonnegative integer milliseconds')
        unit = self.unit_state(state, unit_id)
        if unit is not None and unit.introduced:
            require(unit.last_exposure_at_ms is not None and unit.last_exposure_at_ms <= at_ms,
                    'Impossible future exposure clock')
        return unit

    def probability(self, state: ModelState, unit_id: str, at_ms: int) -> float:
        unit = self.validate_query(state, unit_id, at_ms)
        if unit is None or not unit.introduced:
            return 0.
        h, _ = self._estimate(state, unit_id)
        return self.retention(h, at_ms-unit.last_exposure_at_ms)

    def due_at_ms(self, state: ModelState, unit_id: str, target: float = .9) -> float:
        self._validate_state(state, unit_id)
        raw_target = self.calibration.inverse(target)
        require(0 < raw_target < 1, 'Calibrated threshold is numerically outside the open interval')
        unit = self.unit_state(state, unit_id)
        if unit is None or not unit.introduced:
            return math.inf
        require(unit.last_exposure_at_ms is not None, 'Introduced unit has no exposure clock')
        h, _ = self._estimate(state, unit_id)
        return unit.last_exposure_at_ms - h * math.log2(raw_target) * DAY_MS
