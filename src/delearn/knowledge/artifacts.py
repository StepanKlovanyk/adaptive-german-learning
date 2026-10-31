"""Strict, portable fitted-parameter records (coefficients live in ignored runs)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator

from delearn.repro import Digest


class SaturationMass(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    rows: int = Field(ge=0)
    fraction: float = Field(ge=0, le=1, allow_inf_nan=False)
    user_weight: float = Field(ge=0, le=1.000000000001, allow_inf_nan=False)


class TrainingSaturation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    probability_lower: SaturationMass
    probability_upper: SaturationMass
    half_life_lower: SaturationMass
    half_life_upper: SaturationMass
    zero_lag: SaturationMass


class SolverStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    success: bool
    status: int
    message: str
    iterations: int = Field(ge=0, le=5000)
    function_evaluations: int = Field(ge=0)
    objective: float = Field(allow_inf_nan=False)
    data_loss: float = Field(allow_inf_nan=False)
    regularization_penalty: float = Field(ge=0, allow_inf_nan=False)
    gradient_l2: float = Field(ge=0, allow_inf_nan=False)
    projected_gradient_inf: float = Field(ge=0, allow_inf_nan=False)
    options: dict[str, int | float]
    coefficient_bounds: list[int]
    initialization: str
    initial_intercept: float = Field(allow_inf_nan=False)
    initial_objective: float = Field(allow_inf_nan=False)
    loss: Literal["log_loss", "squared"]
    saturation: TrainingSaturation


class StartStatus(SolverStatus):
    initialization: Literal["zero", "training_positive_median_lag", "training_intercept_search"]
    coefficients: list[float]


class OptimizerStatus(SolverStatus):
    initialization: Literal["deterministic multistart"]
    accepted: bool
    acceptance_reasons: list[str]
    acceptance_controls_sha256: Digest
    training_reference_objective: float = Field(allow_inf_nan=False)
    selected_start: Literal["zero", "training_positive_median_lag", "training_intercept_search"]
    start_selection: str
    starts: list[StartStatus] = Field(min_length=3, max_length=3)
    total_iterations: int = Field(ge=0, le=15000)
    total_function_evaluations: int = Field(ge=0)

    @model_validator(mode="after")
    def starts_are_complete(self):
        if [s.initialization for s in self.starts] != ["zero", "training_positive_median_lag", "training_intercept_search"]:
            raise ValueError("Missing or reordered deterministic starts")
        if self.total_iterations != sum(s.iterations for s in self.starts) or self.total_function_evaluations != sum(s.function_evaluations for s in self.starts):
            raise ValueError("Recorded multistart budget differs")
        return self


class BaselineStatus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    success: Literal[True]
    status: Literal["analytic", "not_fitted"]
    iterations: Literal[0]
    parameter: float | None


class ModelArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    schema_version: Literal["1.0"]
    id: str
    model_kind: Literal["constant", "leitner", "modern_hlr"]
    model_id: Literal["constant", "leitner", "hlr_counts", "hlr_lex", "hlr_lemma_history", "hlr_morph_history", "hlr_history", "hlr_history_monotone", "hlr_global_indicators", "hlr_lex_squared", "hlr_history_squared"]
    coefficients_file: Literal["coefficients.npy"]
    coefficients_sha256: Digest
    coefficient_count: int = Field(ge=0)
    feature_indices_file: Literal["feature_indices.npy"]
    feature_indices_sha256: Digest
    feature_names: list[str]
    feature_vocab_sha256: Digest
    split_sha256: Digest
    training_rows_sha256: Digest
    training_config_sha256: Digest
    data_manifest_sha256: Digest
    regularization: float | None
    fitting_loss: Literal["log_loss", "squared"]
    optimizer: OptimizerStatus | BaselineStatus
    selected_on_validation: bool
    parameter_origin: Literal["analytic_training_mean", "fixed_registered_proxy", "original_training_users_only"]
    created_at: AwareDatetime

    @model_validator(mode="after")
    def parameter_semantics(self):
        if len(self.feature_names) != len(set(self.feature_names)):
            raise ValueError("Duplicate feature coordinates")
        if self.model_kind == "modern_hlr":
            if not self.model_id.startswith("hlr_") or self.coefficient_count != len(self.feature_names) or self.feature_names[:3] != ["bias", "unit_success", "unit_failure"] or not isinstance(self.optimizer, OptimizerStatus):
                raise ValueError("HLR parameters do not match their fixed feature schema")
            if self.regularization not in (1e-6, 1e-4, .01, 1.):
                raise ValueError("Unregistered regularization")
        else:
            if self.model_id != self.model_kind or self.feature_names or self.coefficient_count != (1 if self.model_kind == "constant" else 0) or self.regularization is not None or not isinstance(self.optimizer, BaselineStatus):
                raise ValueError("Analytic/fixed baseline cannot acquire tuned parameters")
        if self.fitting_loss != ("squared" if self.model_id.endswith("_squared") else "log_loss"):
            raise ValueError("Model has the wrong registered fitting loss")
        return self
