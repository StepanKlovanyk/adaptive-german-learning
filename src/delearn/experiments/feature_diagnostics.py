"""Training-only representation diagnostics. Never transform the fitted design."""
from __future__ import annotations

import math

import numpy as np
from scipy import sparse

from delearn.data.resolution import documented_tag_map
from delearn.knowledge.history import family_indices, identity


def _spectral(gram: np.ndarray) -> dict:
    eigenvalues = np.linalg.eigvalsh((gram + gram.T) / 2)
    largest = max(float(eigenvalues[-1]), 0.)
    tolerance = largest * len(gram) * np.finfo(np.float64).eps
    rank = int(np.sum(eigenvalues > tolerance))
    smallest = float(eigenvalues[0])
    condition = math.sqrt(largest / smallest) if rank == len(gram) and smallest > 0 else None
    return {"columns": len(gram), "numerical_rank": rank, "gram_eigenvalue_tolerance": tolerance, "minimum_gram_eigenvalue": smallest, "maximum_gram_eigenvalue": largest, "design_condition_number": condition, "status": "finite_estimate" if condition is not None else "numerically_rank_deficient", "method": "sqrt(max/min eigenvalue of raw equal-user-weighted core Gram); not a penalized Hessian"}


def feature_diagnostics(x, rows, vocabulary: dict, models: list[str]) -> dict:
    if rows["split"].unique().to_list() != ["train"] or x.shape[0] != rows.height:
        raise PermissionError("Representation diagnostics require training rows only")
    names = vocabulary["names"]
    core_indices = np.array([i for i, name in enumerate(names) if i < 5 or name.startswith("morph_history_")], dtype=np.int32)
    core = x[:, core_indices].tocsr()
    weights = rows["weight"].to_numpy()
    weights = weights / weights.sum()  # moment normalization, not a design transform
    means = np.asarray(core.T @ weights).ravel()
    weighted = core.multiply(weights[:, None]).tocsr()
    gram = (core.T @ weighted).toarray()
    covariance = gram - np.outer(means, means)  # scalar moments only; X is untouched
    variance = np.maximum(np.diag(covariance), 0.)
    variance_tolerance = 64 * np.finfo(np.float64).eps * max(1., float(np.max(np.diag(gram))))
    active = variance > variance_tolerance
    correlations = np.zeros_like(covariance)
    valid = np.flatnonzero(active)
    correlations[np.ix_(valid, valid)] = np.clip(covariance[np.ix_(valid, valid)] / np.sqrt(np.outer(variance[valid], variance[valid])), -1., 1.)
    unit_values = rows["lexeme_string"].to_list()
    distinct_units = sorted(set(unit_values))
    unit_codes = {value: i for i, value in enumerate(distinct_units)}
    codes = np.array([unit_codes[value] for value in unit_values], dtype=np.int32)
    group = sparse.csr_matrix((np.ones(rows.height), (codes, np.arange(rows.height))), shape=(len(distinct_units), rows.height))
    masses = np.bincount(codes, weights=weights, minlength=len(distinct_units))
    unit_sums = (group @ weighted).toarray()
    between = np.maximum(np.sum(unit_sums ** 2 / masses[:, None], axis=0) - means ** 2, 0.)
    csc = core.tocsc()
    histories = []
    for j, index in enumerate(core_indices):
        name = names[int(index)]
        if name not in {"lemma_success", "lemma_failure"} and not name.startswith("morph_history_"):
            continue
        a, b = csc.indptr[j:j + 2]
        positions, values = csc.indices[a:b], csc.data[a:b]
        mass = float(np.sum(weights[positions]))
        baseline = float(np.sum(weights[positions[values == 1.]]))
        var_activation = mass * (1 - mass)
        correlation = float(np.clip(means[j] * (1 - mass) / math.sqrt(variance[j] * var_activation), -1., 1.)) if variance[j] > variance_tolerance and var_activation > variance_tolerance else None
        histories.append({"feature": name, "active_user_weight": mass, "baseline_one_user_weight": baseline, "baseline_one_fraction_of_active": baseline / mass if mass else None, "correlation_with_static_activation": correlation, "between_unit_variance_fraction": float(np.clip(between[j] / variance[j], 0., 1.)) if variance[j] > variance_tolerance else None, "within_unit_variance": float(max(variance[j] - between[j], 0.)), "total_variance": float(variance[j])})
    family_reports = {}
    core_lookup = {int(index): j for j, index in enumerate(core_indices)}
    for model in models:
        if model in {"constant", "leitner"}:
            continue
        columns = family_indices(vocabulary, model)
        selected_core = [core_lookup[int(i)] for i in columns if int(i) in core_lookup]
        block = gram[np.ix_(selected_core, selected_core)]
        spectral = _spectral(block)
        pairs = []
        for a, i in enumerate(selected_core):
            for j in selected_core[a + 1:]:
                if active[i] and active[j]:
                    pairs.append({"left": names[int(core_indices[i])], "right": names[int(core_indices[j])], "correlation": float(correlations[i, j])})
        pairs.sort(key=lambda r: (-abs(r["correlation"]), r["left"], r["right"]))
        family_reports[model] = {"full_design_columns": len(columns), "core_feature_names": [names[int(core_indices[i])] for i in selected_core], "core_condition": spectral, "largest_absolute_core_correlations": pairs[:20], "full_design_condition": {"status": "not_exactly_estimated", "core_condition_lower_bound_when_finite": spectral["design_condition_number"], "scope": "A raw core-submatrix condition is only a lower bound on full-design condition, not proof of identification."}}
    # A documented static tag indicator is exactly a sum of its training lexeme
    # indicators. Verify an actual null vector, rather than label near-zero
    # floating eigenvalues as a proof of full-design rank deficiency.
    if "hlr_global_indicators" in family_reports:
        columns = family_indices(vocabulary, "hlr_global_indicators")
        local = {names[int(column)]: j for j, column in enumerate(columns)}
        indicators = sorted(name for name in local if name.startswith("morph_indicator|"))
        if indicators:
            selected = indicators[0]
            tag = selected.split("|", 1)[1]
            vector = np.zeros(len(columns))
            vector[local[selected]] = 1.
            lexical_count = 0
            tags = documented_tag_map()
            for name, j in local.items():
                if name.startswith("lexeme|"):
                    language, raw = name.removeprefix("lexeme|").split(":", 1)
                    if tag in identity(language, raw, tags).tags:
                        vector[j] = -1.
                        lexical_count += 1
            residual = float(np.max(np.abs(np.asarray(x[:, columns] @ vector))))
            if lexical_count and residual == 0:
                family_reports["hlr_global_indicators"]["full_design_condition"] = {"status": "infinite_exact_static_indicator_redundancy", "condition_number": None, "interpretation": "infinite unregularized design condition; penalty is unchanged", "witness_indicator": selected, "witness_lexical_coordinates": lexical_count, "witness_maximum_residual": residual}
    return {"scope": "all training rows; equal-user weights; no validation/test outcomes", "rows": rows.height, "users": rows["user_id"].n_unique(), "raw_units": len(distinct_units), "interpretation": "Predictive representation only, not identified causal effects. Static per-unit components and near-collinearity confound coefficient interpretation.", "design_transformed": False, "penalty_changed": False, "correlation_method": "weighted raw moments E[xx] - E[x]E[x]; no centering or reparameterization of fitted features", "condition_scope": "raw small core blocks and an exact full-design redundancy witness where available; full large-design singular values are not claimed", "history_static_components": histories, "models": family_reports, "ece_policy": "descriptive point estimate only; no percentile-bootstrap population-calibration claim"}
