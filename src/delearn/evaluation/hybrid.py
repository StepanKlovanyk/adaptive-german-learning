"""Secondary dictionary-first analysis of authenticated, frozen E2 predictions."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess

import polars as pl

from delearn.domain.contracts import require
from delearn.repro import digest, sha256
from .false_positives import _bootstrap_interval
from .io import verify_artifacts
from .metrics import diagnosis_bootstrap, diagnosis_metrics, interval
from .panels import CONFIRMATORY_SKILLS
from .records import Gold, Prediction

SCOPES = ('full', 'llm_common', 'six_skill_llm_common', 'six_skill_scope')
BASELINES = ('dictionary', 'spacy')


def dictionary_decisive(prediction: Prediction) -> bool:
    """Use precisely the scorer's decisive-output semantics, including parsing."""
    return prediction.outcome in {'correct', 'incorrect'} and prediction.parse_status == 'valid'


def _load_rows(path):
    frame = pl.read_parquet(path / 'scored.parquet', columns=['example_id', 'method', 'gold', 'prediction'])
    require(frame.height > 0, 'Saved scored rows are empty')
    gold, by_method = {}, defaultdict(dict)
    for row in frame.iter_rows(named=True):
        g = Gold.model_validate_json(row['gold'])
        p = Prediction.model_validate_json(row['prediction'])
        require(g.example_id == p.example_id == row['example_id'], 'Saved row ID mismatch')
        require(p.method == row['method'] and bool(p.method), 'Saved prediction method mismatch')
        require(bool(g.example_id) and bool(g.cluster) and bool(p.parse_status), 'Empty saved row identity or status')
        require(g.example_id not in by_method[p.method], 'Duplicate method/example rows')
        require(g.example_id not in gold or gold[g.example_id] == g, 'Gold differs across methods')
        gold[g.example_id] = g
        by_method[p.method][p.example_id] = p
    require(len({g.dataset for g in gold.values()}) == 1, 'Saved rows mix synthetic and MERLIN datasets')
    require(all(by_method.get(m) for m in BASELINES), 'Saved dictionary and spacy rows required')
    return gold, by_method


def _scope_ids(gold, by_method, scope):
    # Identical to runner.summarize_e2: focus annotations first, otherwise the
    # unique corrupted label within the original cluster; controls stay outside
    # six-skill scopes. This is not a performance-based selection.
    cluster_labels = defaultdict(set)
    for g in gold.values():
        if g.variant == 'corrupted':
            cluster_labels[g.cluster].update(g.labels)
    cluster_focus = {c: next(iter(labels)) for c, labels in cluster_labels.items() if len(labels) == 1}
    ids = set(by_method['dictionary'])
    if scope == 'full':
        require(ids == set(by_method['spacy']), 'Full dictionary/spacy ID sets differ')
    if scope in {'llm_common', 'six_skill_llm_common'}:
        ids = set(by_method.get('llm', {}))
        require(bool(ids), 'Common scope requires saved LLM rows; use six_skill_scope for offline development')
    if scope.startswith('six_skill'):
        ids = {i for i in ids if gold[i].dataset == 'merlin' or
               (gold[i].variant in {'clean', 'corrupted'} and
                (gold[i].focus_skill or cluster_focus.get(gold[i].cluster)) in CONFIRMATORY_SKILLS)}
    require(bool(ids), 'Scope selects no saved rows')
    for method in BASELINES:
        require(ids <= set(by_method[method]), f'Method {method!r} is missing requested scope rows')
    return sorted(ids)


def _check_baselines(saved, points, bootstrap):
    """Fail closed on any exact point/interval discrepancy, not rounded parity."""
    checks = 0
    for method in BASELINES:
        for name, value in points[method].items():
            require(name in saved['methods'][method] and value == saved['methods'][method][name],
                    f'Published baseline mismatch: {method}.{name}')
            checks += 1
        require(bootstrap['methods'][method] == saved['bootstrap']['methods'][method],
                f'Published baseline bootstrap mismatch: {method}')
        checks += len(bootstrap['methods'][method])
    return {'checks': checks, 'mismatches': 0, 'comparison': 'exact_saved_point_metrics_and_bootstrap_intervals'}


def summarize(path: Path, scope: str = 'full', draws: int = 5000, seed: int = 424242) -> dict:
    """No inference, fitting, thresholds or variants; source runs remain read only.

    Non-decisive includes dictionary unknown/ambiguous and technical invalid
    outputs. The complete selected prediction is retained, including a fallback
    spaCy abstention/failure. No missing source rows are synthesized.
    """
    require(scope in SCOPES, 'Unsupported saved-row scope')
    require(isinstance(draws, int) and not isinstance(draws, bool) and draws > 0, 'Positive bootstrap draws required')
    require(isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0, 'Nonnegative bootstrap seed required')
    path = Path(path)
    manifest = verify_artifacts(path)
    require(manifest.get('status') == 'completed' and manifest.get('experiment') == 'e2',
            'Completed saved E2 artifacts required')
    saved_metrics = json.loads((path / 'metrics.json').read_text(encoding='utf8'))
    require(scope in saved_metrics, 'Scope has no published saved metric panel')
    saved = saved_metrics[scope]
    require(saved['bootstrap']['draws'] == draws and saved['bootstrap']['seed'] == seed,
            'Bootstrap settings must match published metrics')
    gold_by_id, by_method = _load_rows(path)
    ids = _scope_ids(gold_by_id, by_method, scope)
    # The runner records scope membership in original gold order in its paired
    # rows. Check that receipt too when present, not merely aggregate equality.
    selected = set(ids)
    original_ids = [i for i in gold_by_id if i in selected]
    for contrast in saved['bootstrap'].get('contrasts', []):
        if 'panel_sha256' in contrast:
            require(contrast['panel_sha256'] == digest(original_ids), 'Published scope ID hash differs')
    gold = [gold_by_id[i] for i in ids]
    fixed = CONFIRMATORY_SKILLS if scope.startswith('six_skill') and gold[0].dataset == 'synthetic' else None
    require(saved['fixed_classes'] == (list(fixed) if fixed is not None else None), 'Published fixed classes differ')
    methods = {m: [by_method[m][i] for i in ids] for m in BASELINES}
    routing = []
    reasons = Counter()
    hybrid = []
    for i, dictionary, spacy in zip(ids, methods['dictionary'], methods['spacy']):
        selected_method = 'dictionary' if dictionary_decisive(dictionary) else 'spacy'
        selected = dictionary if selected_method == 'dictionary' else spacy
        prediction = selected.model_copy(update={'method': 'hybrid'})
        hybrid.append(prediction)
        if selected_method == 'spacy':
            reasons['invalid_parse_status' if dictionary.parse_status != 'valid' else dictionary.outcome] += 1
        routing.append({'example_id': i, 'selected_method': selected_method,
                        'dictionary_outcome': dictionary.outcome, 'dictionary_parse_status': dictionary.parse_status,
                        'dictionary_terminal_reason': dictionary.terminal_reason,
                        'prediction': prediction.model_dump(mode='json')})
    methods['hybrid'] = hybrid
    points = {m: diagnosis_metrics(gold, rows, m, fixed_classes=fixed) for m, rows in methods.items()}
    report, distributions, weights = diagnosis_bootstrap(gold, methods, draws=draws, seed=seed, fixed_classes=fixed)
    reproduction = _check_baselines(saved, points, report)
    clusters = sorted({g.cluster for g in gold})
    for method, rows in methods.items():
        clean = [{'gold': g.model_dump(mode='json'), 'prediction': p.model_dump(mode='json')}
                 for g, p in zip(gold, rows)]
        denominator = sum(g.outcome == 'correct' for g in gold)
        numerator = sum(g.outcome == 'correct' and p.outcome == 'incorrect' for g, p in zip(gold, rows))
        points[method]['bootstrap_95'] = report['methods'][method]
        points[method]['clean_false_positives'] = {
            'numerator': numerator, 'denominator': denominator,
            'rate': numerator / denominator if denominator else None,
            'bootstrap_95': _bootstrap_interval(clean, weights, clusters, draws),
        }
    contrasts = []
    for metric in ('macro_f1', 'exact_accuracy'):
        a, b = points['hybrid'][metric], points['spacy'][metric]
        contrasts.append({'method_a': 'hybrid', 'method_b': 'spacy', 'metric': metric,
                          'difference': (a if metric == 'macro_f1' else a['value']) -
                                        (b if metric == 'macro_f1' else b['value']),
                          'ci95': interval(distributions['hybrid'][metric] - distributions['spacy'][metric]),
                          'classification': 'secondary_not_part_of_confirmatory_family'})
    # Authenticate again before returning; never publish a mixed input snapshot.
    require(verify_artifacts(path) == manifest, 'Source manifest changed during analysis')
    return {
        'metadata': {
            'classification': 'secondary_not_part_of_confirmatory_family',
            'rule': 'dictionary if outcome is correct/incorrect and parse_status valid; otherwise spacy',
            'scope': scope, 'dataset': gold[0].dataset, 'attempted': len(ids), 'clusters': len(clusters),
            'fixed_classes': list(points['hybrid']['classes']), 'selected_ids_sha256': digest(ids),
            'draws': draws, 'seed': seed, 'bootstrap_unit': report['unit'],
            'source': {'producing_commit': manifest.get('code_commit'), 'split': manifest.get('split'),
                       'artifact_index_sha256': sha256(path / 'artifact_index.json'),
                       'scored_parquet_sha256': sha256(path / 'scored.parquet'),
                       'metrics_sha256': sha256(path / 'metrics.json')},
            'analysis_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'analysis_source_sha256': sha256(Path(__file__)),
            'metric_source_sha256': sha256(Path(diagnosis_metrics.__code__.co_filename)),
            'limitations': [
                'Secondary, not part of the confirmatory family; no confirmatory claim or family adjustment.',
                'Conditional approximate original-cluster percentile intervals; not population safety guarantees.',
                'Absent fixed classes have zero F1; all attempted rows remain in exact and coverage denominators.',
                'Dictionary technical failures are non-decisive and fall back; spaCy failures/abstentions are retained.',
                'Clean FP denominator is all gold-correct rows. Any undefined bootstrap draw suppresses its interval.',
                'Observed zero false positives and a [0,0] interval do not certify absence of risk.',
            ],
        },
        'baseline_reproduction': reproduction,
        'methods': points,
        'contrasts': contrasts,
        'routing': {'dictionary_used': len(ids) - sum(reasons.values()), 'spacy_fallback': sum(reasons.values()),
                    'fallback_by_reason': dict(sorted(reasons.items())), 'rows': routing},
    }
