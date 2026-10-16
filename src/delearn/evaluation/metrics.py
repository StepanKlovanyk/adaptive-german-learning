"""All-attempted metrics and shared cluster resampling, including sparse ratios."""
from __future__ import annotations

from collections import Counter
import numpy as np
from scipy.stats import beta
from delearn.domain.contracts import SKILLS, require
from .records import BROAD, GROUP, OUTCOMES, retain_attempted


def ratio(a, b, reason='zero_denominator'):
    return {'value': a / b if b else None, 'numerator': int(a), 'denominator': int(b), 'reason': None if b else reason}


def classes(gold):
    require(bool(gold) and len({g.dataset for g in gold}) == 1, 'Never pool datasets')
    return BROAD if gold[0].dataset == 'merlin' else SKILLS


def predicted_labels(prediction, dataset):
    return {GROUP[k] for k in prediction.labels} if dataset == 'merlin' else set(prediction.labels)


def diagnosis_metrics(gold, predictions, method, *, fixed_classes=None):
    predictions = retain_attempted([g.example_id for g in gold], predictions, method)
    fixed = tuple(fixed_classes) if fixed_classes is not None else classes(gold)
    require(bool(fixed) and set(fixed)<=set(classes(gold)), 'Invalid fixed metric classes')
    count = {c: Counter(tp=0, fp=0, fn=0, tn=0) for c in fixed}
    confusion = {c: {p: 0 for p in OUTCOMES} for c in OUTCOMES}
    joint = Counter()
    exact = outcome = decisive = selective = invalid = explained = incompatible = 0
    nonexist = nonexist_accepted = 0
    controls = Counter(n=0, exact=0, outcome=0)
    feature = {}
    article = {c: Counter(n=0, distinguished=0, abstained=0, misclassified=0) for c in ('gender', 'case', 'ambiguous')}
    for g, p in zip(gold, predictions):
        y, yhat = set(g.labels), predicted_labels(p, g.dataset)
        ok = p.outcome == g.outcome and y == yhat
        dec = p.outcome in {'correct', 'incorrect'} and p.parse_status == 'valid'
        exact += ok; outcome += p.outcome == g.outcome
        decisive += dec; selective += dec and ok; invalid += p.outcome == 'invalid_output'
        confusion[g.outcome][p.outcome] += 1
        joint[(g.outcome + ':' + '+'.join(sorted(y)), p.outcome + ':' + '+'.join(sorted(yhat)))] += 1
        for c in fixed:
            count[c]['tp' if c in y and c in yhat else 'fn' if c in y else 'fp' if c in yhat else 'tn'] += 1
        if g.outcome == 'incorrect':
            incompatible += 1; explained += p.outcome == 'correct'
            if g.nonexistent_form:
                nonexist += 1; nonexist_accepted += p.outcome == 'correct'
        if g.variant not in {'clean', 'corrupted'}:
            controls.update(n=1, exact=int(ok), outcome=int(p.outcome == g.outcome))
        for name, value in g.feature_violations.items():
            counts = feature.setdefault(name, Counter(tp=0, fp=0, tn=0, fn=0))
            asserted = name in p.features
            # Abstention is unsuccessful for either certified feature truth.
            counts['tp' if value and asserted else 'fn' if value else 'tn' if dec and not asserted else 'fp'] += 1
        if g.article_group:
            a = article[g.article_group]; a['n'] += 1
            correct = p.outcome in {'unknown', 'ambiguous'} if g.article_group == 'ambiguous' else p.outcome == 'incorrect' and yhat == ({'noun_gender'} if g.article_group == 'gender' else {'prep_case'})
            a['distinguished'] += correct
            a['abstained'] += not dec
            a['misclassified'] += not correct and dec
    per_class = {}
    for c, v in count.items():
        tp, fp, fn = v['tp'], v['fp'], v['fn']
        denom = 2 * tp + fp + fn
        per_class[c] = {**v, 'support': tp + fn, 'predicted': tp + fp,
                        'precision': ratio(tp, tp + fp), 'recall': ratio(tp, tp + fn),
                        'f1': 2 * tp / denom if denom else 0., 'no_support': not denom}
    for name, v in feature.items():
        tpr = ratio(v['tp'], v['tp'] + v['fn']); tnr = ratio(v['tn'], v['tn'] + v['fp'])
        dict.update(v, accuracy=ratio(v['tp'] + v['tn'], sum(v.values())), tpr=tpr, tnr=tnr,
                 balanced_accuracy=(tpr['value'] + tnr['value']) / 2 if tpr['value'] is not None and tnr['value'] is not None else None,
                 balanced_accuracy_reason=None if tpr['value'] is not None and tnr['value'] is not None else 'missing_positive_or_negative_support')
    return {'attempted': len(gold), 'clusters': len({g.cluster for g in gold}), 'classes': per_class,
            'macro_f1': sum(v['f1'] for v in per_class.values()) / len(per_class),
            'exact_accuracy': ratio(exact, len(gold)), 'outcome_accuracy': ratio(outcome, len(gold)),
            'decisive_coverage': ratio(decisive, len(gold)), 'selective_accuracy': ratio(selective, decisive),
            'invalid_output': invalid, 'explained_away_rate': ratio(explained, incompatible),
            'nonexistent_form_explained_away': ratio(nonexist_accepted, nonexist),
            'controls': dict(controls), 'features': feature,
            'feature_note': None if feature else 'No independently certified primitive-feature gold supplied',
            'article_split': {k: {**v, 'accuracy': ratio(v['distinguished'], v['n'])} for k, v in article.items()},
            'outcome_confusion': confusion,
            'joint_confusion': [{'gold': a, 'predicted': b, 'count': n} for (a, b), n in sorted(joint.items())]}


def cluster_weights(gold, draws=5000, seed=424242):
    clusters = sorted({g.cluster for g in gold})
    require(bool(clusters) and draws > 0, 'Nonempty clusters and positive draws required')
    rng = np.random.default_rng(seed)
    # Each row is one ordinary nonparametric resample of the original clusters.
    return clusters, rng.multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=draws)


def interval(values, adjusted=False):
    values = np.asarray(values, dtype=float)
    bad = int(np.sum(~np.isfinite(values)))
    q = [.0125, .9875] if adjusted else [.025, .975]
    return {'low': None if bad else float(np.quantile(values, q[0], method='linear')),
            'high': None if bad else float(np.quantile(values, q[1], method='linear')),
            'undefined_draws': bad, 'undefined_fraction': bad / len(values),
            'reason': 'undefined_bootstrap_denominator' if bad else None, 'quantiles': q,
            'interpretation': 'approximate_conditional_percentile'}


def diagnosis_bootstrap(gold, by_method, *, draws=5000, seed=424242, fixed_classes=None):
    fixed = tuple(fixed_classes) if fixed_classes is not None else classes(gold)
    require(bool(fixed) and set(fixed)<=set(classes(gold)), 'Invalid fixed metric classes')
    clusters, weights = cluster_weights(gold, draws, seed)
    indices = {c: i for i, c in enumerate(clusters)}
    distributions, summaries = {}, {}
    for method, rows in by_method.items():
        rows = retain_attempted([g.example_id for g in gold], rows, method)
        # [n, exact, outcome, decisive, decisive_exact, invalid, tp/fp/fn per class]
        sums = np.zeros((len(clusters), 6 + 3 * len(fixed)), dtype=np.int64)
        for g, p in zip(gold, rows):
            yhat = predicted_labels(p, g.dataset); y = set(g.labels)
            ok = p.outcome == g.outcome and y == yhat
            dec = p.outcome in {'correct', 'incorrect'} and p.parse_status == 'valid'
            a = sums[indices[g.cluster]]
            a[:6] += [1, ok, p.outcome == g.outcome, dec, dec and ok, p.outcome == 'invalid_output']
            for i, c in enumerate(fixed):
                a[6 + i * 3:9 + i * 3] += [c in y and c in yhat, c not in y and c in yhat, c in y and c not in yhat]
        resampled = weights @ sums
        dist = {}
        for name, num, den in [('exact_accuracy', 1, 0), ('outcome_accuracy', 2, 0), ('decisive_coverage', 3, 0), ('selective_accuracy', 4, 3)]:
            dist[name] = np.divide(resampled[:, num], resampled[:, den], out=np.full(draws, np.nan), where=resampled[:, den] > 0)
        f1 = []
        for i, c in enumerate(fixed):
            tp, fp, fn = resampled[:, 6 + 3*i:9 + 3*i].T
            d = 2 * tp + fp + fn
            v = np.divide(2 * tp, d, out=np.zeros(draws), where=d > 0)
            dist['f1_' + c] = v; f1.append(v)
        dist['macro_f1'] = np.mean(f1, axis=0)
        distributions[method] = dist
        summaries[method] = {k: interval(v) for k, v in dist.items()}
    contrasts = []
    for other in by_method:
        if other == 'dictionary' or 'dictionary' not in by_method:
            continue
        for metric in ('macro_f1', 'exact_accuracy', 'outcome_accuracy'):
            delta = distributions['dictionary'][metric] - distributions[other][metric]
            contrasts.append({'method_a': 'dictionary', 'method_b': other, 'metric': metric,
                              'ci95': interval(delta), 'ci97_5': interval(delta, True),
                              'status': 'descriptive_until_complete_supported_frozen_test_family',
                              'clusters': len(clusters), 'draws': draws})
    return {'methods': summaries, 'contrasts': contrasts, 'draws': draws, 'seed': seed, 'unit': 'original_sentence_or_text_cluster'}, distributions, weights


def stage_metrics(gold, verdicts, admitted):
    """Known-axis labels only for detection; unknown labels remain in admission."""
    require(len(gold) == len(verdicts) == len(admitted), 'Axis rows must align')
    require(set(verdicts) <= {'pass', 'fail', 'abstain', 'error'}, 'not_run is arrival metadata, not a standalone verdict')
    table = {label: dict(Counter({v: sum(y == label and z == v for y, z in zip(gold, verdicts)) for v in ('pass', 'fail', 'abstain', 'error')})) for label in ('valid', 'invalid', 'unknown')}
    ni = sum(y == 'invalid' for y in gold); nv = sum(y == 'valid' for y in gold)
    tp = table['invalid']['fail']; fp = table['valid']['fail']
    a = sum(admitted); v = sum(x and y == 'valid' for x, y in zip(admitted, gold)); i = sum(x and y == 'invalid' for x, y in zip(admitted, gold)); u = a-v-i
    decisive = {'tp': tp, 'fp': fp, 'tn': table['valid']['pass'], 'fn': table['invalid']['pass']}
    return {'n': len(gold), 'result_by_gold': table,
            'detection_precision': ratio(tp, tp + fp), 'detection_recall': ratio(tp, ni),
            'asserted_false_rejection': ratio(fp, nv),
            'decisive_confusion': {**decisive, 'denominator': sum(decisive.values())},
            'invalid_admission': ratio(i, ni), 'valid_non_serving': ratio(nv-v, nv),
            'accepted': {'all': a, 'valid': v, 'invalid': i, 'unknown': u},
            'known_valid_fraction': ratio(v, a), 'observed_invalid_fraction': ratio(i, a),
            'labeled_subset_precision': ratio(v, v+i), 'labeled_subset_residual': ratio(i, v+i),
            'residual_bounds': [i/a, (i+u)/a] if a else None,
            'precision_bounds': [v/a, (v+u)/a] if a else None,
            'bounds_reason': None if a else 'no_accepted_items',
            'technical_failure_rate': ratio(verdicts.count('error'), len(gold)),
            'abstention_rate': ratio(verdicts.count('abstain'), len(gold)),
            'retained_coverage': ratio(a, len(gold)),
            'binomial_bound': None, 'binomial_bound_reason': 'clustered_or_label_strength_not_independently_certified'}


def acceptance_bootstrap(gold, accepted_by_method, axis, *, draws=5000, seed=424242):
    """Resample original candidate clusters, never only accepted candidates."""
    clusters, weights = cluster_weights(gold, draws, seed)
    index = {c: i for i, c in enumerate(clusters)}
    distributions, report = {}, {}
    for method, accepted in accepted_by_method.items():
        counts = np.zeros((len(clusters), 6), dtype=np.int64)
        for g, a in zip(gold, accepted, strict=True):
            label = getattr(g, axis)
            # corpus silver is unknown on the independently certified grammar axis.
            if axis == 'grammaticality' and g.grammar_strength == 'corpus_silver': label = 'unknown'
            counts[index[g.cluster]] += [a, a and label == 'valid', a and label == 'invalid', label == 'invalid', label == 'valid', not a and label == 'valid']
        boot = weights @ counts
        dist = {}
        for name, num, den in [('known_valid_fraction',1,0), ('observed_invalid_fraction',2,0), ('invalid_admission',2,3), ('valid_non_serving',5,4)]:
            dist[name] = np.divide(boot[:,num], boot[:,den], out=np.full(draws, np.nan), where=boot[:,den] > 0)
        distributions[method] = dist
        report[method] = {k: interval(v) for k,v in dist.items()}
    differences = []
    methods = list(distributions)
    for i,a in enumerate(methods):
        for b in methods[i+1:]:
            for name in distributions[a]:
                differences.append({'a': a, 'b': b, 'metric': name, 'ci95': interval(distributions[a][name] - distributions[b][name]), 'status': 'exploratory'})
    return {'methods': report, 'differences': differences, 'draws': draws, 'seed': seed}, distributions


def precision_gate(correct, incorrect, *, independent_units=False):
    require(correct >= 0 and incorrect >= 0, 'Nonnegative counts required')
    lower = float(beta.ppf(.05, correct, incorrect+1)) if correct else 0.
    return {'correct_decisive': correct, 'incorrect_decisive': incorrect,
            'lower_bound': lower if independent_units else None,
            'descriptive_binomial_lower_if_independent': lower,
            'supported': independent_units and lower >= .95,
            'status': 'post_selection_engineering_not_independent_certification',
            'reason': None if independent_units else 'correlated_variants_not_independent_trials'}
