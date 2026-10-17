"""Saved-run figures consume verified rows and keep unsupported measures explicit."""
from __future__ import annotations

import json
from pathlib import Path
import xml.etree.ElementTree as ET

from delearn.evaluation.figures import render
from delearn.evaluation.io import Artifacts
from delearn.repro import digest, sha256


def _ratio(numerator, denominator):
    return {'value': numerator / denominator if denominator else None,
            'numerator': numerator, 'denominator': denominator,
            'reason': None if denominator else 'zero_denominator'}


def _stage(example_id, mode, stage, arrived, executed, verdict=None):
    verdict = verdict or ('pass' if arrived and executed else 'error' if arrived else 'not_run')
    axis = verdict if arrived else 'not_run'
    return {'example_id': example_id, 'mode': mode, 'stage': stage, 'arrived': arrived, 'executed': executed,
            'verdict': verdict, 'task_verdict': axis, 'grammar_verdict': axis,
            'reason': [], 'latency_ms': 1.5, 'call_id': None, 'evidence': {}}


def _method_metrics():
    classes = {
        'noun_gender': {'tp': 1, 'fp': 1, 'fn': 1, 'tn': 2, 'support': 2, 'predicted': 2,
                        'precision': _ratio(1, 2), 'recall': _ratio(1, 2), 'f1': .5, 'no_support': False},
        'prep_case': {'tp': 0, 'fp': 1, 'fn': 0, 'tn': 4, 'support': 0, 'predicted': 1,
                      'precision': _ratio(0, 1), 'recall': _ratio(0, 0), 'f1': 0., 'no_support': False},
    }
    confusion = {
        'correct': {'correct': 2, 'incorrect': 1, 'ambiguous': 0, 'unknown': 0, 'invalid_output': 0},
        'incorrect': {'correct': 1, 'incorrect': 1, 'ambiguous': 0, 'unknown': 1, 'invalid_output': 0},
        'ambiguous': {'correct': 0, 'incorrect': 0, 'ambiguous': 0, 'unknown': 0, 'invalid_output': 0},
        'unknown': {'correct': 0, 'incorrect': 0, 'ambiguous': 0, 'unknown': 0, 'invalid_output': 0},
        'invalid_output': {'correct': 0, 'incorrect': 0, 'ambiguous': 0, 'unknown': 0, 'invalid_output': 0},
    }
    return {'classes': classes, 'outcome_confusion': confusion,
            'decisive_coverage': _ratio(4, 5), 'selective_accuracy': _ratio(2, 4)}


def _stage_metric():
    return {
        'n': 5,
        'invalid_admission': _ratio(1, 2),
        'detection_recall': _ratio(1, 2),
        'valid_non_serving': _ratio(1, 3),
        'accepted': {'all': 3, 'valid': 1, 'invalid': 1, 'unknown': 1},
        'result_by_gold': {
            'valid': {'pass': 1, 'fail': 1, 'abstain': 0, 'error': 0},
            'invalid': {'pass': 1, 'fail': 1, 'abstain': 0, 'error': 0},
            'unknown': {'pass': 1, 'fail': 0, 'abstain': 0, 'error': 0},
        },
        'uncertainty': {'detection_recall': {'low': .1, 'high': .9}},
    }


def _scored_metrics():
    return {
        'full': {'methods': {'dictionary': _method_metrics()},
                 'bootstrap': {'methods': {'dictionary': {
                     'f1_noun_gender': {'low': .2, 'high': .8},
                     'decisive_coverage': {'low': .5, 'high': .9},
                     'selective_accuracy': {'low': .25, 'high': .75},
                 }}}},
        'stages': [{'mode': 'normal', 'stage': 'analyzer', 'axis': 'task_validity',
                    'strength': 'local_task_constraint', 'metrics': _stage_metric()}],
        'residual': [{'profile': 'normal_judge', 'axis': 'task_validity', 'strength': 'all', 'n': 5,
                      'invalid_admission': _ratio(1, 3), 'valid_non_serving': _ratio(1, 4),
                      'accepted': {'all': 3, 'valid': 1, 'invalid': 1, 'unknown': 1},
                      'residual_bounds': [1 / 3, 2 / 3], 'precision_bounds': [1 / 3, 2 / 3]}],
    }


def _stage_rows():
    ids = ('a', 'b', 'c', 'd')
    verdicts = {
        'normal': {
            'preflight': {'a': 'pass', 'b': 'pass', 'c': 'pass', 'd': 'pass'},
            'analyzer': {'a': 'pass', 'b': 'fail', 'c': 'pass', 'd': 'pass'},
            'languagetool': {'a': 'pass', 'c': 'pass', 'd': 'pass'},
            'judge': {'a': 'pass', 'c': 'abstain', 'd': 'error'},
        },
        'shadow': {
            'analyzer': {'a': 'pass', 'b': 'fail', 'c': 'abstain', 'd': 'error'},
            'languagetool': {'a': 'pass', 'b': 'pass', 'c': 'pass', 'd': 'error'},
            'judge': {'a': 'pass', 'b': 'fail', 'c': 'abstain', 'd': 'pass'},
        },
    }
    result = []
    for mode, stages in verdicts.items():
        for stage, by_id in stages.items():
            for example_id in ids:
                verdict = by_id.get(example_id, 'not_run')
                arrived = verdict != 'not_run'
                result.append(_stage(example_id, mode, stage, arrived, arrived, verdict))
    return result


def _scored_stage_rows(stage_rows):
    task_validity = {'a': 'valid', 'b': 'invalid', 'c': 'unknown', 'd': 'valid'}
    return [{'example_id': row['example_id'], 'stage_result': row,
             'gold': {'example_id': row['example_id'], 'task_validity': task_validity[row['example_id']]}}
            for row in stage_rows]


def _call(component, source, outcome, cost, latency, *, billing='metered_api', mode='development_pilot', usage=None, fixture_cost=None):
    return {'component': component, 'source': source, 'evaluation_mode': mode, 'billing_kind': billing,
            'outcome': outcome, 'accrued_usd': cost, 'actual_accrued_usd': None,
            'fixture_equivalent_usd': fixture_cost, 'latency_ms': latency,
            'usage': usage, 'call_id': f'authored-{component}-{source}-{outcome}'}


def _pilot_calls():
    return [
        _call('diagnosis_baseline', 'live', 'completed', '0.0001', 100,
              usage={'input_total': 20, 'input_cached': 0, 'input_uncached': 20, 'output_total': 5, 'output_reasoning': 0}),
        _call('diagnosis_baseline', 'live', 'invalid_output', '0.0002', 200,
              usage={'input_total': 22, 'input_cached': 0, 'input_uncached': 22, 'output_total': 7, 'output_reasoning': 0}),
        _call('diagnosis_baseline', 'live', 'provider_error', '0.0003', 400, usage=None),
        _call('judge', 'fixture', 'completed', '0', 10, fixture_cost='0.02',
              usage={'input_total': 12, 'output_total': 4}),
        _call('judge', 'fixture', 'invalid_output', '0', 20, fixture_cost='0.02',
              usage={'input_total': 13, 'output_total': 4}),
        _call('judge', 'live', 'provider_error', None, 300, usage=None),
        _call('judge', 'live', 'provider_error', None, None, usage=None),
    ]


def _run(tmp_path: Path, name: str, metrics: dict, *, stages=(), scored_stages=(), calls=()):
    path = tmp_path / name
    artifacts = Artifacts(path, 'evaluation_pilot' if 'pilot' in metrics else 'e3',
                          {'split': 'development', 'seal_sha256': digest('authored-source')},
                          {'mode': 'authored-fixture'}, {'fixture_protocol': True})
    if stages:
        artifacts.rows('stage_results.parquet', list(stages))
    if scored_stages:
        artifacts.rows('scored_stages.parquet', list(scored_stages))
    if calls:
        artifacts.rows('llm_calls.parquet', list(calls))
    artifacts.finish(metrics, {'scientific_evidence': False, 'authored_fixture': True})
    return path


def _sidecar(directory, name):
    return json.loads((directory / f'{name}.json').read_text(encoding='utf8'))


def _assert_svg_files(directory):
    svgs = sorted(directory.glob('*.svg'))
    assert svgs
    for path in svgs:
        root = ET.parse(path).getroot()
        assert root.tag == '{http://www.w3.org/2000/svg}svg'
        assert not root.findall('.//{http://www.w3.org/2000/svg}script')
        assert 'Development — engineering outputs, not independent evidence' in ''.join(root.itertext())
        sidecar = _sidecar(directory, path.stem)
        assert sidecar['svg'] == {'sha256': sha256(path), 'bytes': path.stat().st_size}
        assert len(sidecar['source']['artifact_index_sha256']) == 64


def test_scored_development_figures_match_saved_metrics_and_stage_rows(tmp_path):
    stages = _stage_rows()
    run = _run(tmp_path, 'scored', _scored_metrics(), stages=stages, scored_stages=_scored_stage_rows(stages))
    destination = render(run)
    _assert_svg_files(destination)

    confusion = _sidecar(destination, 'diagnosis_confusion_dictionary')['series']
    correct_row = next(row for row in confusion['rows'] if row['gold'] == 'correct')
    assert correct_row['counts'] == [0, 2, 1, 0, 0]
    assert correct_row['denominator'] == 3
    per_class = _sidecar(destination, 'diagnosis_per_class')['series']['methods']['dictionary']
    assert per_class[0]['f1'] == .5 and per_class[0]['support'] == 2
    assert per_class[0]['ci95'] == {'low': .2, 'high': .8}
    coverage = _sidecar(destination, 'diagnosis_coverage_accuracy')['series']['dictionary']
    assert coverage['coverage'] == _ratio(4, 5)
    assert coverage['selective_accuracy'] == _ratio(2, 4)
    assert coverage['bootstrap_ci95'] == {
        'coverage': {'low': .5, 'high': .9}, 'selective_accuracy': {'low': .25, 'high': .75}}

    flow = _sidecar(destination, 'validation_flow')['series']
    assert flow['strata_source'] == 'scored_stages.parquet gold.task_validity'
    flow_source = _sidecar(destination, 'validation_flow')['source']['input_files']
    assert flow_source == {'stage_results.parquet': sha256(run / 'stage_results.parquet'),
                           'scored_stages.parquet': sha256(run / 'scored_stages.parquet')}
    groups = {(row['mode'], row['stratum']): row for row in flow['groups']}
    normal_clean_judge = groups[('normal', 'clean')]['stages'][-1]
    assert normal_clean_judge['arrived'] == 2 and normal_clean_judge['attempted_denominator'] == 2
    assert normal_clean_judge['status_counts'] == {'remaining': 1, 'rejected': 0, 'abstained': 0, 'technical_error': 1}
    normal_invalid_analyzer = groups[('normal', 'invalid')]['stages'][1]
    assert normal_invalid_analyzer['status_counts']['rejected'] == 1
    normal_unknown_judge = groups[('normal', 'unknown')]['stages'][-1]
    assert normal_unknown_judge['status_counts']['abstained'] == 1
    shadow_invalid_analyzer = groups[('shadow', 'invalid')]['stages'][0]
    assert shadow_invalid_analyzer['status_counts']['fail'] == 1
    shadow_unknown_judge = groups[('shadow', 'unknown')]['stages'][-1]
    assert shadow_unknown_judge['status_counts']['abstained'] == 1
    assert flow['shadow_status_semantics'].startswith('Independent per-stage')

    tradeoff = _sidecar(destination, 'validation_stage_tradeoff')['series']['points'][0]
    assert tradeoff['invalid_admission'] == _ratio(1, 2)
    assert tradeoff['detection_recall'] == _ratio(1, 2)
    assert tradeoff['unknown_gold'] == {'admitted': 1, 'denominator': 1, 'admission_rate': _ratio(1, 1)}
    admission = _sidecar(destination, 'validation_admission')['series']['points'][0]
    assert admission['invalid_admission'] == _ratio(1, 3)
    assert admission['valid_non_serving'] == _ratio(1, 4)
    assert admission['accepted']['unknown'] == 1
    assert _sidecar(destination, 'llm_cost_quality')['series']['status'] == 'unsupported'


def test_pilot_plots_use_saved_calls_and_keep_fixture_cost_unmeasured(tmp_path):
    calls = _pilot_calls()
    pilot_report = {'components': {
        'diagnosis_baseline': {'latency_ms': {'known': 3, 'min': 100, 'mean': 700 / 3, 'p50': 200, 'p95': 380, 'p99': 396, 'max': 400}},
        'judge': {'latency_ms': {'known': 3, 'min': 10, 'mean': 110, 'p50': 20, 'p95': 290, 'p99': 298, 'max': 300}},
    }}
    run = _run(tmp_path, 'pilot', {'pilot': pilot_report}, calls=calls)
    destination = render(run)
    _assert_svg_files(destination)

    cost = _sidecar(destination, 'llm_cost_quality')['series']
    by_group = {(row['component'], row['source']): row for row in cost['groups']}
    live_baseline = by_group[('diagnosis_baseline', 'live')]
    assert live_baseline['physical_attempts'] == 3
    assert live_baseline['output_validity'] == _ratio(1, 2)
    assert live_baseline['known_accrued_usd_subtotal'] == '0.0006'
    assert live_baseline['measured_cost_type'] == 'live_metered_accrued_usd'
    assert live_baseline['measured_cost_per_physical_attempt_usd'] == .0002
    assert live_baseline['usage_tokens']['input_total'] == {
        'known_calls': 2, 'physical_attempts': 3, 'known_sum': 42, 'mean_known': 21.}
    fixture_judge = by_group[('judge', 'fixture')]
    assert fixture_judge['known_accrued_usd_subtotal'] is None
    assert fixture_judge['saved_nonlive_accrued_values_ignored'] == 2
    assert fixture_judge['measured_accrued_usd_total'] is None
    assert fixture_judge['cost_unsupported_reason'] == 'fixture_or_nonlive_records_are_not_measured_spend'
    live_judge = by_group[('judge', 'live')]
    assert live_judge['output_validity'] == {'value': None, 'numerator': 0, 'denominator': 0, 'reason': 'no_returned_outputs'}
    assert live_judge['measured_accrued_usd_total'] is None
    assert cost['quality_is_linguistic_accuracy'] is False
    # Captured browser review found footer/legend overlap with the x-axis label.
    for name, prefix in [('llm_cost_quality', 'Denominator details'),
                         ('llm_latency', 'Sidecar retains sorted')]:
        texts = ET.parse(destination / (name + '.svg')).getroot().findall('.//{http://www.w3.org/2000/svg}text')
        note = next(node for node in texts if (node.text or '').startswith(prefix))
        assert float(note.attrib['y']) >= 490

    validity = _sidecar(destination, 'llm_output_validity')['series']
    assert validity['quality_is_linguistic_accuracy'] is False
    assert validity['quality_basis'] == 'completed_schema_valid_outputs / completed_plus_invalid_output_attempts'
    latency = _sidecar(destination, 'llm_latency')['series']['groups']
    baseline_latency = next(row for row in latency if row['component'] == 'diagnosis_baseline')
    assert baseline_latency['latency_ms'] == [100., 200., 400.]
    assert baseline_latency['distribution_ms']['p50'] == 200.
    assert baseline_latency['distribution_ms']['p95'] == 380.
    fixture_latency = next(row for row in latency if row['source'] == 'fixture')
    assert fixture_latency['distribution_ms']['p50'] == 15.
    assert fixture_latency['missing_latency_count'] == 0

    call_hash = sha256(run / 'llm_calls.parquet')
    for name in ('llm_cost_quality', 'llm_output_validity', 'llm_latency'):
        sidecar = _sidecar(destination, name)
        assert sidecar['source']['input_files']['llm_calls.parquet'] == call_hash
        assert sidecar['source']['input_files']['metrics.json'] == sha256(run / 'metrics.json')
    assert _sidecar(destination, 'llm_cost_quality')['source']['input_files'] == {
        'llm_calls.parquet': call_hash, 'metrics.json': sha256(run / 'metrics.json')}


def test_empty_or_fixture_only_calls_produce_explicit_unsupported_measures(tmp_path):
    run = _run(tmp_path, 'empty-pilot', {'pilot': {'components': {}}})
    destination = render(run)
    _assert_svg_files(destination)
    for name in ('diagnosis_confusion', 'diagnosis_per_class', 'diagnosis_coverage_accuracy'):
        series = _sidecar(destination, name)['series']
        assert series['status'] == 'unsupported'
        assert series['reason'] == 'no_scored_diagnosis_metrics'
    for name, reason in [('llm_cost_quality', 'no_saved_llm_call_records'),
                         ('llm_output_validity', 'no_saved_llm_call_records'),
                         ('llm_latency', None)]:
        sidecar = _sidecar(destination, name)
        if reason:
            assert sidecar['series']['status'] == 'unsupported'
            assert sidecar['series']['reason'] == reason
            if name == 'llm_output_validity':
                assert sidecar['series']['quality_is_linguistic_accuracy'] is False
        else:
            assert sidecar['series']['groups'] == []
            assert sidecar['series']['status'] == 'unsupported'
            assert sidecar['series']['reason'] == 'no_saved_llm_call_records'
        assert sidecar['source']['missing_input_files'] == ['llm_calls.parquet']

    fixture_calls = [_call('judge', 'fixture', 'completed', '0', 12, fixture_cost='0.01',
                           usage={'input_total': 3, 'output_total': 2})]
    fixture_run = _run(tmp_path, 'fixture-only', {'pilot': {'components': {}}}, calls=fixture_calls)
    fixture_destination = render(fixture_run)
    _assert_svg_files(fixture_destination)
    cost = _sidecar(fixture_destination, 'llm_cost_quality')['series']
    assert cost['status'] == 'unsupported'
    assert cost['reason'] == 'no_complete_metered_live_cost_quality_groups'
    assert cost['groups'][0]['output_validity'] == _ratio(1, 1)
    assert cost['groups'][0]['known_accrued_usd_subtotal'] is None
    assert cost['groups'][0]['saved_nonlive_accrued_values_ignored'] == 1
    assert cost['groups'][0]['measured_accrued_usd_total'] is None
    assert 'not_measured_spend' in cost['groups'][0]['cost_unsupported_reason']
