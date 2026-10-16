"""Deterministic, saved-evidence-only evaluation figures as standalone SVG."""
from __future__ import annotations

from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from html import escape
import json
import math
from pathlib import Path

import polars as pl

from delearn.domain.contracts import require
from delearn.repro import save_json, sha256
from .io import verify_artifacts


OUTCOMES = ('correct', 'incorrect', 'ambiguous', 'unknown', 'invalid_output')
STAGES = {
    'normal': ('preflight', 'analyzer', 'languagetool', 'judge'),
    'shadow': ('analyzer', 'languagetool', 'judge'),
}
COLORS = ('#245b78', '#bb5a3c', '#4e7957', '#8764a5', '#be8e2e', '#56616d', '#2e8b8b')
DARK = '#25313b'
MUTED = '#65727d'
GRID = '#dfe5e9'


def _f(value: float | int) -> str:
    value = float(value)
    require(math.isfinite(value), 'SVG coordinate must be finite')
    return f'{value:.3f}'.rstrip('0').rstrip('.')


def _txt(x, y, value, *, size=13, anchor='start', fill=DARK, weight='normal', transform=None):
    attrs = f'x="{_f(x)}" y="{_f(y)}" text-anchor="{anchor}" font-size="{size}" fill="{fill}" font-weight="{weight}"'
    if transform:
        attrs += f' transform="{escape(transform, quote=True)}"'
    return f'<text {attrs}>{escape(str(value))}</text>'


def _line(x1, y1, x2, y2, *, stroke=GRID, width=1, dash=None):
    attrs = f'x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" stroke="{stroke}" stroke-width="{_f(width)}"'
    if dash:
        attrs += f' stroke-dasharray="{escape(dash, quote=True)}"'
    return f'<line {attrs}/>'


def _rect(x, y, width, height, *, fill='none', stroke='none', stroke_width=1, rx=0):
    return (f'<rect x="{_f(x)}" y="{_f(y)}" width="{_f(width)}" height="{_f(height)}" '
            f'rx="{_f(rx)}" fill="{fill}" stroke="{stroke}" stroke-width="{_f(stroke_width)}"/>')


def _circle(x, y, radius, *, fill, stroke='none', stroke_width=1):
    return (f'<circle cx="{_f(x)}" cy="{_f(y)}" r="{_f(radius)}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{_f(stroke_width)}"/>')


def _path(points, *, stroke, width=2, fill='none', dash=None):
    if not points:
        return ''
    data = ' '.join(('M' if index == 0 else 'L') + _f(x) + ',' + _f(y) for index, (x, y) in enumerate(points))
    attrs = f'd="{data}" fill="{fill}" stroke="{stroke}" stroke-width="{_f(width)}" stroke-linejoin="round" stroke-linecap="round"'
    if dash:
        attrs += f' stroke-dasharray="{escape(dash, quote=True)}"'
    return f'<path {attrs}/>'


def _svg(title, description, body, *, width=960, height=560):
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">\n'
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>\n'
            f'<rect width="100%" height="100%" fill="#ffffff"/><g font-family="Arial, Helvetica, sans-serif">\n'
            f'{body}\n</g></svg>\n')


def _placeholder(message, *, width=960, height=420):
    return _txt(width / 2, height / 2 - 5, message, size=17, anchor='middle', fill=MUTED)


def _ratio(numerator, denominator, reason='zero_denominator'):
    return {'value': numerator / denominator if denominator else None,
            'numerator': int(numerator), 'denominator': int(denominator),
            'reason': None if denominator else reason}


def _quantile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] + (ordered[high] - ordered[low]) * fraction


def _source_factory(run_path, manifest, index):
    manifest_hash = sha256(run_path / 'manifest.json')
    index_hash = sha256(run_path / 'artifact_index.json')

    def source(input_files):
        present = index.get('files', {})
        names = sorted(set(input_files))
        return {
            'experiment': manifest.get('experiment'),
            'split': manifest.get('split'),
            'code_commit': manifest.get('code_commit'),
            'manifest_sha256': manifest_hash,
            'artifact_index_sha256': index_hash,
            'input_files': {name: present[name]['sha256'] for name in names if name in present},
            'missing_input_files': [name for name in names if name not in present],
        }
    return source


def _write_chart(destination, name, title, description, body, series, source, input_files, *, limitations=(), width=960, height=560):
    svg_path = destination / f'{name}.svg'
    body = ''.join(body) if not isinstance(body, str) else body
    provenance = source(input_files)
    if provenance.get('split') == 'development':
        footer_y = height + 3
        body += _line(16, footer_y, width - 16, footer_y, stroke=GRID)
        body += _txt(width / 2, height + 21, 'Development — engineering outputs, not independent evidence',
                     size=11, anchor='middle', fill=MUTED)
        height += 30
    svg_path.write_text(_svg(title, description, body, width=width, height=height), encoding='utf8')
    save_json(destination / f'{name}.json', {
        'chart': name,
        'svg': {'sha256': sha256(svg_path), 'bytes': svg_path.stat().st_size},
        'source': provenance,
        'series': series,
        'limitations': list(limitations),
    })


def _grid_axes(*, left, top, plot_width, plot_height, x_label, y_label, x_ticks, y_ticks, x_format=None, y_format=None):
    body = []
    x_format = x_format or (lambda v: str(v))
    y_format = y_format or (lambda v: str(v))
    for tick in y_ticks:
        y = top + plot_height * (1 - tick)
        body.append(_line(left, y, left + plot_width, y))
        body.append(_txt(left - 12, y + 4, y_format(tick), size=11, anchor='end', fill=MUTED))
    for tick in x_ticks:
        x = left + plot_width * tick
        body.append(_line(x, top, x, top + plot_height, stroke='#edf0f2'))
        body.append(_txt(x, top + plot_height + 22, x_format(tick), size=11, anchor='middle', fill=MUTED))
    body.extend([
        _line(left, top + plot_height, left + plot_width, top + plot_height, stroke=MUTED),
        _line(left, top, left, top + plot_height, stroke=MUTED),
        _txt(left + plot_width / 2, top + plot_height + 57, x_label, size=13, anchor='middle'),
        _txt(24, top + plot_height / 2, y_label, size=13, anchor='middle', transform=f'rotate(-90 24 {_f(top + plot_height / 2)})'),
    ])
    return body


def _legend_item(x, y, color, label, *, dash=None, marker='circle', hollow=False):
    if marker == 'square':
        symbol = _rect(x - 5, y - 5, 10, 10, fill='white' if hollow else color, stroke=color, stroke_width=1.5)
    else:
        symbol = _circle(x, y, 5, fill='white' if hollow else color, stroke=color, stroke_width=1.5)
    if dash:
        symbol += _line(x - 10, y, x + 10, y, stroke=color, width=2, dash=dash)
    return symbol + _txt(x + 13, y + 4, label, size=11)


def _diagnosis_panels(destination, metrics, source):
    if 'full' not in metrics or not metrics['full'].get('methods'):
        limitations = ['No diagnosis accuracy or confusion values are inferred without saved gold-scored metrics.',
                       'A development pilot without accuracy labels cannot support linguistic-accuracy plots.']
        for name, title in (
            ('diagnosis_confusion', 'Diagnosis outcome confusion'),
            ('diagnosis_per_class', 'Diagnosis: fixed-class F1'),
            ('diagnosis_coverage_accuracy', 'Diagnosis: coverage and conditional exactness'),
        ):
            body = [_txt(480, 36, title, size=20, anchor='middle', weight='bold'),
                    _placeholder('No saved gold-scored diagnosis metrics; this panel is unsupported.')]
            _write_chart(destination, name, title,
                         'Diagnosis accuracy plots require saved gold-scored diagnosis metrics.', body,
                         {'status': 'unsupported', 'reason': 'no_scored_diagnosis_metrics', 'series': None},
                         source, ['metrics.json'], limitations=limitations)
        return
    panel = metrics['full']
    methods = panel['methods']
    for method, result in methods.items():
        matrix = result['outcome_confusion']
        names = list(matrix)
        require(set(names) <= set(OUTCOMES), 'Unexpected saved diagnosis outcome')
        counts = [[int(matrix[gold][predicted]) for predicted in names] for gold in names]
        denominators = [sum(row) for row in counts]
        cell = 82
        left, top = 205, 105
        width = left + cell * len(names) + 45
        height = max(500, top + cell * len(names) + 70)
        maximum = max((value for row in counts for value in row), default=0)
        body = [_txt(width / 2, 37, f'{method}: outcome confusion', size=21, anchor='middle', weight='bold'),
                _txt(width / 2, 62, 'Cell text is count and row share; row denominators are saved in the sidecar.', size=12, anchor='middle', fill=MUTED)]
        for j, name in enumerate(names):
            x = left + j * cell + cell / 2
            body.append(_txt(x, top - 17, name, size=11, anchor='middle', transform=f'rotate(-30 {_f(x)} {_f(top - 17)})'))
        for i, name in enumerate(names):
            y = top + i * cell
            body.append(_txt(left - 16, y + cell / 2 + 4, f'{name} (n={denominators[i]})', size=10, anchor='end'))
            for j, count in enumerate(counts[i]):
                x = left + j * cell
                share = count / denominators[i] if denominators[i] else None
                intensity = 1 - count / maximum if maximum else 1
                gray = round(248 - 130 * (1 - intensity))
                fill = f'#{gray:02x}{gray:02x}{gray:02x}'
                body.append(_rect(x + 2, y + 2, cell - 4, cell - 4, fill=fill, stroke='#ffffff', stroke_width=2, rx=3))
                share_text = f'{share:.2f}' if share is not None else 'NA'
                text_fill = '#ffffff' if gray < 165 else DARK
                body.append(_txt(x + cell / 2, y + cell / 2 - 3, count, size=17, anchor='middle', fill=text_fill, weight='bold'))
                body.append(_txt(x + cell / 2, y + cell / 2 + 17, share_text, size=11, anchor='middle', fill=text_fill))
        body.append(_txt(left + cell * len(names) / 2, height - 18, 'Predicted outcome', size=13, anchor='middle'))
        body.append(_txt(27, top + cell * len(names) / 2, 'Gold outcome', size=13, anchor='middle', transform=f'rotate(-90 27 {_f(top + cell * len(names) / 2)})'))
        rows = [{'gold': gold, 'counts': row, 'denominator': denominators[i],
                 'shares': [row[j] / denominators[i] if denominators[i] else None for j in range(len(names))]}
                for i, (gold, row) in enumerate(zip(names, counts, strict=True))]
        _write_chart(destination, f'diagnosis_confusion_{method}', f'{method}: outcome confusion',
                     'Gold-by-predicted outcome counts and within-gold-row shares.', body,
                     {'outcomes': names, 'rows': rows, 'columns': names}, source, ['metrics.json'],
                     limitations=['A zero row denominator has no share; it is not plotted as zero.'])

    names = list(next(iter(methods.values()))['classes'])
    left, top, plot_width, plot_height = 85, 95, 800, 310
    body = [_txt(480, 37, 'Diagnosis: fixed-class F1', size=21, anchor='middle', weight='bold')]
    body.extend(_grid_axes(left=left, top=top, plot_width=plot_width, plot_height=plot_height,
                           x_label='Fixed class', y_label='F1', x_ticks=[], y_ticks=[0, .25, .5, .75, 1],
                           y_format=lambda v: f'{v:.2f}'))
    series = {}
    bootstrap = panel.get('bootstrap', {}).get('methods', {})
    for method_index, (method, result) in enumerate(methods.items()):
        color = COLORS[method_index % len(COLORS)]
        points = []
        class_rows = []
        for index, name in enumerate(names):
            row = result['classes'][name]
            x = left + plot_width * (index + .5) / len(names)
            value = float(row['f1'])
            y = top + plot_height * (1 - value)
            points.append((x, y))
            interval = bootstrap.get(method, {}).get('f1_' + name)
            if interval and interval.get('low') is not None and interval.get('high') is not None:
                low_y = top + plot_height * (1 - float(interval['low']))
                high_y = top + plot_height * (1 - float(interval['high']))
                body.append(_line(x, high_y, x, low_y, stroke=color, width=1.4))
                body.append(_line(x - 4, high_y, x + 4, high_y, stroke=color, width=1.4))
                body.append(_line(x - 4, low_y, x + 4, low_y, stroke=color, width=1.4))
            body.append(_circle(x, y, 4.5, fill=color))
            class_rows.append({'class': name, 'f1': value, 'tp': row['tp'], 'fp': row['fp'], 'fn': row['fn'],
                               'support': row['support'], 'predicted': row['predicted'],
                               'f1_denominator': 2 * row['tp'] + row['fp'] + row['fn'],
                               'no_support': row['no_support'], 'ci95': interval})
        body.append(_path(points, stroke=color, width=2))
        body.append(_legend_item(110 + method_index * 175, 455, color, method))
        series[method] = class_rows
    for index, name in enumerate(names):
        x = left + plot_width * (index + .5) / len(names)
        body.append(_txt(x, top + plot_height + 23, name, size=10, anchor='end', transform=f'rotate(-28 {_f(x)} {_f(top + plot_height + 23)})'))
    _write_chart(destination, 'diagnosis_per_class', 'Diagnosis: fixed-class F1',
                 'Per-class F1 values; saved cluster percentile intervals are drawn when present.', body,
                 {'classes': names, 'methods': series}, source, ['metrics.json'],
                 limitations=['A class with no gold or predicted support has the metric convention saved in metrics.json.'])

    left, top, plot_width, plot_height = 105, 85, 760, 325
    body = [_txt(480, 34, 'Diagnosis: coverage and conditional exactness', size=20, anchor='middle', weight='bold')]
    body.extend(_grid_axes(left=left, top=top, plot_width=plot_width, plot_height=plot_height,
                           x_label='Decisive coverage (decisive / attempted)', y_label='Conditional exact accuracy (exact decisive / decisive)',
                           x_ticks=[0, .25, .5, .75, 1], y_ticks=[0, .25, .5, .75, 1],
                           x_format=lambda v: f'{v:.0%}', y_format=lambda v: f'{v:.0%}'))
    series = {}
    bootstrap = panel.get('bootstrap', {}).get('methods', {})
    for index, (method, result) in enumerate(methods.items()):
        coverage = result['decisive_coverage']
        selective = result['selective_accuracy']
        intervals = bootstrap.get(method, {})
        coverage_ci = intervals.get('decisive_coverage')
        selective_ci = intervals.get('selective_accuracy')
        row = {'coverage': coverage, 'selective_accuracy': selective,
               'bootstrap_ci95': {'coverage': coverage_ci, 'selective_accuracy': selective_ci}}
        series[method] = row
        if coverage['value'] is None or selective['value'] is None:
            continue
        color = COLORS[index % len(COLORS)]
        x_value = float(coverage['value'])
        y_value = float(selective['value'])
        x = left + plot_width * x_value
        y = top + plot_height * (1 - y_value)
        if coverage_ci and coverage_ci.get('low') is not None and coverage_ci.get('high') is not None:
            x_low = left + plot_width * float(coverage_ci['low'])
            x_high = left + plot_width * float(coverage_ci['high'])
            body.extend([_line(x_low, y, x_high, y, stroke=color, width=1.5),
                         _line(x_low, y - 4, x_low, y + 4, stroke=color, width=1.5),
                         _line(x_high, y - 4, x_high, y + 4, stroke=color, width=1.5)])
        if selective_ci and selective_ci.get('low') is not None and selective_ci.get('high') is not None:
            y_low = top + plot_height * (1 - float(selective_ci['low']))
            y_high = top + plot_height * (1 - float(selective_ci['high']))
            body.extend([_line(x, y_high, x, y_low, stroke=color, width=1.5),
                         _line(x - 4, y_low, x + 4, y_low, stroke=color, width=1.5),
                         _line(x - 4, y_high, x + 4, y_high, stroke=color, width=1.5)])
        body.append(_circle(x, y, 6, fill=color))
        body.append(_txt(x + 9, y - 8, method, size=11, fill=color))
    _write_chart(destination, 'diagnosis_coverage_accuracy', 'Diagnosis: coverage and conditional exactness',
                 'Coverage uses all attempted cases; conditional exactness uses decisive cases only. Whiskers use saved cluster-bootstrap intervals.', body,
                 series, source, ['metrics.json'], limitations=['Undefined zero-denominator metrics and intervals are recorded as null and not placed.',
                                                                 'Intervals are saved approximate conditional percentile intervals.'])


def _saved_task_validity_strata(stage_rows, scored_rows):
    stage_keys = {(row['mode'], row['stage'], row['example_id']) for row in stage_rows}
    scored_keys = set()
    strata = {}
    for row in scored_rows:
        stage = _decode_mapping(row.get('stage_result'), 'scored stage result')
        gold = _decode_mapping(row.get('gold'), 'scored gold')
        example_id = row.get('example_id')
        require(isinstance(example_id, str) and stage.get('example_id') == example_id,
                'Scored stage row has inconsistent candidate identity')
        key = (stage.get('mode'), stage.get('stage'), example_id)
        require(key in stage_keys and key not in scored_keys, 'Unexpected or duplicate scored stage row')
        scored_keys.add(key)
        validity = gold.get('task_validity')
        require(validity in {'valid', 'invalid', 'unknown'}, 'Scored task-validity stratum is unsupported')
        if example_id in strata:
            require(strata[example_id] == validity, 'Scored task-validity differs within candidate')
        strata[example_id] = validity
    require(scored_keys == stage_keys, 'Scored stage rows do not cover the saved stage trace')
    return strata


def _validation_flow(destination, stage_rows, scored_rows, source, *, scored_saved):
    source_files = ['stage_results.parquet'] + (['scored_stages.parquet'] if scored_saved else [])
    if not stage_rows:
        body = [_txt(580, 42, 'Validation flow: sequential exits and shadow outcomes', size=21, anchor='middle', weight='bold'),
                _placeholder('No saved stage_results.parquet; flow is unsupported for this run.', width=1160)]
        _write_chart(destination, 'validation_flow', 'Validation flow: sequential exits and shadow outcomes',
                     'Normal and shadow flow counts are unavailable for this saved run.', body,
                     {'status': 'unsupported', 'reason': 'no_saved_stage_results', 'groups': []}, source,
                     source_files, limitations=['No stage counts or gold strata are synthesized from summary metrics.'], width=1160, height=420)
        return

    rows_by_mode = defaultdict(dict)
    ids_by_mode = defaultdict(set)
    stage_keys = set()
    for row in stage_rows:
        mode, stage, example_id = row.get('mode'), row.get('stage'), row.get('example_id')
        require(mode in STAGES and stage in STAGES[mode] and isinstance(example_id, str), 'Unexpected saved validation stage row')
        key = (example_id, stage)
        require(key not in rows_by_mode[mode], 'Duplicate saved validation stage row')
        require(type(row.get('arrived')) is bool and type(row.get('executed')) is bool, 'Invalid stage arrival flags')
        require(row.get('verdict') in {'pass', 'fail', 'abstain', 'error', 'not_run'}, 'Invalid saved stage verdict')
        require(row['arrived'] == (row['verdict'] != 'not_run'), 'Saved stage arrival and verdict disagree')
        rows_by_mode[mode][key] = row
        ids_by_mode[mode].add(example_id)
        stage_keys.add((mode, stage, example_id))
    for mode, ids in ids_by_mode.items():
        expected = {(example_id, stage) for example_id in ids for stage in STAGES[mode]}
        require(set(rows_by_mode[mode]) == expected, 'Saved validation stage matrix is incomplete')
    task_validity = _saved_task_validity_strata(stage_rows, scored_rows) if scored_saved else {}
    scored_available = bool(scored_saved)
    if scored_available:
        strata = [('clean', 'valid'), ('invalid', 'invalid'), ('unknown', 'unknown')]
    else:
        strata = [('all candidates (gold unavailable)', None)]

    groups = []
    normal_statuses = ('remaining', 'rejected', 'abstained', 'technical_error')
    shadow_statuses = ('pass', 'fail', 'abstained', 'technical_error', 'not_arrived')
    for mode in ('normal', 'shadow'):
        if mode not in ids_by_mode:
            continue
        all_ids = ids_by_mode[mode]
        for stratum_name, validity in strata:
            ids = sorted(example_id for example_id in all_ids
                         if validity is None or task_validity.get(example_id) == validity)
            stage_data = []
            if mode == 'normal':
                state = {example_id: 'remaining' for example_id in ids}
                for stage_name in STAGES[mode]:
                    arrivals = executed = 0
                    for example_id in ids:
                        row = rows_by_mode[mode][(example_id, stage_name)]
                        arrivals += row['arrived']
                        executed += row['executed']
                        if state[example_id] == 'remaining':
                            require(row['arrived'], 'Normal flow has an unreported stage exit')
                            verdict = row['verdict']
                            state[example_id] = {'pass': 'remaining', 'fail': 'rejected',
                                                 'abstain': 'abstained', 'error': 'technical_error'}[verdict]
                        else:
                            require(not row['arrived'], 'Normal flow continued after a terminal gate decision')
                    counts = {status: sum(value == status for value in state.values()) for status in normal_statuses}
                    stage_data.append({'stage': stage_name, 'arrived': arrivals, 'attempted_denominator': len(ids),
                                       'not_arrived': len(ids) - arrivals, 'executed': executed,
                                       'arrived_not_executed': arrivals - executed, 'status_counts': counts})
                    require(sum(counts.values()) == len(ids), 'Normal flow statuses must partition the stratum')
            else:
                for stage_name in STAGES[mode]:
                    arrivals = executed = 0
                    counts = {status: 0 for status in shadow_statuses}
                    for example_id in ids:
                        row = rows_by_mode[mode][(example_id, stage_name)]
                        arrivals += row['arrived']
                        executed += row['executed']
                        if not row['arrived']:
                            status = 'not_arrived'
                        else:
                            status = {'pass': 'pass', 'fail': 'fail', 'abstain': 'abstained',
                                      'error': 'technical_error'}[row['verdict']]
                        counts[status] += 1
                    stage_data.append({'stage': stage_name, 'arrived': arrivals, 'attempted_denominator': len(ids),
                                       'not_arrived': len(ids) - arrivals, 'executed': executed,
                                       'arrived_not_executed': arrivals - executed, 'status_counts': counts})
                    require(sum(counts.values()) == len(ids), 'Shadow outcomes must partition the stratum')
            groups.append({'mode': mode, 'stratum': stratum_name,
                           'gold_task_validity': validity if scored_available else None,
                           'denominator': len(ids), 'stages': stage_data})

    width, height = 1160, 760
    body = [_txt(width / 2, 34, 'Validation flow: sequential exits and shadow outcomes', size=21, anchor='middle', weight='bold'),
            _txt(width / 2, 58, 'Normal stops after an exit; shadow runs independently. Gold strata use saved task_validity only.',
                 size=12, anchor='middle', fill=MUTED)]
    normal_colors = {'remaining': '#4e7957', 'rejected': '#bb5a3c', 'abstained': '#be8e2e', 'technical_error': '#56616d'}
    shadow_colors = {'pass': '#4e7957', 'fail': '#bb5a3c', 'abstained': '#be8e2e',
                     'technical_error': '#56616d', 'not_arrived': '#c8d0d5'}
    stage_short = {'preflight': 'preflight', 'analyzer': 'analyzer', 'languagetool': 'LT', 'judge': 'judge'}
    facet_count = len(strata)
    facet_width = (width - 78) / facet_count
    mode_layout = {
        'normal': {'label_y': 88, 'legend_y': 91, 'facet_y': 126, 'plot_y': 148, 'plot_h': 190,
                   'x_label_y': 357, 'statuses': normal_statuses, 'colors': normal_colors},
        'shadow': {'label_y': 395, 'legend_y': 398, 'facet_y': 432, 'plot_y': 454, 'plot_h': 165,
                   'x_label_y': 644, 'statuses': shadow_statuses, 'colors': shadow_colors},
    }
    for mode in ('normal', 'shadow'):
        if mode not in ids_by_mode:
            continue
        layout = mode_layout[mode]
        statuses = layout['statuses']
        color_map = layout['colors']
        label = 'NORMAL · sequential cumulative status' if mode == 'normal' else 'SHADOW · independent stage verdicts'
        body.append(_txt(30, layout['label_y'], label, size=13, weight='bold'))
        legend_x = 300
        for status in statuses:
            body.append(_rect(legend_x, layout['legend_y'] - 10, 12, 12, fill=color_map[status], rx=2))
            body.append(_txt(legend_x + 17, layout['legend_y'], status.replace('_', ' '), size=10))
            legend_x += 17 + len(status) * 6.2 + 25
        mode_groups = {group['stratum']: group for group in groups if group['mode'] == mode}
        for column, (stratum_name, _) in enumerate(strata):
            group = mode_groups[stratum_name]
            facet_x = 54 + column * facet_width
            plot_left = facet_x + 37
            plot_width = facet_width - 54
            denominator = group['denominator']
            stage_data = group['stages']
            body.append(_txt(facet_x + facet_width / 2 - 8, layout['facet_y'],
                             f"{stratum_name} (n={denominator})", size=11, anchor='middle', weight='bold'))
            plot_bottom = layout['plot_y'] + layout['plot_h']
            if denominator:
                for fraction in (0, .5, 1):
                    y = plot_bottom - layout['plot_h'] * fraction
                    body.append(_line(plot_left, y, plot_left + plot_width, y, stroke=GRID))
                    body.append(_txt(plot_left - 6, y + 4, str(round(denominator * fraction)), size=9, anchor='end', fill=MUTED))
            else:
                body.append(_txt(plot_left + plot_width / 2, layout['plot_y'] + layout['plot_h'] / 2,
                                 'No candidates in this stratum', size=10, anchor='middle', fill=MUTED))
            if stage_data:
                step = plot_width / len(stage_data)
                bar_width = min(42, step * .55)
                for stage_index, stage_row in enumerate(stage_data):
                    center = plot_left + step * (stage_index + .5)
                    top_y = layout['plot_y']
                    body.append(_txt(center, top_y - 6, f"arrived {stage_row['arrived']}/{denominator}",
                                     size=8, anchor='middle', fill=MUTED))
                    if denominator:
                        cursor = plot_bottom
                        for status in statuses:
                            count = stage_row['status_counts'][status]
                            segment_height = layout['plot_h'] * count / denominator
                            if segment_height:
                                cursor -= segment_height
                                fill = color_map[status]
                                body.append(_rect(center - bar_width / 2, cursor, bar_width, segment_height,
                                                  fill=fill, stroke='#ffffff', stroke_width=.5))
                                if segment_height >= 15:
                                    text_fill = DARK if status == 'not_arrived' else '#ffffff'
                                    body.append(_txt(center, cursor + segment_height / 2 + 3, count,
                                                     size=9, anchor='middle', fill=text_fill, weight='bold'))
                    body.append(_txt(center, layout['x_label_y'], stage_short[stage_row['stage']],
                                     size=9, anchor='middle'))
            body.append(_line(plot_left, plot_bottom, plot_left + plot_width, plot_bottom, stroke=MUTED))
    body.append(_txt(width / 2, 714,
                     'Clean = saved task_validity valid; invalid and unknown remain separate. Unknown is never relabeled clean or invalid.',
                     size=11, anchor='middle', fill=MUTED))
    _write_chart(destination, 'validation_flow', 'Validation flow: sequential exits and shadow outcomes',
                 'Normal path shows cumulative remaining, rejected, abstained, and technical-error counts; shadow shows independent per-stage outcomes.',
                 body, {'groups': groups, 'strata_source': 'scored_stages.parquet gold.task_validity' if scored_available else None,
                        'strata_status': 'scored' if scored_available else 'unscored_aggregate_only',
                        'normal_status_semantics': 'Cumulative terminal state after each reached normal gate; remaining means all reached gates passed.',
                        'shadow_status_semantics': 'Independent per-stage verdict counts; a shadow fail is not a production rejection.',
                        'stage_order': {mode: list(STAGES[mode]) for mode in ids_by_mode}}, source, source_files,
                 limitations=['Clean/invalid/unknown strata are used only when scored_stages.parquet supplies task_validity.',
                              'Normal and shadow paths are separate and must not be pooled.',
                              'Unknown gold remains a distinct stratum; no unknown item is relabeled clean or invalid.'],
                 width=width, height=height)


def _stage_tradeoff(destination, metrics, source):
    rows = metrics.get('stages') or []
    series = []
    body = [_txt(480, 36, 'Per-stage detection and admission trade-off', size=20, anchor='middle', weight='bold'),
            _txt(480, 61, 'Unknown gold remains in the admission record; rates use their explicit denominators.', size=12, anchor='middle', fill=MUTED)]
    if not rows:
        body.append(_placeholder('No scored stage metrics; per-stage trade-off is unsupported.'))
        _write_chart(destination, 'validation_stage_tradeoff', 'Per-stage detection and admission trade-off',
                     'Per-stage detection and admission metrics are unavailable for this saved run.', body,
                     {'status': 'unsupported', 'reason': 'no_scored_stage_metrics', 'points': []}, source,
                     ['metrics.json'], limitations=['No stage metric values are inferred from blind stage results.'])
        return
    left, top, plot_width, plot_height = 105, 95, 750, 330
    body.extend(_grid_axes(left=left, top=top, plot_width=plot_width, plot_height=plot_height,
                           x_label='Invalid admission (admitted invalid / invalid gold)',
                           y_label='Detection recall (detected invalid / invalid gold)',
                           x_ticks=[0, .25, .5, .75, 1], y_ticks=[0, .25, .5, .75, 1],
                           x_format=lambda v: f'{v:.0%}', y_format=lambda v: f'{v:.0%}'))
    color_for = {stage: COLORS[index % len(COLORS)] for index, stage in enumerate(('preflight', 'analyzer', 'languagetool', 'judge'))}
    points = []
    for row in rows:
        metric = row['metrics']
        invalid_admission = metric['invalid_admission']
        recall = metric['detection_recall']
        gold_unknown = metric.get('result_by_gold', {}).get('unknown', {})
        unknown_total = sum(int(value) for value in gold_unknown.values())
        accepted = metric.get('accepted', {})
        unknown_admitted = int(accepted.get('unknown', 0))
        point = {
            'mode': row['mode'], 'stage': row['stage'], 'axis': row['axis'], 'strength': row['strength'],
            'arrivals': int(metric['n']), 'invalid_admission': invalid_admission,
            'detection_recall': recall, 'accepted': accepted,
            'unknown_gold': {'admitted': unknown_admitted, 'denominator': unknown_total,
                             'admission_rate': _ratio(unknown_admitted, unknown_total)},
            'uncertainty': metric.get('uncertainty'),
        }
        series.append(point)
        if invalid_admission['value'] is None or recall['value'] is None:
            continue
        x = left + plot_width * float(invalid_admission['value'])
        y = top + plot_height * (1 - float(recall['value']))
        color = color_for.get(row['stage'], COLORS[0])
        mode = row['mode']
        if row['axis'] == 'grammaticality':
            body.append(_rect(x - 4.5, y - 4.5, 9, 9, fill='white' if mode == 'shadow' else color, stroke=color, stroke_width=1.6))
        else:
            body.append(_circle(x, y, 4.5, fill='white' if mode == 'shadow' else color, stroke=color, stroke_width=1.6))
        label = f"{mode[0].upper()}:{row['stage']} {row['axis']} {row['strength']}"
        body.append(_txt(x + 7, y - 7, label, size=8, fill=color))
        points.append((x, y))
    body.append(_txt(120, 510, 'Filled = normal; hollow = shadow. Circle = task validity; square = grammaticality.', size=11, fill=MUTED))
    for index, stage in enumerate(color_for):
        body.append(_legend_item(145 + index * 175, 545, color_for[stage], stage))
    _write_chart(destination, 'validation_stage_tradeoff', 'Per-stage detection and admission trade-off',
                 'Each point is a saved mode, stage, axis, and strength row. X is admitted invalid share; Y is stage detection recall.', body,
                 {'points': series}, source, ['metrics.json'],
                 limitations=['Unknown labels are not counted as invalid in either plotted rate; their admitted count and denominator are retained per point.',
                              'Zero-denominator rates are null and are not placed.'])


def _validation_admission(destination, metrics, source):
    rows = [row for row in (metrics.get('residual') or []) if row.get('axis') == 'task_validity']
    body = [_txt(480, 36, 'Validation cascade: admission residual', size=20, anchor='middle', weight='bold'),
            _txt(480, 61, 'Valid non-serving and invalid admission are distinct; accepted unknowns stay visible.', size=12, anchor='middle', fill=MUTED)]
    series = []
    if not rows:
        body.append(_placeholder('No saved task-validity residual metrics; admission panel is unsupported.'))
        _write_chart(destination, 'validation_admission', 'Validation cascade: admission residual',
                     'Final cascade admission metrics are unavailable for this saved run.', body,
                     {'status': 'unsupported', 'reason': 'no_task_validity_residual_metrics', 'points': []}, source,
                     ['metrics.json'], limitations=['No admission metric values are inferred from the stage trace.'])
        return
    left, top, plot_width, plot_height = 105, 95, 750, 330
    body.extend(_grid_axes(left=left, top=top, plot_width=plot_width, plot_height=plot_height,
                           x_label='Valid non-serving (valid not admitted / valid gold)',
                           y_label='Invalid admission (admitted invalid / invalid gold)',
                           x_ticks=[0, .25, .5, .75, 1], y_ticks=[0, .25, .5, .75, 1],
                           x_format=lambda v: f'{v:.0%}', y_format=lambda v: f'{v:.0%}'))
    for index, row in enumerate(rows):
        valid_non_serving = row['valid_non_serving']
        invalid_admission = row['invalid_admission']
        accepted = row.get('accepted', {})
        unknown_gold = row.get('result_by_gold', {}).get('unknown', {})
        unknown_total = sum(int(value) for value in unknown_gold.values())
        unknown_admitted = int(accepted.get('unknown', 0))
        point = {'profile': row.get('profile'), 'valid_non_serving': valid_non_serving,
                 'invalid_admission': invalid_admission, 'attempted': row.get('n'),
                 'accepted': accepted,
                 'unknown_gold': {'admitted': unknown_admitted, 'denominator': unknown_total,
                                  'admission_rate': _ratio(unknown_admitted, unknown_total)},
                 'residual_bounds': row.get('residual_bounds'), 'precision_bounds': row.get('precision_bounds')}
        series.append(point)
        if valid_non_serving['value'] is None or invalid_admission['value'] is None:
            continue
        x = left + plot_width * float(valid_non_serving['value'])
        y = top + plot_height * (1 - float(invalid_admission['value']))
        color = COLORS[index % len(COLORS)]
        body.append(_circle(x, y, 5.5, fill=color))
        unknown = int(accepted.get('unknown', 0))
        label = f"{row.get('profile')} · unknown admitted={unknown}"
        body.append(_txt(x + 8, y - 8, label, size=9, fill=color))
    _write_chart(destination, 'validation_admission', 'Validation cascade: admission residual',
                 'Task-validity admission at each saved cascade profile; each coordinate retains its numerator and denominator.', body,
                 {'points': series}, source, ['metrics.json'],
                 limitations=['Unknown labels are included in all-attempted admission accounting and are not asserted invalid.',
                              'These are descriptive saved-run rates, not independent certification.'])


def _decode_mapping(value, field):
    if value is None:
        return {}
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f'Saved {field} is not valid JSON') from exc
    require(isinstance(value, dict), f'Saved {field} must be an object')
    return value


def _as_nonnegative_float(value, field):
    if value is None:
        return None
    require(not isinstance(value, bool), f'Saved {field} must be numeric')
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Saved {field} must be numeric or null') from exc
    require(math.isfinite(number) and number >= 0, f'Saved {field} must be finite and nonnegative')
    return number


def _as_cost(value):
    if value is None:
        return None
    require(not isinstance(value, bool), 'Saved accrued cost must be numeric')
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError('Saved accrued cost must be numeric or null') from exc
    require(amount.is_finite() and amount >= 0, 'Saved accrued cost must be finite and nonnegative')
    return amount


def _actual_cost(row):
    # Older saved records use accrued_usd; newer normalized records may make its
    # measured status explicit as actual_accrued_usd.
    explicit = row.get('actual_accrued_usd')
    return _as_cost(explicit if explicit is not None else row.get('accrued_usd'))


def _call_groups(calls):
    groups = defaultdict(list)
    for row in calls:
        component = str(row.get('component') or 'unspecified_component')
        source = str(row.get('source') or 'unknown_source')
        mode = str(row.get('evaluation_mode') or 'unspecified_mode')
        billing = str(row.get('billing_kind') or 'unknown_billing')
        groups[(component, source, mode, billing)].append(row)
    return groups


def _call_series(calls):
    result = []
    for (component, source, mode, billing), rows in sorted(_call_groups(calls).items()):
        outcomes = Counter(str(row.get('outcome') or 'unknown_outcome') for row in rows)
        valid = outcomes.get('completed', 0)
        invalid = outcomes.get('invalid_output', 0)
        returned = valid + invalid
        attempts = len(rows)
        costs = [_actual_cost(row) for row in rows]
        known_costs = [value for value in costs if value is not None]
        known_total = sum(known_costs, Decimal(0))
        if source != 'live':
            cost_reason = 'fixture_or_nonlive_records_are_not_measured_spend'
            measured_total = None
        elif billing != 'metered_api':
            cost_reason = 'billing_kind_is_not_metered_api'
            measured_total = None
        elif len(known_costs) != attempts:
            cost_reason = 'actual_cost_missing_for_some_physical_attempts'
            measured_total = None
        else:
            cost_reason = None
            measured_total = known_total
        cost_per_attempt = measured_total / attempts if measured_total is not None and attempts else None
        usage = [_decode_mapping(row.get('usage'), 'usage') for row in rows]
        token_summary = {}
        for field in ('input_total', 'input_cached', 'input_uncached', 'output_total', 'output_reasoning'):
            values = []
            for record in usage:
                value = record.get(field)
                if value is None:
                    continue
                require(type(value) is int and value >= 0, f'Saved usage.{field} must be a nonnegative integer or null')
                values.append(value)
            token_summary[field] = {'known_calls': len(values), 'physical_attempts': attempts,
                                    'known_sum': sum(values) if values else None,
                                    'mean_known': sum(values) / len(values) if values else None}
        result.append({
            'component': component, 'source': source, 'evaluation_mode': mode, 'billing_kind': billing,
            'physical_attempts': attempts, 'outcomes': dict(sorted(outcomes.items())),
            'schema_valid_outputs': valid, 'schema_invalid_outputs': invalid,
            'returned_output_denominator': returned,
            'output_validity': _ratio(valid, returned, 'no_returned_outputs'),
            'no_output_or_other_outcomes': attempts - returned,
            'known_accrued_usd_attempts': len(known_costs) if source == 'live' else 0,
            'known_accrued_usd_subtotal': str(known_total) if source == 'live' and known_costs else None,
            'saved_nonlive_accrued_values_ignored': len(known_costs) if source != 'live' else 0,
            'measured_cost_type': 'live_metered_accrued_usd' if measured_total is not None else None,
            'measured_accrued_usd_total': str(measured_total) if measured_total is not None else None,
            'measured_cost_per_physical_attempt_usd': float(cost_per_attempt) if cost_per_attempt is not None else None,
            'cost_unsupported_reason': cost_reason,
            'usage_tokens': token_summary,
        })
    return result


def _load_calls(run_path, index):
    if 'llm_calls.parquet' not in index.get('files', {}):
        return []
    rows = pl.read_parquet(run_path / 'llm_calls.parquet').to_dicts()
    for row in rows:
        _decode_mapping(row.get('usage'), 'usage')
        cost = row.get('actual_accrued_usd') if row.get('actual_accrued_usd') is not None else row.get('accrued_usd')
        _as_cost(cost)
        _as_nonnegative_float(row.get('latency_ms'), 'latency_ms')
    return rows


def _call_output_validity(destination, groups, source):
    body = [_txt(480, 36, 'Saved call outcomes and output validity', size=20, anchor='middle', weight='bold'),
            _txt(480, 61, 'Schema-valid output is a format check, not linguistic accuracy or human-verified correctness.', size=12, anchor='middle', fill=MUTED)]
    series = []
    if not groups:
        body.append(_placeholder('No saved call records; output validity is unsupported.'))
        _write_chart(destination, 'llm_output_validity', 'Saved call outcomes and output validity',
                     'Call outcomes are unavailable for this saved run.', body,
                     {'status': 'unsupported', 'reason': 'no_saved_llm_call_records', 'groups': [],
                      'quality_basis': 'schema_valid_outputs / returned_output_attempts',
                      'quality_is_linguistic_accuracy': False}, source,
                     ['llm_calls.parquet', 'metrics.json'], limitations=['No calls or outputs are synthesized from metrics summaries.'])
        return
    label_left, left, top, plot_width, bar_height = 250, 265, 105, 365, 28
    color_valid, color_invalid, color_other = '#4e7957', '#bb5a3c', '#bfc8ce'
    for index, group in enumerate(groups):
        attempts = group['physical_attempts']
        valid = group['schema_valid_outputs']
        invalid = group['schema_invalid_outputs']
        other = group['no_output_or_other_outcomes']
        series.append(group)
        y = top + index * 63
        body.append(_txt(label_left, y + 12, f"{group['component']} · {group['source']}", size=10, anchor='end'))
        body.append(_txt(label_left, y + 26, f"{group['evaluation_mode']} · {group['billing_kind']}", size=9, anchor='end', fill=MUTED))
        if attempts:
            offset = 0
            for count, color in ((valid, color_valid), (invalid, color_invalid), (other, color_other)):
                width = plot_width * count / attempts
                if width:
                    body.append(_rect(left + offset, y, width, bar_height, fill=color, rx=2))
                offset += width
            body.append(_txt(left + plot_width + 10, y + 12, f'valid {valid}/{group["returned_output_denominator"]} outputs; {attempts} attempts', size=10))
            body.append(_txt(left + plot_width + 10, y + 27, f'cost: {group["measured_cost_type"] or group["cost_unsupported_reason"]}', size=9, fill=MUTED))
        else:
            body.append(_txt(left, y + 18, 'No saved attempts', size=11, fill=MUTED))
    legend_y = top + len(groups) * 63 + 18
    body.extend([_rect(left, legend_y - 8, 13, 13, fill=color_valid), _txt(left + 19, legend_y + 3, 'Schema-valid output', size=10),
                 _rect(left + 180, legend_y - 8, 13, 13, fill=color_invalid), _txt(left + 199, legend_y + 3, 'Schema-invalid output', size=10),
                 _rect(left + 385, legend_y - 8, 13, 13, fill=color_other), _txt(left + 404, legend_y + 3, 'No output / other outcome', size=10)])
    height = max(390, legend_y + 65)
    _write_chart(destination, 'llm_output_validity', 'Saved call outcomes and output validity',
                 'Stacked shares of saved physical calls; schema validity is not a linguistic-quality measure.', body,
                 {'groups': series, 'quality_basis': 'completed_schema_valid_outputs / completed_plus_invalid_output_attempts',
                  'quality_is_linguistic_accuracy': False}, source, ['llm_calls.parquet', 'metrics.json'],
                 limitations=['Fixture output validity describes saved fixture responses only.',
                              'Provider errors and other non-output outcomes are separate from returned-output validity.'], height=height)


def _cost_quality(destination, groups, source):
    body = [_txt(480, 36, 'Measured cost and output validity', size=20, anchor='middle', weight='bold'),
            _txt(480, 61, 'Only complete live metered accrued spend is plotted; validity is schema-valid returned output, not linguistic accuracy.', size=11, anchor='middle', fill=MUTED)]
    points = [group for group in groups if group['measured_cost_per_physical_attempt_usd'] is not None and group['output_validity']['value'] is not None]
    if not groups:
        status, reason = 'unsupported', 'no_saved_llm_call_records'
        body.append(_placeholder('No saved call records; measured cost and output validity are unsupported.'))
    elif not points:
        status, reason = 'unsupported', 'no_complete_metered_live_cost_quality_groups'
        body.append(_placeholder('No complete live metered cost-quality groups; fixture equivalents are not measured spend.'))
    else:
        status, reason = 'available', None
    series = {'groups': groups, 'plotted_groups': [group['component'] + ' · ' + group['source'] + ' · ' + group['evaluation_mode'] + ' · ' + group['billing_kind'] for group in points],
              'cost_type': 'live_metered_accrued_usd_per_physical_attempt',
              'quality_basis': 'schema_valid_outputs / returned_output_attempts',
              'quality_is_linguistic_accuracy': False, 'status': status, 'reason': reason}
    if points:
        left, top, plot_width, plot_height = 115, 100, 730, 300
        max_cost = max(float(group['measured_cost_per_physical_attempt_usd']) for group in points)
        x_max = max_cost * 1.15 if max_cost else 1.0
        body.extend(_grid_axes(left=left, top=top, plot_width=plot_width, plot_height=plot_height,
                               x_label='Measured actual accrued USD per physical attempt',
                               y_label='Schema-valid outputs / returned outputs',
                               x_ticks=[0, .25, .5, .75, 1], y_ticks=[0, .25, .5, .75, 1],
                               x_format=lambda tick: f'{tick * x_max:.4g}', y_format=lambda tick: f'{tick:.0%}'))
        for index, group in enumerate(points):
            x = left + plot_width * float(group['measured_cost_per_physical_attempt_usd']) / x_max
            y = top + plot_height * (1 - float(group['output_validity']['value']))
            color = COLORS[index % len(COLORS)]
            body.append(_circle(x, y, 6, fill=color))
            label = f"{group['component']} · {group['source']} · {group['evaluation_mode']}"
            body.append(_txt(x + 8, y - 8, label, size=10, fill=color))
        body.append(_txt(480, 490, 'Denominator details, outcome classes, usage summaries, and unsupported fixture groups are in the sidecar.', size=11, anchor='middle', fill=MUTED))
    _write_chart(destination, 'llm_cost_quality', 'Measured cost and output validity',
                 'Measured live metered actual accrued cost per physical attempt versus structured-output validity.', body,
                 series, source, ['llm_calls.parquet', 'metrics.json'],
                 limitations=['Fixture accrued_usd values and fixture_equivalent_usd are never treated as measured spend.',
                              'Schema validity is not a gold-scored diagnosis, task-validity judgment, grammaticality judgment, or linguistic accuracy.'])


def _latency(destination, calls, groups, source):
    body = [_txt(480, 36, 'Saved physical-call latency distributions', size=20, anchor='middle', weight='bold'),
            _txt(480, 61, 'Empirical CDFs from saved latency_ms; fixture timing is local replay timing, not provider latency.', size=11, anchor='middle', fill=MUTED)]
    series = []
    for group_key, group_rows in sorted(_call_groups(calls).items()):
        component, call_source, mode, billing = group_key
        values = sorted(value for value in (_as_nonnegative_float(row.get('latency_ms'), 'latency_ms') for row in group_rows) if value is not None)
        missing = len(group_rows) - len(values)
        series.append({'component': component, 'source': call_source, 'evaluation_mode': mode, 'billing_kind': billing,
                       'physical_attempts': len(group_rows), 'known_latency_count': len(values), 'missing_latency_count': missing,
                       'latency_ms': values,
                       'distribution_ms': {'min': values[0] if values else None, 'p50': _quantile(values, .5),
                                           'p95': _quantile(values, .95), 'p99': _quantile(values, .99),
                                           'max': values[-1] if values else None}})
    available = [row for row in series if row['latency_ms']]
    chart_height = 560
    if not calls:
        status, reason = 'unsupported', 'no_saved_llm_call_records'
        body.append(_placeholder('No saved call records; latency is unsupported.'))
    elif not available:
        status, reason = 'unsupported', 'no_known_latency_ms_values'
        body.append(_placeholder('Saved calls have no known latency_ms values.'))
    else:
        status, reason = 'available', None
        left, top, plot_width, plot_height = 110, 100, 730, 300
        max_latency = max(row['latency_ms'][-1] for row in available)
        x_max = max_latency * 1.08 if max_latency else 1.0
        body.extend(_grid_axes(left=left, top=top, plot_width=plot_width, plot_height=plot_height,
                               x_label='Physical-attempt latency (ms)', y_label='Empirical cumulative fraction',
                               x_ticks=[0, .25, .5, .75, 1], y_ticks=[0, .25, .5, .75, 1],
                               x_format=lambda tick: f'{tick * x_max:.4g}', y_format=lambda tick: f'{tick:.0%}'))
        for index, row in enumerate(available):
            color = COLORS[index % len(COLORS)]
            values = row['latency_ms']
            points = [(left, top + plot_height)]
            for rank, latency in enumerate(values, 1):
                x = left + plot_width * latency / x_max
                y = top + plot_height * (1 - rank / len(values))
                points.append((x, y))
            body.append(_path(points, stroke=color, width=2))
            label = f"{row['component']} · {row['source']} · {row['evaluation_mode']} · {row['billing_kind']} (n={len(values)})"
            body.append(_legend_item(120, 490 + index * 22, color, label))
        body.append(_txt(480, 490 + len(available) * 22 + 15, 'Sidecar retains sorted observed values, missing counts, and interpolated quantiles.', size=11, anchor='middle', fill=MUTED))
        chart_height = max(560, 490 + len(available) * 22 + 60)
    _write_chart(destination, 'llm_latency', 'Saved physical-call latency distributions',
                 'Empirical cumulative distributions of saved physical-call latency values.', body,
                 {'groups': series, 'distribution': 'empirical_cdf', 'latency_field': 'latency_ms',
                  'status': status, 'reason': reason}, source,
                 ['llm_calls.parquet', 'metrics.json'],
                 limitations=['Fixture latency is time spent in the saved fixture transport path, not a live-provider latency estimate.',
                              'Missing latency values are counted but not imputed.'], height=chart_height)


def render(path: Path):
    """Render plots only from a verified saved run; never opens source datasets."""
    path = Path(path)
    manifest = verify_artifacts(path)
    index = json.loads((path / 'artifact_index.json').read_text(encoding='utf8'))
    require('metrics.json' in index.get('files', {}), 'Saved run has no metrics.json')
    metrics = json.loads((path / 'metrics.json').read_text(encoding='utf8'))
    destination = path.parent / (path.name + '-figures')
    destination.mkdir(parents=True, exist_ok=False)
    source = _source_factory(path, manifest, index)

    _diagnosis_panels(destination, metrics, source)

    stage_rows = []
    scored_rows = []
    if 'stage_results.parquet' in index.get('files', {}):
        stage_rows = pl.read_parquet(path / 'stage_results.parquet').to_dicts()
    scored_saved = 'scored_stages.parquet' in index.get('files', {})
    if scored_saved:
        scored_rows = pl.read_parquet(path / 'scored_stages.parquet').to_dicts()
    _validation_flow(destination, stage_rows, scored_rows, source, scored_saved=scored_saved)
    _stage_tradeoff(destination, metrics, source)
    _validation_admission(destination, metrics, source)

    calls = _load_calls(path, index)
    groups = _call_series(calls)
    _call_output_validity(destination, groups, source)
    _cost_quality(destination, groups, source)
    _latency(destination, calls, groups, source)
    return destination
