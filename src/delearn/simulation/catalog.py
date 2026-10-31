"""Frozen training-only lexical catalog and explicit replayable warm observations."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import polars as pl

from delearn.data.duolingo import parse_lexeme
from delearn.data.resolution import documented_tag_map
from delearn.domain.boundaries import contract_hash
from delearn.domain.contracts import AnswerKey, Constraint, Morph, Span, UnitRef
from delearn.domain.kinds import CURRENT as KINDS
from delearn.domain.task import task_from_key
from delearn.learning.forecast import Candidate
from delearn.learning.predictor import FrozenHLR, UnitEncoding
from delearn.repro import digest, load_json, save_json, sha256
from delearn.simulation.artifacts import finish, registration, require_registration, verify

DAY_MS = 86_400_000
ORIGIN_MS = 10_000 * DAY_MS  # Abstract positive origin; warm observations precede day zero.
TAG_VALUES = {
    'gender:m': ('gender', 'Masc'), 'gender:f': ('gender', 'Fem'), 'gender:nt': ('gender', 'Neut'),
    'number:sg': ('number', 'Sing'), 'number:pl': ('number', 'Plur'),
    'person:p1': ('person', 1), 'person:p2': ('person', 2), 'person:p3': ('person', 3),
    'case:nom': ('case', 'Nom'), 'case:acc': ('case', 'Acc'), 'case:dat': ('case', 'Dat'), 'case:gen': ('case', 'Gen'),
    'tense:pri': ('tense', 'Pres'),
}


def hash_order(value, seed):
    return hashlib.sha256(f'{seed}|{value}'.encode()).hexdigest(), str(value)


def lexical_record(raw: str, tags: dict) -> dict | None:
    parsed = parse_lexeme(raw, tags)
    if not parsed.surface or not parsed.lemma or parsed.pos is None or '|' in parsed.lemma:
        return None
    values = {TAG_VALUES[t][0]: TAG_VALUES[t][1] for t in parsed.known_morph_tags if t in TAG_VALUES}
    if parsed.pos == 'n' and 'gender' in values:
        pos, skill = 'NOUN', 'noun_gender'
    elif parsed.pos in {'vblex', 'vbser', 'vbhaver', 'vbmod', 'vaux'} and all(k in values for k in ('tense', 'person', 'number')):
        pos, skill = ('VERB' if parsed.pos in {'vblex', 'vbmod'} else 'AUX'), 'praesens_form'
        values['verb_form'] = 'Fin'
    else:
        return None
    simulated = KINDS.slot(skill).simulator
    morph = Morph(pos=pos, **values)
    form_id = 'lexical.' + digest(raw)[:20] + '.v1'
    lemma_id = f'de:{pos}:{parsed.lemma}'
    unit = UnitRef(unit_id=lemma_id + '|' + form_id, lemma_id=lemma_id, lemma=parsed.lemma, form_id=form_id, form=morph)
    mapping = {f'{TAG_VALUES[t][0]}:{TAG_VALUES[t][1]}': t for t in parsed.known_morph_tags if t in TAG_VALUES}
    mapping.update({'source_' + t: t for t in parsed.known_morph_tags if t not in TAG_VALUES})
    encoding = UnitEncoding(unit=unit, lexeme_key='de:' + raw,
                            model_lemma_id=json.dumps(['de', parsed.pos, parsed.lemma], ensure_ascii=False, separators=(',', ':')),
                            tags=mapping)
    identifier = 'lexical-' + digest(raw)[:20]
    constraint = Constraint(constraint_id=identifier + '-assessment', skill=skill, kind=KINDS.slot(skill).constraint_kind,
                            target_lemma_id=lemma_id, lookup_lemma_ids=[lemma_id],
                            assessed_feature_names=list(simulated.assessed_features),
                            expected_cells=[identifier + '-cell'], expected_morph=morph, fixed_context_spans=[],
                            construction=simulated.construction, evidence_sources=[])
    key = AnswerKey(key_id=identifier + '-key', exercise_id=identifier, revision=1,
                    canonical_sentence=parsed.surface, gap_span=Span(start=0, end=len(parsed.surface)),
                    canonical_answer=parsed.surface, accepted_answers=[parsed.surface], accepted_cell_ids=constraint.expected_cells,
                    target_units=[unit], tested_constraints=[constraint], incidental_skills=[], distractors=[],
                    dictionary_manifest_sha256=digest(['source-lexical-form', raw]), contract_sha256='0' * 64)
    key = key.model_copy(update={'contract_sha256': contract_hash(key)})
    candidate = Candidate.from_task(task_from_key(key, skill))
    return dict(raw=raw, stratum='noun' if pos == 'NOUN' else 'verb',
                encoding=encoding.model_dump(mode='json'), key=key.model_dump(mode='json'), candidate=candidate.model_dump(mode='json'))


def round_robin(records: list[dict], count: int, seed: int) -> list[dict]:
    grouped = defaultdict(list)
    for record in records:
        grouped[record['encoding']['unit']['lemma_id']].append(record)
    # Multiple forms per lemma: take a second form before introducing more lemmas.
    lemmas = sorted(grouped, key=lambda s: hash_order(s, seed))
    result = []
    for lemma in lemmas:
        forms = sorted(grouped[lemma], key=lambda r: hash_order(r['raw'], seed))
        result.extend(forms[:min(2, count-len(result))])
        if len(result) == count:
            return result
    for lemma in lemmas:
        for record in sorted(grouped[lemma], key=lambda r: hash_order(r['raw'], seed))[2:]:
            result.append(record)
            if len(result) == count:
                return result
    raise ValueError('Insufficient eligible training-only lexical forms')


def build_catalog(path: Path, fit_dir: Path) -> None:
    verify(fit_dir)
    require_registration(fit_dir)
    source = fit_dir / 'simulator' / 'train.parquet'
    frame = pl.read_parquet(source)
    tags = documented_tag_map()
    records = [lexical_record(raw, tags) for raw in sorted(frame['lexeme_string'].unique())]
    replayable_raw = set(frame.filter(pl.col('history_seen').is_between(1, 30) &
                                      pl.col('delta').is_between(0, 3650*86400))['lexeme_string'])
    records = [r for r in records if r is not None and r['raw'] in replayable_raw]
    seed = registration()['catalog_seed']
    selected = sum((round_robin([r for r in records if r['stratum'] == s], count, seed)
                    for s, count in (('verb', 200), ('noun', 300))), [])
    raw_set = {r['raw'] for r in selected}
    eligibility = frame.with_columns(pl.when(~pl.col('lexeme_string').is_in(list(raw_set))).then(pl.lit('outside_catalog'))
        .when(pl.col('history_seen') < 1).then(pl.lit('nonpositive_history'))
        .when(pl.col('history_seen') > 30).then(pl.lit('history_above_30'))
        .when((pl.col('delta') < 0) | (pl.col('delta') > 3650*86400)).then(pl.lit('lag_outside_0_to_3650_days'))
        .otherwise(pl.lit('eligible')).alias('warm_status'))
    exclusions = eligibility.group_by('warm_status').len().sort('warm_status')
    exclusions.write_parquet(path / 'exclusions.parquet')
    pool = eligibility.filter(pl.col('warm_status') == 'eligible').select(
        'source_row_id', 'user_id', 'lexeme_string', 'history_correct', 'history_seen', 'delta').sort('lexeme_string', 'source_row_id')
    if set(pool['lexeme_string']) != raw_set:
        raise ValueError('A catalog unit has no replayable training-only warm source')
    pool.write_parquet(path / 'warm_pool.parquet')
    save_json(path / 'catalog.json', selected)
    forms = Counter(r['encoding']['unit']['lemma_id'] for r in selected)
    save_json(path / 'catalog_summary.json', dict(units=len(selected), lemmas=len(forms),
        lemmas_with_multiple_forms=sum(v > 1 for v in forms.values()), stratum_counts=dict(Counter(r['stratum'] for r in selected)),
        mapped_tags=sorted({tag for r in selected for tag in r['encoding']['tags'].values()}),
        key_scope='Synthetic isolated lexical-form recall keys, checked against parsed training source identities; not natural-language exercises or independently dictionary-certified grammar.',
        warm_pool_rows=pool.height, warm_exclusions=exclusions.to_dicts(), source_sha256=sha256(source)))
    finish(path, fit_manifest_sha256=sha256(fit_dir / 'manifest.json'))


def load_catalog(path: Path):
    records = load_json(path / 'catalog.json')
    encodings = [UnitEncoding.model_validate_json(json.dumps(r['encoding'], ensure_ascii=False)) for r in records]
    keys = [AnswerKey.model_validate_json(json.dumps(r['key'], ensure_ascii=False)) for r in records]
    candidates = [Candidate.model_validate_json(json.dumps(r['candidate'])) for r in records]
    return records, encodings, keys, candidates


def load_predictor(fit_dir: Path, role: str, encodings: list[UnitEncoding], *, monotone: bool = False) -> FrozenHLR:
    from delearn.knowledge.artifacts import OptimizerStatus
    directory = fit_dir / role
    model = load_json(directory / 'model.json')
    expected_family = {'simulator': 'hlr_counts', 'scheduler': 'hlr_history_monotone' if monotone else 'hlr_history'}.get(role)
    if expected_family is None or model.get('schema') != 'simulation-hlr-v1' or model.get('role') != role or model.get('family') != expected_family:
        raise ValueError('Simulation role and fitted feature family differ')
    status = OptimizerStatus.model_validate_json(json.dumps(model['optimizer']))
    if not status.accepted or not model['selected_on_validation'] or sha256(directory / 'coefficients.npy') != model['coefficients_sha256']:
        raise ValueError('Unaccepted or changed simulation coefficients')
    coefficients = np.load(directory / 'coefficients.npy', allow_pickle=False)
    if coefficients.dtype != np.float64 or coefficients.shape != (len(model['feature_names']),):
        raise ValueError('Invalid simulation parameter array')
    if monotone:
        from delearn.knowledge.history import check_signs
        check_signs(model['feature_names'], coefficients)
    return FrozenHLR(tuple(model['feature_names']), tuple(float(x) for x in coefficients), encodings,
                     model_sha256=sha256(directory / 'model.json'))


def warm_observations(records: list[dict], pool: dict[str, list[dict]], seed: int, learner: int, cold: bool):
    from delearn.simulation.randomness import uniform
    ordered = sorted(records, key=lambda r: hash_order(r['encoding']['unit']['unit_id'], f'{seed}|{learner}|catalog-order'))
    events, sources = [], []
    if not cold:
        for record in ordered[:50]:
            unit = record['encoding']['unit']['unit_id']
            choices = pool[record['raw']]
            row = choices[min(len(choices)-1, int(uniform(seed, learner, unit, 0, 'initial_source')*len(choices)))]
            count, correct = row['history_seen'], row['history_correct']
            # The count multiset is source-derived; its unknown original ordering
            # is not asserted as observed. Save the constructed explicit history.
            outcomes = sorted([*[(i, True) for i in range(correct)],
                               *[(i+correct, False) for i in range(count-correct)]],
                              key=lambda x: uniform(seed, learner, unit, x[0], 'warm_order'))
            last = ORIGIN_MS - row['delta'] * 1000
            for i, (_, success) in enumerate(outcomes):
                events.append(dict(unit_id=unit, end_ms=last-(count-1-i)*60_000, success=success, warm_ordinal=i))
            sources.append(dict(unit_id=unit, source_row_id=row['source_row_id'], correct=correct, seen=count, lag_seconds=row['delta']))
    events.sort(key=lambda e: (e['end_ms'], e['unit_id'], e['warm_ordinal']))
    return [r['encoding']['unit']['unit_id'] for r in ordered], events, sources
