"""Freeze attempted IDs and route trees before any evaluation transport dispatch."""
from __future__ import annotations

from collections import Counter, defaultdict
from delearn.domain.contracts import SKILLS, require
from delearn.repro import digest
from .transport import tree_commitment


def choose_panel(selection_rows, routes, *, cap_micro_usd, seed=424242, pairs_per_skill=50):
    """Selection metadata only: ID, pair, cluster and stratum, never predictions.

    Missing support blocks the registered design. The returned inventory is not
    relabeled a smaller common panel, and all available selected IDs remain saved.
    """
    pairs = defaultdict(dict)
    for row in selection_rows:
        require(set(row) == {'example_id', 'pair_id', 'skill', 'variant', 'cluster'}, 'Unexpected selection metadata')
        require(row['skill'] in SKILLS and row['variant'] in {'clean', 'corrupted'}, 'Primary paired strata only')
        key = (row['skill'], row['pair_id'])
        require(row['variant'] not in pairs[key], 'Duplicate pair variant')
        pairs[key][row['variant']] = row
    selected, counts = [], {}
    for skill in SKILLS:
        available = [p for (s, _), p in pairs.items() if s == skill and set(p) == {'clean', 'corrupted'}]
        available.sort(key=lambda p: digest([seed, skill, p['clean']['pair_id']]))
        chosen = available[:pairs_per_skill]
        counts[skill] = {'available_pairs': len(available), 'selected_pairs': len(chosen), 'required_pairs': pairs_per_skill}
        for p in chosen:
            require(p['clean']['cluster'] == p['corrupted']['cluster'], 'Pair crosses clusters')
            selected.extend([p['clean']['example_id'], p['corrupted']['example_id']])
    require(len(selected) == len(set(selected)), 'Duplicate selected ID')
    # Deterministic stratified repeat subset: 10% of each clean/error stratum.
    repeats = []
    selected_set = set(selected)
    for skill in SKILLS:
        for variant in ('clean', 'corrupted'):
            ids = [r['example_id'] for p in pairs.values() for r in p.values() if r['skill'] == skill and r['variant'] == variant and r['example_id'] in selected_set]
            ids.sort(key=lambda x: digest([seed, 'repeat', x]))
            repeats.extend(ids[:pairs_per_skill // 10])
    requests = len(selected) + 2*len(repeats)
    commitment = sum(tree_commitment(route, requests) for route in routes.values())
    short = any(c['selected_pairs'] < pairs_per_skill for c in counts.values())
    reasons = (['insufficient_registered_stratum_support'] if short else []) + (['full_attempt_tree_exceeds_budget'] if commitment > cap_micro_usd else [])
    body = {'schema_version': '1.0', 'seed': seed, 'example_ids': selected, 'repeat_ids': repeats,
            'counts': counts, 'required_inputs': 2*pairs_per_skill*len(SKILLS),
            'route_snapshots': {k:v.model_dump(mode='json') for k,v in routes.items()},
            'commitment_micro_usd': commitment, 'maximum_physical_attempts': requests*6*len(routes),
            'status': 'blocked' if reasons else 'frozen', 'reasons': reasons,
            'selection': 'stratified_sha256_matched_pairs',
            'confirmatory_family': ['dictionary_minus_spacy_full_synthetic', 'dictionary_minus_frozen_llm_common_panel'],
            'low_support_policy': 'descriptive_only_no_padding_no_confirmatory_claim'}
    return {**body, 'panel_sha256': digest(body)}


def execution_order(panel, route_names, block_size=14):
    require(block_size > 0 and bool(route_names), 'Nonempty route block')
    rows = []
    ids = panel['example_ids']
    for start in range(0, len(ids), block_size):
        order = sorted(route_names, key=lambda r: digest([panel['seed'], start, r]))
        for r in order:
            for example_id in ids[start:start+block_size]: rows.append((r, example_id, 0))
    for replicate in (1,2):
        for example_id in panel['repeat_ids']:
            for r in sorted(route_names, key=lambda r: digest([panel['seed'], replicate, example_id, r])):
                rows.append((r, example_id, replicate))
    return rows


def verify_panel(panel):
    body = {k:v for k,v in panel.items() if k != 'panel_sha256'}
    require(digest(body) == panel['panel_sha256'], 'Frozen panel changed')
    require(panel['status'] == 'frozen', 'Registered comparison blocked; do not shrink panel')
    require(set(panel['repeat_ids']) <= set(panel['example_ids']), 'Repeats outside panel')
    require(len(panel['example_ids']) == panel['required_inputs'], 'Incomplete registered panel')
