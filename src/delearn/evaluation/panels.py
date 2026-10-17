"""Freeze attempted IDs and route trees before any evaluation transport dispatch."""
from __future__ import annotations

from collections import defaultdict
from delearn.domain.contracts import SKILLS, require
from delearn.repro import digest
from .records import BROAD
from .transport import tree_commitment

CONFIRMATORY_SKILLS = tuple(s for s in SKILLS if s != 'passive_aux')


def repeat_subset(selected_rows, seed=424242):
    """Hamilton apportionment: nearest 10% overall, proportional within strata.

    Integer strata cannot always provide exactly 10%. Largest fractional
    remainders receive the remaining places; hash ties do not depend on outputs.
    """
    strata = defaultdict(list)
    for row in selected_rows:
        strata[(row['skill'], row['variant'])].append(row['example_id'])
    target = (len(selected_rows) + 5) // 10
    counts = {k: len(v)//10 for k,v in strata.items()}
    order = sorted(strata, key=lambda k: (-(len(strata[k]) % 10), digest([seed, 'repeat-stratum', k])))
    for key in order[:target-sum(counts.values())]: counts[key] += 1
    repeats = []
    for key in sorted(strata):
        ids = sorted(strata[key], key=lambda x: digest([seed, 'repeat', x]))
        repeats.extend(ids[:counts[key]])
    return repeats


def choose_panel(selection_rows, routes, *, cap_micro_usd, seed=424242, pairs_per_skill=50, dataset='synthetic'):
    """Six fixed-size strata; all realized passive or MERLIN pairs are descriptive.

    Only selection metadata is consumed, never predictions. No padding,
    duplication, fallback or support-dependent confirmatory family is allowed.
    """
    require(dataset in {'synthetic','merlin'}, 'Unknown panel dataset')
    require(type(pairs_per_skill) is int and pairs_per_skill > 0, 'Positive pair quota required')
    fixed = SKILLS if dataset=='synthetic' else BROAD
    pairs = defaultdict(dict); seen=set()
    for row in selection_rows:
        require(set(row) == {'example_id', 'pair_id', 'skill', 'variant', 'cluster'}, 'Unexpected selection metadata')
        require(row['skill'] in fixed and row['variant'] in {'clean', 'corrupted'}, 'Primary paired strata only')
        require(row['example_id'] not in seen, 'Duplicate selection ID'); seen.add(row['example_id'])
        key=(row['skill'],row['pair_id'])
        require(row['variant'] not in pairs[key], 'Duplicate pair variant')
        pairs[key][row['variant']]=row
    require(all(set(p)=={'clean','corrupted'} for p in pairs.values()), 'Incomplete matched pair')
    selected_rows=[]; counts={}
    for skill in fixed:
        available=[p for (s,_),p in pairs.items() if s==skill]
        available.sort(key=lambda p:digest([seed,skill,p['clean']['pair_id']]))
        quota=pairs_per_skill if dataset=='synthetic' and skill in CONFIRMATORY_SKILLS else None
        chosen=available[:quota] if quota is not None else available
        counts[skill]={'available_pairs':len(available),'selected_pairs':len(chosen),'required_pairs':quota,
                       'inference':'confirmatory_scope' if quota is not None else 'descriptive_only'}
        for p in chosen:
            require(p['clean']['cluster']==p['corrupted']['cluster'], 'Pair crosses clusters')
            selected_rows.extend([p['clean'],p['corrupted']])
    selected=[r['example_id'] for r in selected_rows]
    repeats=repeat_subset(selected_rows,seed)
    requests=len(selected)+2*len(repeats)
    commitment=sum(tree_commitment(route,requests) for route in routes.values())
    short=any(c['required_pairs'] is not None and c['selected_pairs']<c['required_pairs'] for c in counts.values())
    reasons=(['insufficient_confirmatory_stratum_support'] if short else []) + (['empty_realized_panel'] if not selected else []) + (['full_attempt_tree_exceeds_budget'] if commitment>cap_micro_usd else [])
    body={'schema_version':'2.0','dataset':dataset,'seed':seed,'example_ids':selected,'repeat_ids':repeats,
          'strata':{r['example_id']:r['skill'] for r in selected_rows},
          'counts':counts,'required_inputs':len(selected),'realized_inputs':len(selected),
          'confirmatory_required_inputs':2*pairs_per_skill*len(CONFIRMATORY_SKILLS) if dataset=='synthetic' else 0,
          'route_snapshots':{k:v.model_dump(mode='json') for k,v in routes.items()},
          'commitment_micro_usd':commitment,'maximum_physical_attempts':requests*6*len(routes),
          'status':'blocked' if reasons else 'frozen','reasons':reasons,
          'selection':'stratified_sha256_matched_pairs_realized_descriptive_strata',
          'repeat_policy':'nearest_ten_percent_hamilton_stratified_hash_ties',
          'confirmatory_skills':list(CONFIRMATORY_SKILLS) if dataset=='synthetic' else [],
          'confirmatory_family':['dictionary_minus_spacy_six_skill','dictionary_minus_frozen_llm_six_skill'] if dataset=='synthetic' else [],
          'low_support_policy':'passive_and_merlin_descriptive_only_no_padding'}
    return {**body,'panel_sha256':digest(body)}


def execution_order(panel, route_names, block_size=14):
    require(block_size > 0 and bool(route_names), 'Nonempty route block')
    rows=[]; ids=panel['example_ids']
    for start in range(0,len(ids),block_size):
        order=sorted(route_names,key=lambda r:digest([panel['seed'],start,r]))
        for r in order:
            for example_id in ids[start:start+block_size]: rows.append((r,example_id,0))
    for replicate in (1,2):
        for example_id in panel['repeat_ids']:
            for r in sorted(route_names,key=lambda r:digest([panel['seed'],replicate,example_id,r])):
                rows.append((r,example_id,replicate))
    return rows


def verify_panel(panel):
    body={k:v for k,v in panel.items() if k!='panel_sha256'}
    require(digest(body)==panel['panel_sha256'], 'Frozen panel changed')
    require(panel['status']=='frozen', 'Registered comparison blocked; do not shrink panel')
    require(len(panel['example_ids'])==len(set(panel['example_ids'])), 'Duplicate selected ID')
    require(len(panel['repeat_ids'])==len(set(panel['repeat_ids'])) and set(panel['repeat_ids'])<=set(panel['example_ids']), 'Invalid repeat subset')
    require(len(panel['example_ids'])==panel['required_inputs']==panel['realized_inputs'], 'Incomplete realized panel')
