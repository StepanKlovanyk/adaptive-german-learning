"""Auditable extraction decisions, including unannotated and unchanged anchors."""
from collections import Counter

from .common import digest, jsonl, save
from .policy import RULE_VERSION


def export_audit(output, complete, docs, texts, doc_units, all_units, exclusions, retained, index):
    decisions = {(x['text_id'], x['diff_id']): {'status': 'excluded', **x} for x in exclusions}
    for p in retained:
        identity = (p['doc'], p['diff_id'])
        if identity in decisions:
            raise ValueError('Retained edit also excluded')
        decisions[identity] = {'status': 'retained', 'reason': None, 'pair_id': p['id'], 'group': p['group'], 'repair_unit_id': p['repair_unit_id'], 'resolved_annotation_ids': p['annotation_ids']}
    ledger, coverage, pos_scope, morph_scope, subject_scope = [], Counter(), Counter(), Counter(), Counter()
    review_docs = {x['text_id'] for x in complete}
    for doc in sorted(docs):
        raw, nodes = texts[doc], docs[doc]
        targets = [n for n in nodes if 'TH1' in n['ann']]
        annotations = [n for n in nodes if 'EA_category' in n['ann']]
        diffs = [n for n in nodes if 'TH1Diff' in n['ann']]
        for diff in diffs:
            identity = (doc, diff['id'])
            if identity not in decisions:
                raise ValueError('Missing extraction decision')
            d = decisions[identity]
            ledger.append({'edit_id': digest(identity), 'text_id': doc, 'diff_id': diff['id'],
                           'operation': diff['ann']['TH1Diff'], 'rule_version': RULE_VERSION,
                           'source_span': {'start': diff['left'], 'end': diff['right']},
                           'original': raw[diff['left']:diff['right']], **d})
            coverage[(diff['ann']['TH1Diff'], d['status'], d['reason'] or 'retained')] += 1
        # Coverage counts all changed TH1 anchors, not only retained pairs.
        for target in targets:
            if raw[target['left']:target['right']].strip() == target['ann']['TH1'].strip():
                continue
            key = target['ann']['TH1']
            analyses = index[0].get(key, ())
            scope = 'verb' if analyses else 'definite_article' if key.lower() in {'der', 'die', 'das', 'den', 'dem', 'des'} else 'other_or_unresolved'
            pos_scope[scope] += 1
            for _, c in analyses:
                morph_scope[','.join(c['tags'])] += 1
            left = raw.rfind('.', 0, target['left']) + 1
            context = raw[left:target['right']].lower().split()
            subject_scope['overt_pronoun_observed' if set(context) & {'ich', 'du', 'er', 'wir', 'man'} else 'noun_or_unresolved_subject'] += 1
        if doc not in review_docs:
            continue
        review = next(x for x in complete if x['text_id'] == doc)
        _, offsets = reconstruct_text(raw, nodes)
        rows = []
        for target in sorted(targets, key=lambda n: (n['left'], n['right'], n['id'])):
            left, right = target['left'], target['right']
            source = raw[left:right]
            key = target['ann']['TH1']
            exact = [d for d in diffs if (d['left'], d['right']) == (left, right)]
            anns = [a for a in annotations if a['left'] < right and left < a['right']]
            unit = doc_units[doc].get(target['id'])
            ds = [decisions[(doc, d['id'])] for d in exact]
            status = 'retained' if any(d['status'] == 'retained' for d in ds) else 'excluded'
            reason = None if status == 'retained' else ('no_change' if source.strip() == key.strip() else 'no_diff_annotation' if not ds else ds[0]['reason'])
            a, b = offsets[(left, right)]
            rows.append({'edit_id': digest([doc, left, right, source, key]), 'target_anchor_id': target['id'],
                         'source_span': {'start': left, 'end': right}, 'th1_span': {'start': a, 'end': b},
                         'original': source, 'key': key, 'source_annotation_ids': sorted(x['id'] for x in anns),
                         'diff_ids': sorted(d['id'] for d in exact), 'raw_operations': sorted({d['ann']['TH1Diff'] for d in exact}),
                         'target_analyses': [{'lemma': lemma, 'tags': c['tags'], 'source_cell': c['ref']} for lemma, c in index[0].get(key, ())],
                         'resolved_annotation_ids': sorted({a for d in ds for a in d.get('resolved_annotation_ids', [])}),
                         'repair_unit_id': unit['repair_unit_id'] if unit else None,
                         'dependency_edges': unit['dependency_edges'] if unit else [], 'status': status, 'reason': reason,
                         'rule_version': RULE_VERSION, 'acceptability': 'not_independently_certified',
                         'register': 'source_genre_not_a_grammar_proof'})
        review['edit_ledger'] = rows
        review['annotation_ledger'] = []
        for annotation in annotations:
            linked = [r for r in rows if annotation['id'] in r['source_annotation_ids']]
            resolved = [r for r in linked if annotation['id'] in r['resolved_annotation_ids']]
            review['annotation_ledger'].append({
                'annotation_id': annotation['id'], 'category': annotation['ann']['EA_category'],
                'source_span': {'start': annotation['left'], 'end': annotation['right']},
                'linked_edit_ids': [r['edit_id'] for r in linked],
                'resolved_edit_ids': [r['edit_id'] for r in resolved],
                'status': 'retained' if resolved else 'excluded',
                'reason': None if resolved else 'no_atomic_target_anchor' if not linked else
                          'not_resolved_as_retained_cause',
                'linked_exclusion_reasons': sorted({r['reason'] for r in linked if r['reason']}),
                'rule_version': RULE_VERSION})
        review['repair_units'] = [u for u in all_units if u['text_id'] == doc]
        review['warnings'] = ['changed_TH1_without_source_annotations'] if not annotations and any(r['original'].strip() != r['key'].strip() for r in rows) else []
        review['schema_map_artifact'] = 'merlin_schema_map.json'
    jsonl(output / 'extraction_ledger.jsonl', ledger)
    jsonl(output / 'repair_units.jsonl', all_units)
    jsonl(output / 'schema_review_ten_texts.jsonl', complete)
    # Multi-anchor repairs deliberately do not acquire invented grammar labels.
    jsonl(output / 'followup_repair_units.jsonl', [u for doc in sorted(review_docs) for u in all_units if u['text_id'] == doc and len(u['anchor_ids']) > 1][:30])
    save(output / 'coverage_inventory.json', {'by_operation_status_reason': [
        {'operation': op, 'status': status, 'reason': reason, 'count': n} for (op, status, reason), n in sorted(coverage.items())],
        'repair_unit_sizes': dict(Counter(str(len(u['anchor_ids'])) for u in all_units)),
        'changed_anchor_target_scope': dict(sorted(pos_scope.items())),
        'changed_anchor_verb_analysis_tags': dict(sorted(morph_scope.items())),
        'changed_anchor_source_subject_observation': dict(sorted(subject_scope.items())),
        'coverage_caution': 'Observed source context and target inventory scope, not parser-certified POS or corpus recall. Analyses overlap.',
        'category_scope': {'article_case': 'definite DET replacement only; no adjective/noun declension, possessives, contraction or insertion',
                           'verb_form': 'verbal participle with linked auxiliary or finite form with local overt-pronoun controller',
                           'auxiliary': 'auxiliary selection, not agreement'},
        'subject_scope': 'finite form requires local overt unambiguous pronoun; noun subjects are scope exclusions, not correct German',
        'whole_sentence_reference': 'TH1 is not independently certified clean'})


def reconstruct_text(raw, nodes):
    # Static local import avoids an import cycle; no evaluated method is loaded.
    from .merlin import reconstruct
    return reconstruct(raw, 0, len(raw), nodes)
