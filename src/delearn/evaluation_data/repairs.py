"""Phrase-governor repair graph, separate from source annotation geometry."""
from collections import defaultdict

from .common import digest
from . import syntax

CASES = {'aus': 'Dat', 'bei': 'Dat', 'mit': 'Dat', 'nach': 'Dat', 'von': 'Dat', 'zu': 'Dat',
         'für': 'Acc', 'ohne': 'Acc', 'durch': 'Acc', 'gegen': 'Acc', 'um': 'Acc'}
ENDINGS = {'', 'e', 'en', 'er', 'es', 'em', 'n', 's'}


def inflection(original, target):
    """A nominal suffix change, not arbitrary spelling or compound repair."""
    a, b = original.lower(), target.lower()
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return any(a[j:] in ENDINGS and b[j:] in ENDINGS for j in range(2, i + 1))


def clusters(raw, nodes, version):
    # Reconstruction is shared source plumbing, not evaluated diagnosis logic.
    from .merlin import reconstruct
    changed = sorted([n for n in nodes if 'TH1' in n['ann'] and raw[n['left']:n['right']].strip() != n['ann']['TH1'].strip()], key=lambda n: (n['left'], n['right'], n['id']))
    if not changed:
        return [], {}
    try:
        text, offsets = reconstruct(raw, 0, len(raw), nodes)
        doc = syntax.parse(text)
    except (ValueError, KeyError):
        doc, offsets = (), {}
    parents = list(range(len(changed)))
    edges = []
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    token_map = {}
    for n in changed:
        span = offsets.get((n['left'], n['right']))
        token_map[n['id']] = [t for t in doc if span and span[0] <= t.idx and t.idx + len(t) <= span[1]]
    def tokens(n):
        return token_map[n['id']]
    def original(n):
        return raw[n['left']:n['right']].strip()
    def nominal_head(token):
        if token.pos_ in {'DET', 'ADJ'} and token.dep_ == 'nk' and token.head.pos_ in {'NOUN', 'PROPN'}:
            return token.head
        if token.pos_ in {'NOUN', 'PROPN'}:
            return token
        return None
    def nominal_change(n, token):
        return (not original(n) and token.pos_ == 'DET') or inflection(original(n), n['ann']['TH1']) or (token.pos_ == 'DET' and original(n).lower() in {'der', 'die', 'das', 'den', 'dem', 'des', 'ein', 'eine', 'einer', 'einem', 'einen', 'eines'})
    def prep_change(n, token):
        old = original(n).lower()
        return token.pos_ == 'ADP' and token.text.lower() in CASES and (not old or old in CASES and CASES[old] != CASES[token.text.lower()])
    for j, b in enumerate(changed):
        for i, a in enumerate(changed[:j]):
            reason = None
            for x in tokens(a):
                for y in tokens(b):
                    if x.sent != y.sent:
                        continue
                    hx, hy = nominal_head(x), nominal_head(y)
                    if hx is not None and hx == hy and nominal_change(a, x) and nominal_change(b, y):
                        reason = 'same_nominal_head_inflection'
                    for prepn, prep, depn, dep in ((a, x, b, y), (b, y, a, x)):
                        head = nominal_head(dep)
                        contractions = {'im': 'in', 'am': 'an', 'zum': 'zu', 'zur': 'zu', 'beim': 'bei', 'vom': 'von'}
                        if contractions.get(original(prepn).lower()) == prep.text.lower() and prep.pos_ == 'ADP' and dep.pos_ == 'DET' and not original(depn) and head is not None and head.head == prep:
                            reason = 'contraction_determiner_reconstruction'
                        if not original(prepn) and not original(depn) and prep.text == 'zu' and prep.dep_ == 'pm' and dep.text == 'es' and prep.head.head == dep and prep.head.dep_ == 're':
                            reason = 'chosen_infinitival_complement_reconstruction'
                        if prep_change(prepn, prep) and head is not None and head.head == prep and head.dep_ in {'nk', 'op'} and nominal_change(depn, dep):
                            reason = 'changed_preposition_case_government'
                    for vn, verb, dn, dep in ((a, x, b, y), (b, y, a, x)):
                        if dep.head != verb:
                            continue
                        if syntax.verbal_complement(verb, dep):
                            reason = 'auxiliary_verbal_complement'
                        elif dep.dep_ == 'sb' and verb.pos_ in {'AUX', 'VERB'} and original(dn) and (dep.pos_ == 'PRON' or nominal_change(dn, dep)):
                            reason = 'subject_finite_agreement'
                        elif dep.dep_ in {'oa', 'da'} and verb.pos_ == 'VERB' and not original(vn) and not original(dn):
                            reason = 'inserted_predicate_argument_reconstruction'
                    if reason:
                        break
                if reason:
                    break
            if reason:
                parents[root(j)] = root(i)
                edges.append({'from': a['id'], 'to': b['id'], 'reason': reason, 'evidence_status': 'possible_chosen_reconstruction' if reason == 'chosen_infinitival_complement_reconstruction' else 'construction_rule', 'evidence_layer': 'reconstructed_th1_dependency'})
    groups = defaultdict(list)
    for i, n in enumerate(changed):
        groups[root(i)].append(n)
    units, by_anchor = [], {}
    for group in groups.values():
        ids = sorted(n['id'] for n in group)
        unit = {'repair_unit_id': digest(ids), 'anchor_ids': ids,
                'source_span': {'start': min(n['left'] for n in group), 'end': max(n['right'] for n in group)},
                'dependency_edges': [e for e in edges if e['from'] in ids and e['to'] in ids],
                'rule_version': version, 'dependency_evidence': 'parsed_th1' if doc else 'unresolved_reconstruction'}
        units.append(unit)
        for n in group:
            by_anchor[n['id']] = unit
    return units, by_anchor
