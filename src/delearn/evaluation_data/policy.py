"""Conservative construction guards, independent of the evaluated methods."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from .common import TOKEN, digest, file_hash, jsonl

RULE_VERSION = 'independent_v2'


class NounIndex(defaultdict):
    """Construction cells plus every observed noun reading, including aliases."""
    def __init__(self):
        super().__init__(list)
        self.readings = defaultdict(list)
        self.finite_surfaces = set()
        self.verb_readings = defaultdict(list)

    def licenses(self, surface, article, case):
        tag = {'Nom': 'nominative', 'Acc': 'accusative', 'Dat': 'dative'}[case]
        return [c for c in self.readings.get(surface, ())
                if tag in c['tags'] and c['article'] == article.lower()]


def review_quarantine(path: Path | None, output: Path, dataset: str):
    """Freeze supplied non-acceptances; never infer approval of unseen records."""
    rows = []
    if path is not None:
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            if row.get('record_type') == ('synthetic_pair' if dataset == 'tatoeba' else 'merlin_edit'):
                if row.get('verdict') not in {'accept', 'reject', 'uncertain'}:
                    raise ValueError('Unsupported review verdict')
                if row['verdict'] != 'accept':
                    rows.append(row)
    jsonl(output / 'review_quarantine.jsonl', rows)
    return {r['source_record_id'] for r in rows}, file_hash(path) if path else None


def reference_profile(text, nouns):
    words = TOKEN.findall(text)
    has_finite = any(w.lower() in nouns.finite_surfaces for w in words)
    return {
        'clause_status': 'finite_clause_evidence' if has_finite else 'fragment_or_unresolved',
        'discourse_sufficiency': 'not_independently_reviewed',
        'register': 'source_unspecified',
        'punctuation': 'editorial_risk' if re.search(r'\s[-–—]\s', text) else 'not_independently_reviewed',
        'whole_sentence_grammar': 'corpus_silver',
    }


def alternate_verb_reading(entry, surface, subject, *, main_clause=True, observed=None):
    """Any observed mood/number reading that could rescue the slot.

    Main-clause imperatives are conservatively excluded even when their precise
    pragmatics are uncertain. Subjunctive forms agreeing with the real subject
    also prevent a grammar-negative certificate. Enumeration is dump-scoped.
    """
    for c in observed if observed is not None else entry.get('readings', entry['cells']):
        if c['surface'] != surface:
            continue
        tags = set(c['tags'])
        if main_clause and 'imperative' in tags:
            return True
        if {'subjunctive-i', 'subjunctive-ii'} & tags and subject in c['pronouns']:
            return True
        if 'present' in tags and subject in c['pronouns'] and not {'processual-passive', 'statal-passive'} & tags:
            return True
    return False


def accusative_object(words, nouns):
    """Narrow positive evidence against a copular/state-passive reanalysis.

    No semantic guess from an agent phrase or time adverb is used. Ambiguous
    objects and preposition-governed NPs do not supply this certificate.
    """
    preps = {'mit', 'aus', 'bei', 'von', 'zu', 'für', 'ohne', 'durch', 'gegen', 'in', 'an', 'auf', 'über', 'unter', 'neben', 'vor', 'hinter', 'zwischen', 'um'}
    for i, word in enumerate(words[2:-2], 2):
        if word in {'mich', 'dich', 'ihn'}:
            return True
        if word == 'den' and i + 1 < len(words) and words[i - 1].lower() not in preps:
            readings = nouns.licenses(words[i + 1], 'den', 'Acc')
            if readings and not nouns.licenses(words[i + 1], 'den', 'Dat'):
                return True
    return False


def repair_clusters(raw, nodes, finite_surfaces, participle_surfaces=()):
    """Conservative dependency closure over changed source-anchored TH1 units.

    Nearby nominal repairs are joined within a punctuation/finite boundary.
    Clause-level subject, finite-auxiliary and participle changes are joined as
    possible dependencies. These are candidate dependency edges, not a parser's
    claim that every nearby change is necessary. Multi-anchor units are excluded
    from singleton scoring rather than split into manufactured local errors.
    """
    changed = [n for n in nodes if 'TH1' in n['ann'] and raw[n['left']:n['right']].strip() != n['ann']['TH1'].strip()]
    changed.sort(key=lambda n: (n['left'], n['right'], n['id']))
    parents = list(range(len(changed)))
    edges = []
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    pronouns = {'ich', 'du', 'er', 'sie', 'es', 'wir', 'ihr', 'man', 'jemand', 'niemand'}
    function_words = {'mit', 'aus', 'bei', 'von', 'zu', 'für', 'ohne', 'durch', 'gegen', 'in', 'an', 'auf', 'über', 'unter', 'vor', 'nach', 'im', 'am', 'zum', 'zur', 'beim', 'vom', 'der', 'die', 'das', 'den', 'dem', 'des', 'ein', 'eine', 'einer', 'einem', 'einen', 'eines'}
    def nominal(n, words):
        if set(words) & function_words or any(re.fullmatch(r'(?:mein|dein|sein|ihr|unser|euer)(?:e|er|en|em|es)?', w) for w in words):
            return True
        return any(a['left'] == n['left'] and a['right'] == n['right'] and
                   (a['ann'].get('EA_category') in {'G_Morphol_Wrong', 'G_Art', 'G_Prep'} or
                    a['ann'].get('G_Inflect_Inexist_type') == 'noun') for a in nodes)
    for j, b in enumerate(changed):
        for i in range(j - 1, -1, -1):
            a = changed[i]
            between = raw[a['right']:b['left']]
            if re.search(r'[.!?;:,]', between):
                break
            words = TOKEN.findall(between)
            a_words = TOKEN.findall(a['ann']['TH1'].lower())
            b_words = TOKEN.findall(b['ann']['TH1'].lower())
            boundary = any(w in finite_surfaces or w.lower() in {'und', 'oder', 'aber'} for w in words)
            reason = None
            lexical_a = any(w.isalpha() for w in a_words)
            lexical_b = any(w.isalpha() for w in b_words)
            finite_a = any(w in finite_surfaces for w in TOKEN.findall(a['ann']['TH1']))
            finite_b = any(w in finite_surfaces for w in TOKEN.findall(b['ann']['TH1']))
            participle_a = any(w in participle_surfaces for w in a_words)
            participle_b = any(w in participle_surfaces for w in b_words)
            if lexical_a and lexical_b and len(words) <= 5 and not boundary and not (finite_a or finite_b) and (nominal(a, a_words) or nominal(b, b_words)):
                reason = 'possible_nominal_government_or_agreement'
            elif lexical_a and lexical_b and ((set(a_words) & pronouns and finite_b) or (set(b_words) & pronouns and finite_a) or (finite_a and finite_b) or (finite_a and participle_b) or (finite_b and participle_a)):
                reason = 'possible_subject_or_auxiliary_dependency'
            if reason:
                parents[root(j)] = root(i)
                edges.append({'from': a['id'], 'to': b['id'], 'reason': reason})
    groups = defaultdict(list)
    for i, n in enumerate(changed):
        groups[root(i)].append(n)
    units, by_anchor = [], {}
    for group in groups.values():
        ids = sorted(n['id'] for n in group)
        unit = {'repair_unit_id': digest(ids), 'anchor_ids': ids,
                'source_span': {'start': min(n['left'] for n in group), 'end': max(n['right'] for n in group)},
                'dependency_edges': [e for e in edges if e['from'] in ids and e['to'] in ids],
                'rule_version': RULE_VERSION}
        units.append(unit)
        for n in group:
            by_anchor[n['id']] = unit
    return units, by_anchor
