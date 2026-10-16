"""Conservative construction guards, independent of the evaluated methods."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from .common import TOKEN, file_hash, jsonl

RULE_VERSION = 'independent_v3'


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
    # An explicit conventional-utterance exception, not an accidental finite
    # analysis of the interjection Danke as the finite verb danken.
    conventional = bool(re.fullmatch(r'Danke für (?:den|die|das) [^.!?]+!', text))
    return {
        'clause_status': 'conventional_utterance' if conventional else 'finite_clause_evidence' if has_finite else 'fragment_or_unresolved',
        'discourse_sufficiency': 'not_independently_reviewed',
        'register': 'source_unspecified',
        'punctuation': 'editorial_risk' if re.search(r'\s[-–—]\s', text) else 'not_independently_reviewed',
        'whole_sentence_grammar': 'corpus_silver',
    }


def alternate_verb_reading(entry, surface, subject, *, main_clause=True, observed=None):
    """Dump-scoped imperative, agreeing subjunctive or indicative alternative."""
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


def repair_clusters(raw, nodes, finite_surfaces=(), participle_surfaces=()):
    """Phrase-governor closure; legacy surface indexes do not license edges."""
    from .repairs import clusters
    return clusters(raw, nodes, RULE_VERSION)
