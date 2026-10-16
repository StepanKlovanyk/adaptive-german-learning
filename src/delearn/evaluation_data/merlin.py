"""MERLIN relANNIS adapter using source character anchors and TH1 only.

Literal table positions are checked against the actual legacy export. No XML
parser, network, TH2, production tagger adapter or diagnosis method is involved.
A pinned dependency parser supplies construction structure, not grammar gold.
"""
from __future__ import annotations

import csv
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

from delearn.domain.contracts import Morph, Span
from .common import TOKEN, cluster_sentences, digest, file_hash, jsonl, new_output, nfc_offsets, order, save, write_dataset
from .records import Certificate, Fact, Label
from . import syntax
from .policy import RULE_VERSION, alternate_verb_reading, repair_clusters, review_quarantine
from .audit import export_audit
from .synthetic import ARTICLES, AUX_FORMS, PREPS, SUBJECTS, load_lexicon

FIELDS = {'TH1', 'TH1Diff', 'TH1Spec', 'sentence', 'EA_category', 'G_Morphol_Wrong_type', 'G_Inflect_Inexist_type', 'G_Art_type', 'G_Verb_compl_type', 'G_Verb_type', 'tok_pos_bohnet', 'tok_lemma_bohnet', 'tok_morph_bohnet'}
DEFINITE = {'der', 'die', 'das', 'den', 'dem', 'des'}
INDEFINITE = {'ein', 'eine', 'einen', 'einem', 'einer', 'eines'}


def overlaps(a, b):
    return a['left'] < b['right'] and b['left'] < a['right']


def table(z, member, width):
    with z.open(member) as f:
        for raw in f:
            row = raw.decode('utf-8', errors='strict').rstrip('\r\n').split('\t')
            if len(row) != width:
                raise ValueError(f'Unexpected relANNIS table width: {member}')
            yield row


def load_archive(path: Path):
    with ZipFile(path) as z:
        roots = [n[:-len('corpus.tab')] for n in z.namelist() if n.endswith('/german/corpus.tab')]
        if len(roots) != 1:
            raise ValueError('Expected one German relANNIS subcorpus')
        root = roots[0]
        if root != 'merlin-relannis-v1.2/german/':
            raise ValueError('Adapter is frozen for MERLIN relANNIS 1.2 only')
        docs = {r[0]: r[1] for r in table(z, root + 'corpus.tab', 6) if r[2] == 'DOCUMENT'}
        texts = {r[1].removesuffix('.text.xml'): r[2] for r in table(z, root + 'text.tab', 3)}
        nodes = {}
        for r in table(z, root + 'node.tab', 13):
            if r[2] in docs and r[3] in {'token_inline', 'inline', 'inline_SLayer'}:
                nodes[r[0]] = {'id': r[0], 'doc': docs[r[2]], 'layer': r[3], 'left': int(r[5]), 'right': int(r[6]), 'ann': {}}
        ann_counts = Counter()
        for r in table(z, root + 'node_annotation.tab', 4):
            if r[0] in nodes and r[2] in FIELDS:
                nodes[r[0]]['ann'][r[2]] = r[3]
                ann_counts[r[2] + '=' + r[3] if r[2] in {'TH1Diff', 'TH1Spec', 'EA_category'} else r[2]] += 1
        by_doc = defaultdict(list)
        for n in nodes.values():
            if n['ann']:
                by_doc[n['doc']].append(n)
        license_members = [n for n in z.namelist() if n.endswith('/LICENSE')]
        if len(license_members) != 1 or 'Attribution-ShareAlike 4.0' not in z.read(license_members[0]).decode('utf-8'):
            raise ValueError('MERLIN license not verified')
        schema = {'release': '1.2', 'encoding': 'utf-8 strict', 'language_root': root, 'members': z.namelist(), 'table_widths': {'corpus.tab': 6, 'text.tab': 3, 'node.tab': 13, 'node_annotation.tab': 4}, 'node_columns': {'id': 0, 'document_ref': 2, 'layer': 3, 'start': 5, 'end': 6}, 'annotation_columns': {'node_ref': 0, 'namespace': 1, 'name': 2, 'value': 3}, 'layers': {'original': 'text.tab source offsets', 'key': 'TH1', 'diff': 'TH1Diff', 'uncertain': 'TH1Spec', 'error': 'EA_category and typed subtype'}, 'annotation_counts': dict(ann_counts), 'documentation': ['https://gitlab.inf.unibz.it/commul/merlin-platform/merlin-relannis/-/raw/v1.2/README.md', 'MERLIN Annotation guidelines: TH1 minimally corrects grammar/orthography; TH2 is not used', 'MERLIN annotation scheme: G_Morphol_Wrong, G_Agr, G_Inflect_Inexist, G_Verb_compl'], 'license': 'CC BY-SA 4.0', 'archive_sha256': file_hash(path), 'german_texts': len(docs)}
    return texts, by_doc, schema


def load_metadata(path: Path):
    with ZipFile(path) as z:
        members = [n for n in z.namelist() if n.endswith('/metadata_ratings_indicators.csv')]
        if len(members) != 1:
            raise ValueError('Metadata member mismatch')
        data = list(csv.DictReader(io.StringIO(z.read(members[0]).decode('utf-8-sig'))))
    return {r['_author_id']: r for r in data if r['_test_language'] == 'German'}


def load_official_th1(path: Path):
    texts = {}
    with ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not name.startswith('merlin-text-v1.2/meta_ltext_THs/german/') or not name.endswith('.txt'):
                continue
            raw = z.read(name).decode('utf-8', errors='strict')
            if 'Target hypothesis 1:' not in raw:
                continue
            value = raw.partition('Target hypothesis 1:')[2].split('----------------', 1)[0].strip()
            if value:
                texts[Path(name).stem] = value
    if not texts:
        raise ValueError('No official MERLIN 1.2 TH1 text sections')
    return texts


def reconstruct(raw: str, left: int, right: int, nodes: list[dict]):
    targets = sorted([n for n in nodes if 'TH1' in n['ann'] and n['left'] >= left and n['right'] <= right], key=lambda n: (n['left'], n['right'], n['id']))
    unique = {}
    for n in targets:
        key = (n['left'], n['right'])
        if key in unique and unique[key]['ann']['TH1'] != n['ann']['TH1']:
            raise ValueError('Conflicting anchored TH1 surfaces')
        unique[key] = n
    position, chunks, offsets = left, [], {}
    for n in unique.values():
        if n['left'] < position:
            raise ValueError('Overlapping anchored TH1 spans')
        chunks.append(raw[position:n['left']])
        value = n['ann']['TH1']
        # Insertions can occupy a whitespace source span. TH1 annotations are
        # token units: never glue inserted words to the next anchored word.
        previous = ''.join(chunks)
        if previous and value and previous[-1].isalnum() and value[0].isalnum():
            chunks.append(' ')
        start = len(''.join(chunks))
        # NULL is a missing table value, not a learner's answer.
        if value == 'NULL':
            raise ValueError('Unresolved TH1 gap')
        chunks.append(value)
        offsets[(n['left'], n['right'])] = (start, start + len(value))
        position = n['right']
    tail = raw[position:right]
    if chunks and tail and ''.join(chunks)[-1:].isalnum() and tail[0].isalnum():
        chunks.append(' ')
    chunks.append(tail)
    return ''.join(chunks), offsets


def target_index(verbs):
    cells, participles = defaultdict(list), defaultdict(set)
    for lemma, entry in verbs.items():
        for c in entry['cells']:
            cells[c['surface']].append((lemma, c))
            if 'participle-2' in c['tags'] and c['surface'] not in {lemma, 'worden'}:
                participles[c['surface']].add(lemma)
    return cells, participles


def map_edit(event, original: str, key: str, sentence: str, verbs, nouns, key_start, index=None):
    """Annotation + independent source-cell scope check, never predicted gold."""
    if index is None:
        index = target_index(verbs)
    cells_by_surface, participles_by_surface = index
    ann = event['ann']; cat = ann.get('EA_category', '')
    a, b = original.lower(), key.lower()
    if a == b or register_variant(original, key, verbs, sentence, key_start, index):
        return None
    local_start = max([m.end() for m in re.finditer(r'[,.;:!?]', sentence[:key_start])] or [0])
    closing = re.search(r'[,.;:!?]', sentence[key_start:])
    local_end = key_start + closing.start() if closing else len(sentence)
    local_words = TOKEN.findall(sentence[local_start:local_end])
    article_annotation = (cat == 'G_Morphol_Wrong' and ann.get('G_Morphol_Wrong_type') in {'gend', 'case'}) or (cat == 'G_Art' and ann.get('G_Art_type') == 'ch') or (cat == 'G_Agr' and a in DEFINITE and b in DEFINITE)
    if article_annotation:
        if (a in DEFINITE and b in DEFINITE) or (a in INDEFINITE and b in INDEFINITE):
            ts = list(TOKEN.finditer(sentence))
            ix = next((i for i, t in enumerate(ts) if t.start() == key_start), None)
            if ix is None or ix + 1 >= len(ts):
                return None
            noun = ts[ix + 1].group()
            possibilities = [(g, case) for case in ('Nom', 'Acc', 'Dat') for g, _ in nouns.get((noun, case), []) if ARTICLES[g][case] == b]
            # Initial adapter retains definite articles only: the noun source
            # supplies those cells directly, without a guessed determiner map.
            if a not in DEFINITE or b not in DEFINITE:
                return None
            if ix > 0 and ts[ix - 1].group().lower() in PREPS:
                case = PREPS[ts[ix - 1].group().lower()]
                possibilities = [(g, c) for g, c in possibilities if c == case]
            elif (token := syntax.at(syntax.parse(sentence), key_start)) is not None and token.head.text == noun and token.dep_ == 'nk' and token.head.dep_ == 'oa' and token.head.head.lemma_ == 'haben':
                possibilities = [(g, c) for g, c in possibilities if c == 'Acc']
            elif ix > 0 and ts[ix - 1].group().lower() == 'an' and ix > 1 and ts[ix - 2].group().lower() == 'interesse':
                # Lexical government of Interesse an + dative; no global
                # two-way-preposition heuristic or edited noun dependency.
                possibilities = [(g, c) for g, c in possibilities if c == 'Dat']
            elif ix == 0 and ix + 2 < len(ts) and ts[ix + 2].group() in {'ist', 'war', 'hat', 'wird', 'bleibt'}:
                possibilities = [(g, c) for g, c in possibilities if c == 'Nom']
            else:
                # "der" also has a genitive reading. A nominative/accusative/
                # dative-only lookup must not falsely certify its case.
                return None
            possibilities = set(possibilities)
            if len(possibilities) == 1:
                gender, case = next(iter(possibilities))
                if nouns.licenses(noun, a, case):
                    return None
                return 'article_case', 'article_form_annotation', Morph(pos='DET', gender=gender, case=case, number='Sing'), noun
        return None
    if cat == 'G_Verb_compl' and ann.get('G_Verb_compl_type') == 'ch':
        pairs = []
        for pronoun in ('ich', 'du', 'er', 'wir', 'ihr'):
            for src in ('haben', 'sein'):
                dst = 'sein' if src == 'haben' else 'haben'
                if a == AUX_FORMS[src][pronoun] and b == AUX_FORMS[dst][pronoun]:
                    pairs.append((pronoun, dst))
        doc = syntax.parse(sentence)
        aux_token = syntax.at(doc, key_start)
        hosts = {lemma for part in doc if syntax.verbal_complement(aux_token, part) for lemma in participles_by_surface.get(part.text, ()) if part.lemma_ == lemma}
        hosts = {lemma for lemma in hosts if len(verbs[lemma]['aux']) == 1}
        if pairs and len(hosts) == 1:
            pronoun, auxiliary = pairs[0]
            if verbs[next(iter(hosts))]['aux'] != {auxiliary}:
                return None
            _, person, number = next(v for v in SUBJECTS.values() if v[0] == pronoun)
            return 'auxiliary', 'annotated_perfect_auxiliary_swap', Morph(pos='AUX', verb_form='Fin', tense='Pres', person=person, number=number, auxiliary=auxiliary), next(iter(hosts))
    if cat not in {'G_Agr', 'G_Inflect_Inexist', 'G_Verb_compl'}:
        return None
    if cat == 'G_Inflect_Inexist' and ann.get('G_Inflect_Inexist_type') != 'verb':
        return None
    if cat == 'G_Verb_compl' and ann.get('G_Verb_compl_type') != 'ch':
        return None
    matches = []
    doc = syntax.parse(sentence)
    key_token = syntax.at(doc, key_start)
    particles = [t.text.lower() for t in doc if t.head == key_token and t.dep_ == 'svp']
    for lemma, c in cells_by_surface.get(key, ()):
        if c.get('particle'):
            if particles != [c['particle']]:
                continue
        elif particles:
            continue
        tags = set(c['tags'])
        if 'participle-2' in tags and key not in {lemma, 'worden'}:
            # A participle homograph does not by itself establish a perfect.
            auxiliaries = {aux for aux, forms in AUX_FORMS.items() if key_token is not None and syntax.verbal_complement(key_token.head, key_token) and key_token.head.text.lower() in set(forms.values())}
            supported_aux = auxiliaries & verbs[lemma]['aux']
            if not supported_aux or (supported_aux == {'sein'} and key in verbs[lemma].get('adjective_surfaces', set())):
                continue
            matches.append((lemma, 'Part', None))
        elif c['pronouns'] and 'present' in tags:
            matches.append((lemma, 'Fin', 'Pres'))
        elif c['pronouns'] and 'past' in tags:
            stem = lemma[:-2] if lemma.endswith('en') else lemma[:-1]
            if not key.startswith(stem):
                matches.append((lemma, 'Fin', 'Past'))
    # An infinitival complement correction is not one of the seven skills.
    # Neither learner POS alone nor edit distance creates a participle label.
    if matches:
        kinds = {(v, t) for _, v, t in matches}
        if len(kinds) == 1 and len({lemma for lemma, _, _ in matches}) == 1:
            form, tense = next(iter(kinds))
            if form == 'Fin':
                # Target surfaces can also be imperatives/subjunctives. Retain
                # a present/past agreement edit only with one overt unambiguous
                # nominative pronoun in the same punctuation-bounded clause.
                local_start = max([m.end() for m in re.finditer(r'[,.;:!?]', sentence[:key_start])] or [0])
                closing = re.search(r'[,.;:!?]', sentence[key_start:])
                local_end = key_start + closing.start() if closing else len(sentence)
                local_words = TOKEN.findall(sentence[local_start:local_end])
                subject_map = {'ich': (1, 'Sing'), 'du': (2, 'Sing'), 'er': (3, 'Sing'), 'wir': (1, 'Plur'), 'man': (3, 'Sing')}
                subjects = {subject_map[w.lower()] for w in local_words if w.lower() in subject_map}
                if len(subjects) != 1:
                    return None
                person, number = next(iter(subjects))
                host = matches[0][0]
                supported_subjects = {(p, n) for c in verbs[host]['cells'] if c['surface'] == key for pr, p, n in SUBJECTS.values() if pr in c['pronouns']}
                if (person, number) not in supported_subjects:
                    return None
            else:
                person, number = None, None
            if cat == 'G_Verb_compl' and form != 'Part':
                return None
            host = matches[0][0]
            if form == 'Fin':
                controllers = [t for t in doc if t.head == key_token and t.dep_ == 'sb' and t.text.lower() in subject_map]
                bound_subject = len(controllers) == 1 and subject_map[controllers[0].text.lower()] == (person, number)
                if not listed_verb_surface(original, verbs[host]) and finite_decompositions(original, host, verbs) == {''} and not bound_subject:
                    # Missing endings need a real target-clause controller,
                    # not merely a pronoun in the punctuation window.
                    return None
                readings = nouns.verb_readings.get(original)
                wrapped = [c for c in verbs[host].get('source_finite_readings', ()) if c['surface'] == original]
                if wrapped:
                    readings = [*(readings if readings is not None else verbs[host].get('readings', verbs[host]['cells'])), *wrapped]
                if bound_subject and person != 2:
                    # A second-person command is not an alternative reading
                    # of a finite predicate with explicit ich/er/man/wir.
                    readings = [c for c in readings if 'imperative' not in c['tags']] if readings is not None else [c for c in verbs[host].get('readings', verbs[host]['cells']) if 'imperative' not in c['tags']]
                if alternate_verb_reading(verbs[host], original, next(pr for pr, p, n in SUBJECTS.values() if (p, n) == (person, number)), main_clause=True, observed=readings):
                    return None
            pos, auxiliary = 'VERB', None
            if form == 'Fin' and host in AUX_FORMS:
                linked = {lemma for part in doc if syntax.verbal_complement(key_token, part) for lemma in participles_by_surface.get(part.text, ()) if host in verbs[lemma]['aux'] and part.lemma_ == lemma}
                if linked:
                    pos, auxiliary = 'AUX', host
            if composite_verb_edit(original, key, host, form, verbs):
                return None
            return 'verb_form', 'annotation_and_target_paradigm_cell', Morph(pos=pos, auxiliary=auxiliary, verb_form=form, tense=tense, person=person, number=number), host
    return None


def listed_verb_surface(surface, entry):
    return surface in entry['surfaces'] or any(c['surface'] == surface for c in entry.get('source_finite_cells', ()))


def finite_decompositions(surface, host, verbs):
    """Declared endings after lemma/observed finite stem allomorphs.

    Empty endings include missing inflection, not an arbitrary spelling edit.
    Modal vowel alternation is licensed only by the same lexical paradigm:
    woll-/will- and müss-/muss- are not generalized vowel substitutions.
    """
    endings = {'e', 'st', 't', 'en', 'et', 'est', 'te', 'test', 'ten', 'tet'}
    stems = {host[:-2] if host.endswith('en') else host[:-1]}
    for cell in [*verbs[host]['cells'], *verbs[host].get('source_finite_cells', ())]:
        if cell['pronouns']:
            stems.add(cell['surface'])
            stems.update(cell['surface'][:-len(e)] for e in endings if cell['surface'].endswith(e))
    return {surface[len(stem):] for stem in stems if stem and surface.startswith(stem) and surface[len(stem):] in endings | {''}}


def composite_verb_edit(original, key, host, form, verbs):
    """Separate raw case/stem repairs from dictionary-supported inflection.

    Known same-paradigm cells and declared endings (including zero) support
    finite substitutions. A bare allomorph still needs subject licensing in
    the mapper; first-person final-e apocope is excluded separately. Approved
    participial affix transformations establish the narrower malformed-form
    family without treating arbitrary stem spelling as inflection.
    """
    if original[:1].isupper() != key[:1].isupper():
        return True
    if listed_verb_surface(original, verbs[host]):
        return False
    if form == 'Part':
        alternatives = {key[2:] if key.startswith('ge') else '',
                        key[:-2] + 't' if key.endswith('en') else '',
                        key[:-1] + 'en' if key.endswith('t') else ''}
        return original not in alternatives
    return not finite_decompositions(original, host, verbs)


def register_variant(original, key, verbs, sentence, key_start, index=None):
    # Only an attested first-person present can license verbal final-e apocope.
    # A possessive/adjective ending is not a register correction.
    if key.lower() != original.lower() + 'e':
        return False
    cells = (index or target_index(verbs))[0].get(key, ())
    if not any('present' in c['tags'] and 'ich' in c['pronouns'] and
               not {'subjunctive-i', 'subjunctive-ii', 'imperative'} & set(c['tags']) for _, c in cells):
        return False
    left = max([m.end() for m in re.finditer(r'[,.;:!?]', sentence[:key_start])] or [0])
    closing = re.search(r'[,.;:!?]', sentence[key_start:])
    right = key_start + closing.start() if closing else len(sentence)
    subjects = set(w.lower() for w in TOKEN.findall(sentence[left:right])) & {'ich', 'du', 'er', 'sie', 'es', 'wir', 'ihr', 'man', 'jemand', 'niemand'}
    return not subjects or subjects == {'ich'}


def mapping_scope_reason(events, key, index):
    if not events:
        return 'no_source_error_annotation'
    categories = {e['ann'].get('EA_category') for e in events}
    if categories.isdisjoint({'G_Morphol_Wrong', 'G_Art', 'G_Agr', 'G_Inflect_Inexist', 'G_Verb_compl'}):
        return 'source_category_outside_grammar_subset'
    cells = index[0].get(key, ())
    if not cells and key.lower() not in DEFINITE:
        return 'target_outside_definite_article_or_verb_inventory'
    if any(c['pronouns'] for _, c in cells):
        return 'finite_subject_mood_or_annotation_scope_unresolved'
    if any('participle-2' in c['tags'] for _, c in cells):
        return 'participle_construction_or_annotation_scope_unresolved'
    return 'nominal_licensing_or_annotation_scope_unresolved'


def build(relannis: Path, metadata: Path, text_archive: Path, kaikki: Path, output: Path, review_verdicts: Path | None = None):
    new_output(output)
    quarantine, review_hash = review_quarantine(review_verdicts, output, 'merlin')
    texts, docs, schema = load_archive(relannis)
    meta = load_metadata(metadata)
    official_th1 = load_official_th1(text_archive)
    if set(meta) != set(texts):
        raise ValueError('German metadata IDs do not match source text IDs')
    nouns, verbs, _ = load_lexicon(kaikki, all_verbs=True)
    index = target_index(verbs)
    sources = {'release': '1.2', 'relannis_sha256': file_hash(relannis), 'metadata_sha256': file_hash(metadata), 'text_archive_sha256': file_hash(text_archive), 'kaikki_sha256': file_hash(kaikki), 'license': 'CC BY-SA 4.0', 'split_seed': 1729, 'sampling_seed': 161803}
    sources.update(rule_version=RULE_VERSION, review_verdicts_sha256=review_hash, dependency_parser=syntax.provenance())
    schema['official_th1_texts'] = len(official_th1)
    schema['th1_crosscheck'] = 'Every retained corrected sentence must uniquely match a contiguous token subsequence in the official text export TH1 section.'
    schema['metadata_fields'] = sorted(next(iter(meta.values())))
    schema['writer_policy'] = '_author_id is the corpus text identifier; independent cross-text writer identity not established, so group by text and disclose limitation.'
    save(output / 'sources.json', sources)
    save(output / 'merlin_schema_map.json', schema)
    counts = Counter({'german_texts': len(texts)})
    candidates, exclusions, complete = [], [], []
    all_units, doc_units = [], {}
    for doc in sorted(docs):
        raw = texts[doc]; nodes = docs[doc]
        units, by_anchor = repair_clusters(raw, nodes, nouns.finite_surfaces, set(index[1]))
        for unit in units:
            left, right = unit['source_span']['start'], unit['source_span']['end']
            unit.update(text_id=doc, original=raw[left:right])
            try:
                unit['target'], _ = reconstruct(raw, left, right, nodes)
            except ValueError:
                unit['target'] = None
            unit['evaluation_scope'] = 'singleton_candidate' if len(unit['anchor_ids']) == 1 else 'excluded_multi_anchor_unit'
        all_units.extend(units)
        doc_units[doc] = by_anchor
        if len(complete) < 10:
            try:
                th1, _ = reconstruct(raw, 0, len(raw), nodes)
                if TOKEN.findall(th1) == TOKEN.findall(official_th1.get(doc, '')):
                    complete.append({'text_id': doc, 'original': raw, 'reconstructed_th1': th1, 'official_th1': official_th1[doc], 'token_sequence_crosscheck': True, 'target_anchors': [n for n in nodes if 'TH1' in n['ann']], 'source_annotations': [n for n in nodes if 'EA_category' in n['ann']]})
            except ValueError:
                pass
        sentences = [n for n in nodes if 'sentence' in n['ann']]
        targets = [n for n in nodes if 'TH1' in n['ann']]
        diffs = [n for n in nodes if 'TH1Diff' in n['ann']]
        counts['sentences'] += len(sentences)
        counts['th1_available_texts'] += int(bool(targets))
        for diff in sorted(diffs, key=lambda n: (n['left'], n['right'], n['id'])):
            counts['diff_nodes'] += 1
            reason = None
            if diff['ann']['TH1Diff'] != 'CHA':
                reason = 'not_one_replacement'
            sent = [s for s in sentences if s['left'] <= diff['left'] and s['right'] >= diff['right']]
            if not reason and len(sent) != 1:
                reason = 'nonunique_sentence_anchor'
            if reason:
                exclusions.append({'text_id': doc, 'diff_id': diff['id'], 'reason': reason}); continue
            s = sent[0]
            if any('TH1Spec' in n['ann'] and overlaps(s, n) for n in nodes):
                reason = 'uncertain_th1_sentence'
            exact_target = [t for t in targets if (t['left'], t['right']) == (diff['left'], diff['right'])]
            if not reason and len(exact_target) != 1:
                reason = 'not_one_to_one_th1_anchor'
            if reason:
                exclusions.append({'text_id': doc, 'diff_id': diff['id'], 'reason': reason}); continue
            original = raw[diff['left']:diff['right']]
            key = exact_target[0]['ann']['TH1']
            if len(TOKEN.findall(original)) != 1 or len(TOKEN.findall(key)) != 1 or not original.isalpha() or not key.isalpha() or original == key:
                exclusions.append({'text_id': doc, 'diff_id': diff['id'], 'reason': 'not_nonempty_single_word_change'}); continue
            counts['anchored_single_word_changes'] += 1
            try:
                corrected, offsets = reconstruct(raw, s['left'], s['right'], nodes)
                a, b = offsets[(diff['left'], diff['right'])]
            except (ValueError, KeyError):
                exclusions.append({'text_id': doc, 'diff_id': diff['id'], 'reason': 'conflicting_or_missing_target_anchors'}); continue
            counts['aligned'] += 1
            official_words = TOKEN.findall(official_th1.get(doc, ''))
            reconstructed_words = TOKEN.findall(corrected)
            matches = sum(official_words[i:i + len(reconstructed_words)] == reconstructed_words for i in range(len(official_words) - len(reconstructed_words) + 1)) if reconstructed_words else 0
            if matches != 1:
                exclusions.append({'text_id': doc, 'diff_id': diff['id'], 'reason': 'corrected_context_not_unique_in_official_th1'}); continue
            counts['official_th1_context_verified'] += 1
            if register_variant(original, key, verbs, corrected, a, index):
                exclusions.append({'text_id': doc, 'diff_id': diff['id'], 'reason': 'register_only_final_e_normalization'}); continue
            target_hosts = {host for host, c in index[0].get(key, ()) if c['pronouns'] or 'participle-2' in c['tags']}
            # A genuine auxiliary-selection edit crosses the haben/sein
            # paradigms. The group mapper checks that construction separately.
            # A homograph such as possessive meine is not a verb repair merely
            # because meinen has that surface. Scope the decomposition to the
            # actual target predicate before assigning a verb-family reason.
            target_token = syntax.at(syntax.parse(corrected), a) if target_hosts else None
            if original not in index[0] and target_token is not None and target_token.pos_ in {'VERB', 'AUX'} and target_hosts and all(composite_verb_edit(original, key, host, 'Part' if any('participle-2' in c['tags'] for h, c in index[0].get(key, ()) if h == host) else 'Fin', verbs) for host in target_hosts):
                exclusions.append({'text_id': doc, 'diff_id': diff['id'], 'reason': 'composite_or_unsupported_raw_verb_repair'}); continue
            unit = by_anchor.get(exact_target[0]['id'])
            if unit and unit.get('dependency_evidence') == 'unresolved_reconstruction':
                exclusions.append({'text_id': doc, 'diff_id': diff['id'], 'reason': 'repair_dependency_reconstruction_unresolved'}); continue
            if unit and len(unit['anchor_ids']) > 1:
                exclusions.append({'text_id': doc, 'diff_id': diff['id'], 'reason': 'dependent_repair_cluster_outside_single_slot_scope', 'repair_unit_id': unit['repair_unit_id']}); continue
            if doc + ':' + diff['id'] in quarantine:
                exclusions.append({'text_id': doc, 'diff_id': diff['id'], 'reason': 'independent_review_quarantine'}); continue
            events = [n for n in nodes if 'EA_category' in n['ann'] and overlaps(n, diff)]
            mapped = [(e, map_edit(e, original, key, corrected, verbs, nouns, a, index)) for e in events]
            supported = [(e, m) for e, m in mapped if m]
            groups = {m[0] for _, m in supported}
            # Annotation spans must identify this edit, not a larger multi-cause
            # island. Other TH1 differences in the sentence remain reconstructed.
            if len(groups) != 1 or not supported or any(e['left'] != diff['left'] or e['right'] != diff['right'] for e, _ in supported):
                exclusions.append({'text_id': doc, 'diff_id': diff['id'], 'reason': 'nonunique_group_or_annotation_span' if supported else mapping_scope_reason(events, key, index)}); continue
            if any(e['left'] == diff['left'] and e['right'] == diff['right'] and e['ann'].get('EA_category') not in {'G_Morphol_Wrong', 'G_Art', 'G_Agr', 'G_Inflect_Inexist', 'G_Verb_compl', 'O_Graph', 'O_Cap', 'O_Capit', 'O_Punct'} for e in events):
                exclusions.append({'text_id': doc, 'diff_id': diff['id'], 'reason': 'additional_out_of_scope_cause'}); continue
            event, (group, rule, morph, lemma) = sorted(supported, key=lambda x: x[0]['id'])[0]
            # The same local decision must hold in the learner's licensing
            # context, with only this target repaired. TH1 is not that context.
            original_context = raw[s['left']:s['right']]
            oa, ob = diff['left'] - s['left'], diff['right'] - s['left']
            isolated = original_context[:oa] + key + original_context[ob:]
            original_mapping = map_edit(event, original, key, isolated, verbs, nouns, oa, index)
            if original_mapping is None or original_mapping[0] != group or original_mapping[2:] != (morph, lemma):
                exclusions.append({'text_id': doc, 'diff_id': diff['id'], 'reason': 'licensing_context_not_invariant'}); continue
            counts['unique_group_supported'] += 1
            # NFC boundary map is computed from raw corrected background.
            start = len(unicodedata.normalize('NFC', corrected[:a]))
            end = len(unicodedata.normalize('NFC', corrected[:b]))
            clean = unicodedata.normalize('NFC', corrected)
            candidate = unicodedata.normalize('NFC', original)
            pair = digest([doc, diff['id'], group])
            source_cells = [c for g, c in nouns.get((lemma, morph.case), ())] if group == 'article_case' else [c for host, c in index[0].get(key, ()) if host == (morph.auxiliary if group == 'auxiliary' else lemma)]
            if group == 'verb_form':
                source_cells += [c for c in verbs[lemma].get('source_finite_cells', ()) if c['surface'] == original]
            candidates.append({'id': pair, 'doc': doc, 'group': group, 'rule': rule, 'event': event, 'clean': clean, 'original': raw[s['left']:s['right']], 'surface': candidate, 'key': unicodedata.normalize('NFC', key), 'start': start, 'end': end, 'source_start': diff['left'] - s['left'], 'source_end': diff['right'] - s['left'], 'morph': morph, 'lemma': lemma, 'source_cells': source_cells, 'annotation_ids': sorted(e['id'] for e, _ in supported), 'repair_unit_id': unit['repair_unit_id'] if unit else digest([doc, diff['id']]), 'diff_id': diff['id'], 'cefr': meta[doc].get('_rating_fair_cefr', ''), 'l1': meta[doc].get('_author_L1', ''), 'other_edit_count': sum(overlaps(d, s) and d['id'] != diff['id'] for d in diffs)})
    # Stable CEFR/L1 round-robin before text caps. No artificial balancing of
    # rare groups and no duplicate filling. Save every supported excluded pair.
    retained, seen, text_count = [], set(), Counter()
    for group in ('article_case', 'verb_form', 'auxiliary'):
        strata = defaultdict(list)
        for p in candidates:
            if p['group'] == group:
                strata[(p['cefr'], p['l1'])].append(p)
        for q in strata.values():
            q.sort(key=lambda p: order('merlin_context', p['id'], seed=161803))
        pool = []
        while any(strata.values()):
            for st in sorted(strata, key=lambda x: order('merlin_stratum', x, seed=161803)):
                if strata[st]:
                    pool.append(strata[st].pop(0))
        used = 0
        for p in pool:
            identity = digest([p['clean'], p['start'], p['key'], p['surface']])
            reason = 'duplicate_edit' if identity in seen else 'text_cap' if text_count[p['doc']] >= 2 else 'broad_group_cap' if used >= 100 else None
            if reason:
                exclusions.append({'text_id': p['doc'], 'diff_id': p['diff_id'], 'reason': reason}); continue
            retained.append(p); seen.add(identity); text_count[p['doc']] += 1; used += 1
    export_audit(output, complete, docs, texts, doc_units, all_units, exclusions, retained, index)
    counts['after_deduplication_and_caps'] = len(retained)
    # Exact text-group allocation near 20%, independent of labels/outputs.
    doc_clusters = cluster_sentences([(p['doc'], p['clean']) for p in retained] + [(p['doc'], p['original']) for p in retained])
    cluster_order = sorted(set(doc_clusters.values()), key=lambda c: order('merlin_split', c))
    dev_clusters = set(cluster_order[:round(.2 * len(cluster_order))])
    doc_order = sorted(doc_clusters)
    dev_docs = {doc for doc in doc_order if doc_clusters[doc] in dev_clusters}
    labels, certificates = [], []
    for p in retained:
        s = 'development' if p['doc'] in dev_docs else 'test'
        start, end = p['start'], p['end']; clean = p['clean']; pair = p['id']
        annotation = p['event']['ann']
        cert = Certificate(pair_id=pair, rule_id=p['rule'], template='source_anchored_TH1_edit', subtype=p['group'], source_references=[Fact(name='EA_category', value=json.dumps(annotation, ensure_ascii=False, sort_keys=True), source='relannis:node:' + p['event']['id']), Fact(name='TH1Diff', value=p['diff_id'], source='MERLIN 1.2'), Fact(name='source_annotation_ids', value=json.dumps(p['annotation_ids']), source='resolved_repair_identity'), Fact(name='repair_unit_id', value=p['repair_unit_id'], source=RULE_VERSION)] + [Fact(name=c['ref'], value=json.dumps(c['raw'], ensure_ascii=False, sort_keys=True), source=c['line_hash']) for c in p['source_cells']], original_cells=[c['ref'] for c in p['source_cells'] if p['group'] != 'verb_form' or c['surface'] != p['surface']] or [p['key']], competing_cells=[p['surface']] + [c['ref'] for c in p['source_cells'] if p['group'] == 'verb_form' and c['surface'] == p['surface']], transformation=[Fact(name='source_text', value=p['doc'], source='MERLIN 1.2'), Fact(name='CEFR', value=p['cefr'], source='_rating_fair_cefr'), Fact(name='L1', value=p['l1'] or 'unavailable', source='_author_L1'), Fact(name='other_source_edits', value=str(p['other_edit_count']), source='TH1Diff')], raw_sentence=p['original'], raw_to_nfc_offsets=nfc_offsets(p['original']), original_span=Span(start=p['source_start'], end=p['source_end']), changed_surface=p['surface'], gold_outcome='incorrect', gold_skills=[], coverage_note='Source annotation supplies the broad group only; no fine skill label inferred. Original learner context retained for sensitivity. TH1 background is reconstructed from source anchors.')
        certificates.append(cert)
        construction = {'article_case': 'nominal', 'auxiliary': 'perfect', 'verb_form': 'perfect' if p['morph'].verb_form == 'Part' or p['morph'].pos == 'AUX' else 'preterite' if p['morph'].tense == 'Past' else 'present'}[p['group']]
        for variant, surface in [('clean', p['key']), ('corrupted', p['surface'])]:
            bad = variant == 'corrupted'
            labels.append(Label(example_id=digest([pair, variant]), source_dataset='merlin', source_release='1.2', source_manifest_hash=digest(sources), source_record_id=p['doc'] + ':' + p['diff_id'], writer_id=None, source_cluster_id='merlin:component:' + doc_clusters[p['doc']], split=s, pair_id=pair, variant=variant, clean_sentence=clean, candidate_sentence=clean[:start] + surface + clean[end:], key_span=Span(start=start, end=end), candidate_span=Span(start=start, end=start + len(surface)), key_surface=p['key'], candidate_surface=surface, lemma_id=('de:NOUN:' if p['group'] == 'article_case' else 'de:VERB:') + p['lemma'], required_construction=construction, fixed_context_facts=[], expected_form=p['morph'], gold_outcome='incorrect' if bad else 'correct', gold_skills=[], merlin_broad_group=p['group'], task_validity='invalid' if bad else 'valid', grammaticality='invalid' if bad else 'unknown', grammar_label_strength='source_annotated' if bad else 'unknown', label_origin='merlin_annotation', rule_or_annotation_id=p['event']['id'], certificate_hash=digest(cert), background='th1_with_original_edit_reinserted'))
    jsonl(output / 'exclusions.jsonl', exclusions)
    jsonl(output / 'original_context_sensitivity.jsonl', ({'pair_id': p['id'], 'original_sentence': p['original'], 'candidate_span': {'start': p['source_start'], 'end': p['source_end']}, 'other_edit_count': p['other_edit_count'], 'split': 'development' if p['doc'] in dev_docs else 'test'} for p in retained))
    jsonl(output / 'reviewer_sample.jsonl', sorted([x for x in labels if x.variant == 'corrupted'], key=lambda x: order('merlin_review', x.example_id, seed=161803))[:30])
    jsonl(output / 'followup_reviewer_sample.jsonl', [x for group in ('article_case', 'verb_form', 'auxiliary') for x in sorted([x for x in labels if x.variant == 'corrupted' and x.merlin_broad_group == group], key=lambda x: order('merlin_followup', x.example_id, seed=161803))[:20]])
    report = {'counts': dict(counts), 'excluded_by_reason': dict(Counter(x['reason'] for x in exclusions)), 'pairs_by_group_split': {g: {s: sum(x.merlin_broad_group == g and x.split == s and x.variant == 'corrupted' for x in labels) for s in ('development', 'test')} for g in ('article_case', 'verb_form', 'auxiliary')}, 'cefr': dict(Counter(p['cefr'] for p in retained)), 'l1': dict(Counter(p['l1'] or 'unavailable' for p in retained)), 'source_texts': len(doc_order), 'development_texts': len(dev_docs), 'minimum_target': 150, 'realized_pairs': len(retained), 'supported_before_caps': dict(Counter(p['group'] for p in candidates)), 'review_status': 'pending independent semantic mapping confirmation on ten full texts and 30 sampled edits', 'limitations': ['Uses official relANNIS 1.2, not the older 1.1 text-only archive.', 'Independent cross-text writer identity unavailable: grouping is by text.', 'Single-word CHA replacements only; insertion/deletion, uncertain and overlapping anchors excluded.', 'Broad-group gold only; finer skill labels are not invented. Missing or nonunique lexical hosts are excluded.', 'Unsupported target construction facts cannot be inferred from source POS alone.']}
    write_dataset(output, labels, certificates, report)
    return report
