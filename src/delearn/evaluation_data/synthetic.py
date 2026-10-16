"""Independent, corpus-first single-slot transformations with source cells.

No production analyzer adapter, application checker, generator, distractor or
judge is consulted. A pinned parser supplies restrictive dependency evidence.
The deliberately narrow constructions trade coverage for inspectable licenses.
"""
from __future__ import annotations

import bz2
import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from delearn.domain.contracts import Morph, Span
from .common import SKILLS, TOKEN, cluster_sentences, digest, file_hash, jsonl, new_output, nfc_offsets, normalized_sentence, order, save, write_dataset
from .records import Certificate, Fact, Label
from . import syntax
from .policy import NounIndex, RULE_VERSION, alternate_verb_reading, reference_profile, review_quarantine

# Common non-separable verbs: the source, not this list, supplies all cells.
VERBS = set('arbeiten machen lernen spielen fragen sagen kaufen suchen brauchen wohnen leben lieben hören öffnen schließen reparieren bearbeiten bezahlen kochen putzen zeigen erklären prüfen lesen schreiben sprechen nehmen geben sehen essen trinken helfen treffen tragen fahren laufen schlafen halten lassen fallen kommen gehen bleiben finden bringen denken wissen kennen stehen sitzen liegen beginnen gewinnen verlieren verstehen vergessen bekommen entscheiden empfehlen einreichen anrufen werden wenden senden'.split())
SUBJECTS = {'Ich': ('ich', 1, 'Sing'), 'Du': ('du', 2, 'Sing'), 'Er': ('er', 3, 'Sing'), 'Sie': ('sie', 3, 'Sing'), 'Es': ('es', 3, 'Sing'), 'Wir': ('wir', 1, 'Plur'), 'Ihr': ('ihr', 2, 'Plur')}
ARTICLES = {'Masc': {'Nom': 'der', 'Acc': 'den', 'Dat': 'dem'}, 'Fem': {'Nom': 'die', 'Acc': 'die', 'Dat': 'der'}, 'Neut': {'Nom': 'das', 'Acc': 'das', 'Dat': 'dem'}}
GENDER = {'masculine': 'Masc', 'feminine': 'Fem', 'neuter': 'Neut'}
PREPS = {'mit': 'Dat', 'aus': 'Dat', 'bei': 'Dat', 'von': 'Dat', 'zu': 'Dat', 'für': 'Acc', 'ohne': 'Acc', 'durch': 'Acc', 'gegen': 'Acc'}
AUX_FORMS = {'haben': {'ich': 'habe', 'du': 'hast', 'er': 'hat', 'sie': 'hat', 'es': 'hat', 'wir': 'haben', 'ihr': 'habt'}, 'sein': {'ich': 'bin', 'du': 'bist', 'er': 'ist', 'sie': 'ist', 'es': 'ist', 'wir': 'sind', 'ihr': 'seid'}}

def load_lexicon(path: Path, *, all_verbs: bool = False):
    nouns, verbs = defaultdict(list), defaultdict(list)
    source_pronouns = {pr for pr, _, _ in SUBJECTS.values()}
    determiners = []
    global_verb_surfaces = set()
    all_noun_readings = defaultdict(list)
    finite_surfaces = set()
    adjective_surfaces = set()
    verb_readings = defaultdict(list)
    with gzip.open(path, 'rt', encoding='utf-8', errors='strict') as f:
        for line_id, line in enumerate(f, 1):
            r = json.loads(line)
            if r.get('lang_code') != 'de':
                continue
            word, pos = r.get('word'), r.get('pos')
            if pos in {'adj', 'adjective'}:
                adjective_surfaces.add(word)
                adjective_surfaces.update(c['form'] for c in r.get('forms', []) if isinstance(c.get('form'), str))
            particle_entry = pos == 'verb' and any(word != base and word.endswith(base) for base in VERBS) and any(len(c.get('form', '').split()) == 2 and c.get('pronouns') for c in r.get('forms', []))
            if pos == 'verb':
                for form in r.get('forms', []):
                    surface = form.get('form', '').rstrip('!')
                    if surface.isalpha() and ({'present', 'past', 'imperative', 'subjunctive-i', 'subjunctive-ii'} & set(form.get('tags', []))):
                        verb_readings[surface].append({'tags': form.get('tags', []), 'pronouns': form.get('pronouns', []), 'surface': surface})
                finite_surfaces.update(c['form'].lower() for c in r.get('forms', []) if c.get('pronouns') and {'present', 'past'} & set(c.get('tags', [])) and c.get('form', '').isalpha())
                global_verb_surfaces.add(word)
                global_verb_surfaces.update(c['form'] for c in r.get('forms', []) if isinstance(c.get('form'), str) and c['form'].isalpha())
            if pos != 'noun' and not (pos == 'verb' and (all_verbs or word in VERBS or particle_entry)) and not (word == 'ein' and pos == 'det'):
                continue
            refs, readings, source_finite_cells, source_finite_readings = [], [], [], []
            line_hash = hashlib.sha256(line.rstrip('\r\n').encode('utf-8')).hexdigest()
            for index, form in enumerate(r.get('forms') or []):
                tags = form.get('tags', [])
                surface = form.get('form', '').rstrip('!')
                particle = None
                pieces = surface.split()
                # Full tables use pronoun-wrapped cells such as "wir sind" or
                # "er/sie/es brauche" without a pronouns field. Keep indicative
                # witnesses and mood alternatives separate, without expanding
                # target keys or the synthetic alternative index.
                source_subjects = re.split(r'[\s/]+', ' '.join(pieces[:-1]).lower()) if pos == 'verb' and len(pieces) >= 2 else []
                if source_subjects and set(source_subjects) <= source_pronouns and pieces[-1].isalpha() and 'active' in tags and {'present', 'past'} & set(tags) and {'indicative', 'subjunctive-i', 'subjunctive-ii'} & set(tags) and not {'processual-passive', 'statal-passive', 'perfect', 'pluperfect', 'infinitive'} & set(tags):
                    source_finite_readings.append({'surface': pieces[-1], 'tags': tags, 'pronouns': source_subjects, 'ref': f'kaikki:{line_id}:{index}'})
                    if 'indicative' in tags and not {'subjunctive-i', 'subjunctive-ii'} & set(tags):
                        source_finite_cells.append({'surface': pieces[-1], 'tags': tags, 'pronouns': source_subjects, 'article': None, 'ref': f'kaikki:{line_id}:{index}', 'line_hash': line_hash, 'raw': form, 'particle': None})
                if pos == 'verb' and len(pieces) == 2 and pieces[0].isalpha() and pieces[1].isalpha() and (form.get('pronouns') or 'imperative' in tags):
                    surface, particle = pieces
                if not re.fullmatch(r'[^\W\d_]+', surface, re.UNICODE):
                    continue
                if pos in {'noun', 'det'} and not {'nominative', 'dative', 'accusative'} & set(tags):
                    continue
                if pos == 'verb' and not {'present', 'past', 'participle-2', 'auxiliary', 'imperative', 'subjunctive-i', 'subjunctive-ii'} & set(tags):
                    continue
                reading = {'surface': surface, 'lemma': word, 'pos': pos, 'tags': tags, 'pronouns': form.get('pronouns', []), 'article': form.get('article'), 'ref': f'kaikki:{line_id}:{index}', 'line_hash': line_hash, 'raw': form, 'particle': particle}
                readings.append(reading)
                if pos == 'noun':
                    all_noun_readings[surface].append(reading)
                # Exclude mood/voice alternatives; simple headword forms and
                # explicit active indicative flexion cells are both permitted.
                if {'subjunctive-i', 'subjunctive-ii', 'imperative', 'statal-passive', 'processual-passive', 'infinitive'} & set(tags):
                    continue
                refs.append({'surface': surface, 'tags': tags, 'pronouns': form.get('pronouns', []), 'article': form.get('article'), 'ref': f'kaikki:{line_id}:{index}', 'line_hash': line_hash, 'raw': form, 'particle': particle})
            if pos == 'det':
                determiners.extend(refs)
                continue
            passive_cells = [{'surface': c['form'], 'tags': c.get('tags', []), 'pronouns': [], 'article': None, 'ref': f'kaikki:{line_id}:{i}', 'line_hash': line_hash, 'raw': c} for i, c in enumerate(r.get('forms', [])) if {'processual-passive', 'infinitive', 'present'} <= set(c.get('tags', [])) and 'extended' not in c.get('tags', [])]
            entry = {'lemma': word, 'tags': r.get('tags', []), 'cells': refs, 'readings': readings, 'source_finite_cells': source_finite_cells, 'source_finite_readings': source_finite_readings, 'process_passive': bool(passive_cells), 'passive_cells': passive_cells}
            (nouns if pos == 'noun' else verbs)[word].append(entry)
    noun_index = NounIndex()
    noun_index.readings = all_noun_readings
    noun_index.finite_surfaces = finite_surfaces
    noun_index.verb_readings = verb_readings
    for lemma, entries in nouns.items():
        genders = {GENDER[t] for e in entries for t in e['tags'] if t in GENDER}
        if len(genders) != 1:
            continue
        gender = next(iter(genders))
        cells = [c for e in entries for c in e['cells']]
        for c in cells:
            if 'singular' not in c['tags'] or c['surface'] != lemma:
                continue
            # Unchanged noun must fix number independently of the article.
            if any('plural' in x['tags'] for x in all_noun_readings[lemma]):
                continue
            case = next((v for k, v in [('nominative', 'Nom'), ('accusative', 'Acc'), ('dative', 'Dat')] if k in c['tags']), None)
            if case and c['article'] == ARTICLES[gender][case]:
                noun_index[(lemma, case)].append((gender, c))
    verb_index = {}
    for lemma, entries in verbs.items():
        cells = [c for e in entries for c in e['cells']]
        verb_index[lemma] = {'cells': cells, 'source_finite_cells': [c for e in entries for c in e['source_finite_cells']], 'source_finite_readings': [c for e in entries for c in e['source_finite_readings']], 'readings': [c for e in entries for c in e['readings']], 'adjective_surfaces': adjective_surfaces, 'global_surfaces': global_verb_surfaces, 'surfaces': {c['surface'] for c in cells}, 'process_passive': any(e['process_passive'] for e in entries), 'passive_cells': [c for e in entries for c in e['passive_cells']], 'aux': {c['surface'] for c in cells if 'auxiliary' in c['tags'] and 'perfect' in c['tags'] and c['surface'] in {'haben', 'sein'}}}
    return noun_index, verb_index, determiners


def usable_sentence(text: str) -> str | None:
    if '\ufffd' in text or re.search(r'https?://|www\.|[„“”«»\"…]|\.\.|[\r\n]', text):
        return 'encoding_url_or_quotation'
    if not re.fullmatch(r'[^.!?]+[.!?]', text) or not 3 <= len(TOKEN.findall(text)) <= 30:
        return 'fragment_multisentence_or_length'
    return None


def source_records(path: Path, counts: Counter):
    records = []
    with bz2.open(path, 'rt', encoding='utf-8', errors='strict') as f:
        for line in f:
            counts['source_rows'] += 1
            fields = line.rstrip('\r\n').split('\t')
            if len(fields) != 6 or fields[1] != 'deu':
                raise ValueError('Expected six-column German Tatoeba detailed export')
            sid, _, raw, author, _, _ = fields
            text = unicodedata.normalize('NFC', raw)
            reason = usable_sentence(text)
            if reason:
                counts[reason] += 1
                continue
            if not author or author == r'\N':
                counts['missing_attribution'] += 1
                continue
            records.append({'id': sid, 'text': text, 'raw': raw, 'author': author})
    return records


def propose(record, nouns, verbs, rejections=None):
    text = record['text']
    tokens = list(TOKEN.finditer(text))
    words = [t.group() for t in tokens]
    proposals = []
    profile = reference_profile(text, nouns)
    def reject(skill, token, bad, lemma, reason):
        if rejections is not None:
            rejections.append({'source_record_id': record['id'], 'skill': skill, 'lemma': lemma, 'start': token.start(), 'candidate_surface': bad, 'reason': reason})
    def add(skill, token, bad, lemma, morph, cells, template, subtype, facts, grammar='invalid', valid_alternatives=(), competitors=None):
        key = token.group()
        if skill in {'praesens_form', 'praeteritum_strong'}:
            full, particle_facts = syntax.lexical_host(syntax.parse(text), token.start(), lemma)
            if full is None or full not in verbs:
                reject(skill, token, bad, lemma, 'particle_paradigm_unavailable')
                return
            if full != lemma:
                particle = dict(particle_facts)['particle_surface']
                source = [c for c in verbs[full]['cells'] if c['surface'] == key and c.get('particle') == particle and c['pronouns'] and ('past' if skill == 'praeteritum_strong' else 'present') in c['tags']]
                if not source or (skill == 'praesens_form' and not any(c['surface'] == bad and c.get('particle') == particle for c in verbs[full]['cells'])):
                    reject(skill, token, bad, full, 'particle_paradigm_unavailable')
                    return
                lemma, cells, facts = full, source, facts + particle_facts
                competitors = verbs[full].get('readings', source)
        if bad == key or not bad:
            return
        if profile['punctuation'] == 'editorial_risk' or (skill == 'prep_case' and profile['clause_status'] not in {'finite_clause_evidence', 'conventional_utterance'}):
            reject(skill, token, bad, lemma, 'reference_quality_unresolved')
            return
        if skill in {'partizip_ii', 'praeteritum_strong'} and bad in verbs[lemma].get('adjective_surfaces', set()):
            reject(skill, token, bad, lemma, 'candidate_adjective_homograph')
            return
        if skill in {'noun_gender', 'prep_case'} and nouns.licenses(lemma, bad, morph['case']):
            reject(skill, token, bad, lemma, 'candidate_noun_phrase_has_licensed_alternative')
            return
        before = [m.group() for m in TOKEN.finditer(text[:token.start()])][-2:]
        after = [m.group() for m in TOKEN.finditer(text[token.end():])][:2]
        exact_template = template + '|host=' + lemma + '|window=' + ' '.join(before + ['{gap}'] + after)
        proposals.append({'record': record, 'skill': skill, 'start': token.start(), 'end': token.end(), 'bad': bad, 'lemma': lemma, 'key_surface': key, 'morph': morph, 'cells': cells, 'competitors': competitors or cells, 'template': exact_template, 'subtype': subtype, 'facts': facts, 'grammar': grammar, 'valid_alternatives': list(valid_alternatives), 'reference_quality': profile})
    if len(words) >= 4 and words[0] in {'Der', 'Die', 'Das'} and words[2] in {'ist', 'war', 'hat', 'wird', 'bleibt'}:
        options = nouns.get((words[1], 'Nom'), [])
        genders = {g for g, _ in options}
        if len(genders) == 1:
            g = next(iter(genders))
            if words[0].lower() == ARTICLES[g]['Nom']:
                bad = next(ARTICLES[x]['Nom'].title() for x in ('Masc', 'Fem', 'Neut') if x != g)
                add('noun_gender', tokens[0], bad, words[1], {'pos': 'DET', 'case': 'Nom', 'number': 'Sing', 'gender': g}, [c for _, c in options], 'subject_definite:' + words[2], 'gender_swap', [('subject_case', 'Nom'), ('noun_number', 'Sing')], grammar='unknown')
    for i in range(len(words) - 2):
        prep = words[i].lower()
        if prep not in PREPS or words[i + 1] not in {'der', 'die', 'das', 'den', 'dem'}:
            continue
        case = PREPS[prep]
        options = nouns.get((words[i + 2], case), [])
        genders = {g for g, _ in options}
        if len(genders) != 1:
            continue
        g = next(iter(genders))
        if words[i + 1] != ARTICLES[g][case]:
            continue
        other = 'Acc' if case == 'Dat' else 'Dat'
        bad = ARTICLES[g][other]
        add('prep_case', tokens[i + 1], bad, words[i + 2], {'pos': 'DET', 'case': case, 'number': 'Sing', 'gender': g}, [c for _, c in options], 'single_case_prep:' + prep, case + '_to_' + other, [('preposition', prep), ('governed_case', case), ('noun_number', 'Sing')])
    # Main-clause, overt fixed subject. Capitalized Sie is excluded because it
    # can be singular, plural or polite; lowercase lexical ambiguity is not gold.
    if words and words[0] in SUBJECTS and words[0] != 'Sie' and not any(x in {',', ';', ':'} for x in words):
        pronoun, person, number = SUBJECTS[words[0]]
        subject_token = tokens[0]
        if len(words) > 2 and words[2].lower() in {'ich', 'du', 'er', 'wir', 'ihr'}:
            return proposals  # possible unpunctuated embedded clause, not edited gold
        if words[0] == 'Es':
            actual = [t for t in tokens[2:] if t.group().lower() in {'jemand', 'niemand'}]
            if words[1] == 'gibt':
                pass  # lexical/existential es, not a displaced nominative subject
            elif len(actual) == 1:
                subject_token = actual[0]
                pronoun = 'er'  # source paradigm agreement, not the subject identity
            else:
                return proposals  # unresolved presentational subject
        subject_facts = [('subject', subject_token.group().lower()), ('subject_number', number), ('subject_person', str(person)), ('subject_span', f'{subject_token.start()}:{subject_token.end()}'), ('subject_function', 'agreement_controller')]
        for lemma, entry in verbs.items():
            if lemma not in VERBS:
                continue  # separated finite predicates are resolved from their base below
            if words[1] not in entry['surfaces'] and words[-2] not in entry['surfaces']:
                continue
            cells = entry['cells']
            for tense, skill, tag in [('Pres', 'praesens_form', 'present'), ('Past', 'praeteritum_strong', 'past')]:
                valid = [c for c in cells if tag in c['tags'] and pronoun in c['pronouns']]
                matched = [c for c in valid if c['surface'] == words[1]]
                if not matched:
                    continue
                if tense == 'Pres':
                    wrong_pronoun = 'ich' if pronoun == 'du' else 'du'
                    wrong = [c for c in cells if 'present' in c['tags'] and wrong_pronoun in c['pronouns'] and c['surface'] not in {v['surface'] for v in valid}]
                    if not wrong:
                        continue
                    bad = sorted(wrong, key=lambda c: c['ref'])[0]['surface']
                    if alternate_verb_reading(entry, bad, pronoun, observed=nouns.verb_readings.get(bad)):
                        reject(skill, tokens[1], bad, lemma, 'candidate_has_alternative_mood_reading')
                        continue
                    subtype = 'person_number_cell'
                else:
                    stem = lemma[:-2] if lemma.endswith('en') else lemma[:-1]
                    ending = {('Sing', 1): 'te', ('Sing', 2): 'test', ('Sing', 3): 'te', ('Plur', 1): 'ten', ('Plur', 2): 'tet'}[(number, person)]
                    bad = stem + ('e' if stem.endswith(('t', 'd')) else '') + ending
                    if matched[0]['surface'].startswith(stem):
                        continue
                    if bad in entry['global_surfaces']:
                        reject(skill, tokens[1], bad, lemma, 'regularization_collides_with_listed_verb_surface')
                        continue
                    subtype = 'weak_past_regularization'
                add(skill, tokens[1], bad, lemma, {'pos': 'VERB', 'person': person, 'number': number, 'tense': tense, 'mood': 'Ind', 'verb_form': 'Fin'}, matched, 'overt_subject:' + pronoun + ':' + tag, subtype, subject_facts + ([('accepted_key_surfaces', json.dumps(sorted({c['surface'] for c in valid}), ensure_ascii=False)), ('skill_scope', 'non_regular_preterite')] if tense == 'Past' else []), competitors=entry.get('readings', cells))
            parts = [c for c in cells if 'participle-2' in c['tags'] and c['surface'] == words[-2] and c['surface'] not in {lemma, 'worden'}]
            if not parts:
                continue
            source_aux = next((aux for aux in AUX_FORMS if AUX_FORMS[aux][pronoun] == words[1]), None)
            if source_aux:
                doc = syntax.parse(text)
                aux_token, part_token = syntax.at(doc, tokens[1].start()), syntax.at(doc, tokens[-2].start())
                if not syntax.verbal_complement(aux_token, part_token) or part_token.lemma_ != lemma:
                    reject('perfekt_aux', tokens[1], AUX_FORMS['sein' if source_aux == 'haben' else 'haben'][pronoun], lemma, 'auxiliary_participle_dependency_unresolved')
                    continue
                dependency_facts = [('participle_span', f'{part_token.idx}:{part_token.idx + len(part_token)}'), ('participle_lemma', lemma), ('participle_dependency', 'oc'), ('auxiliary_span', f'{aux_token.idx}:{aux_token.idx + len(aux_token)}')]
                objects = syntax.object_evidence(doc, part_token)
            if source_aux and len(entry['aux']) == 1 and source_aux in entry['aux']:
                other = 'sein' if source_aux == 'haben' else 'haben'
                if other == 'sein' and not objects:
                    reject('perfekt_aux', tokens[1], AUX_FORMS[other][pronoun], lemma, 'state_or_adjectival_reading_not_excluded')
                else:
                    add('perfekt_aux', tokens[1], AUX_FORMS[other][pronoun], lemma, {'pos': 'AUX', 'person': person, 'number': number, 'tense': 'Pres', 'mood': 'Ind', 'verb_form': 'Fin', 'auxiliary': source_aux}, parts + [c for c in cells if 'auxiliary' in c['tags'] and 'perfect' in c['tags']], 'perfect:' + pronoun, 'auxiliary_swap', [('subject', pronoun), ('perfect_auxiliary', source_aux), ('anti_state_reading', 'overt_accusative_object' if other == 'sein' else 'unique_source_auxiliary')] + dependency_facts + objects, grammar='invalid')
            if source_aux and source_aux in entry['aux']:
                part = words[-2]
                if part.endswith('en') and part.startswith('ge'):
                    bad, subtype = part[:-2] + 't', 'participial_suffix'
                elif part.startswith('ge'):
                    bad, subtype = part[2:], 'missing_ge'
                elif part.endswith('t'):
                    bad, subtype = part[:-1] + 'en', 'participial_suffix'
                else:
                    continue
                if bad in entry['global_surfaces']:
                    reject('partizip_ii', tokens[-2], bad, lemma, 'participle_corruption_collides_with_listed_verb_surface')
                    continue
                add('partizip_ii', tokens[-2], bad, lemma, {'pos': 'VERB', 'verb_form': 'Part'}, parts, 'perfect_participle:' + pronoun, subtype, [('perfect_auxiliary', source_aux), ('requested_form', 'Part')] + dependency_facts)
    # An overt singular NP plus finite wird, no intervening finite clause.
    if len(words) >= 5 and words[0] in {'Der', 'Die', 'Das'} and words[2] == 'wird' and not any(x in {',', ';', ':'} for x in words):
        opts = nouns.get((words[1], 'Nom'), [])
        if any(ARTICLES[g]['Nom'] == words[0].lower() for g, _ in opts):
            for lemma, entry in verbs.items():
                parts = [c for c in entry['cells'] if 'participle-2' in c['tags'] and c['surface'] == words[-2] and c['surface'] not in {lemma, 'worden'}]
                if not parts or not entry['process_passive']:
                    continue
                doc = syntax.parse(text)
                if not syntax.verbal_complement(syntax.at(doc, tokens[2].start()), syntax.at(doc, tokens[-2].start())) or syntax.at(doc, tokens[-2].start()).lemma_ != lemma:
                    continue
                # Source paradigm must affirm the process-passive construction.
                add('passive_aux', tokens[2], 'werden', lemma, {'pos': 'AUX', 'person': 3, 'number': 'Sing', 'tense': 'Pres', 'verb_form': 'Fin', 'auxiliary': 'werden'}, parts + entry['passive_cells'], 'requested_process_passive', 'werden_agreement', [('requested_voice', 'Vorgangspassiv'), ('subject_number', 'Sing')], grammar='invalid')
    return proposals


def certify(proposal):
    """Small declarative checker of construction lineage, not observed diagnosis."""
    p = proposal
    rule = p['skill']
    original = p['record']['text'][p['start']:p['end']]
    if rule not in SKILLS or not p['cells'] or p['bad'] == original:
        raise ValueError('Invalid independent construction')
    m = p['morph']
    facts = dict(p['facts'])
    if rule == 'noun_gender':
        if original.lower() != ARTICLES[m['gender']]['Nom'] or p['bad'].lower() not in {ARTICLES[g]['Nom'] for g in ARTICLES if g != m['gender']}:
            raise ValueError('Gender transformation is not independently licensed')
    if rule == 'prep_case':
        other = 'Acc' if m['case'] == 'Dat' else 'Dat'
        if PREPS[facts['preposition']] != m['case'] or original != ARTICLES[m['gender']][m['case']] or p['bad'] != ARTICLES[m['gender']][other]:
            raise ValueError('Case transformation is not independently licensed')
    if rule == 'praesens_form':
        subject = 'er' if facts['subject'] in {'jemand', 'niemand'} else facts['subject']
        valid = {c['surface'] for c in p['competitors'] if 'present' in c['tags'] and subject in c['pronouns'] and not {'subjunctive-i', 'subjunctive-ii', 'imperative'} & set(c['tags'])}
        if p['bad'] in valid or not any(c['surface'] == p['bad'] and 'present' in c['tags'] and c['pronouns'] for c in p['competitors']):
            raise ValueError('Present change is not a contrasting source cell')
    if rule in {'perfekt_aux', 'partizip_ii', 'passive_aux'}:
        doc = syntax.parse(p['record']['text'])
        part_start = p['start'] if rule == 'partizip_ii' else int(facts['participle_span'].split(':')[0]) if rule == 'perfekt_aux' else list(TOKEN.finditer(p['record']['text']))[-2].start()
        aux_start = int(facts['auxiliary_span'].split(':')[0]) if rule == 'partizip_ii' else p['start']
        if not syntax.verbal_complement(syntax.at(doc, aux_start), syntax.at(doc, part_start)):
            raise ValueError('Unbound auxiliary/participle')
        if rule == 'perfekt_aux' and m['auxiliary'] == 'haben' and not syntax.object_evidence(doc, syntax.at(doc, part_start)):
            raise ValueError('No direct accusative object')
    if rule == 'perfekt_aux':
        aux = {c['surface'] for c in p['cells'] if 'auxiliary' in c['tags'] and 'perfect' in c['tags']}
        other = 'sein' if m['auxiliary'] == 'haben' else 'haben'
        if aux != {m['auxiliary']} or original != AUX_FORMS[m['auxiliary']][facts['subject']] or p['bad'] != AUX_FORMS[other][facts['subject']]:
            raise ValueError('Auxiliary is not uniquely source-licensed')
    if rule == 'passive_aux' and ((original, p['bad']) != ('wird', 'werden') or not any('processual-passive' in c['tags'] for c in p['cells'])):
        raise ValueError('Unsupported passive transformation')
    if rule == 'partizip_ii':
        if p['subtype'] == 'missing_ge':
            expected = original[2:] if original.startswith('ge') else None
        elif p['subtype'] == 'participial_suffix':
            expected = original[:-2] + 't' if original.endswith('en') else original[:-1] + 'en' if original.endswith('t') else None
        else:
            expected = None
        if p['bad'] != expected:
            raise ValueError('Not an approved participle transformation')
    if rule == 'praeteritum_strong':
        lemma = facts.get('inflection_base_lemma', p['lemma'])
        stem = lemma[:-2] if lemma.endswith('en') else lemma[:-1]
        ending = {('Sing', 1): 'te', ('Sing', 2): 'test', ('Sing', 3): 'te', ('Plur', 1): 'ten', ('Plur', 2): 'tet'}[(m['number'], m['person'])]
        if p['bad'] != stem + ('e' if stem.endswith(('t', 'd')) else '') + ending:
            raise ValueError('Not a weak-past regularization')
        if p['bad'] in {c['surface'] for c in p['competitors']}:
            raise ValueError('Regularization is a listed alternative')
    if rule in {'partizip_ii', 'praeteritum_strong'} and any(c['surface'] == p['bad'] for c in p['cells']):
        raise ValueError('Corruption collides with a source cell')
    if rule in {'praesens_form', 'praeteritum_strong', 'partizip_ii'} and not any(c['surface'] == original for c in p['cells']):
        raise ValueError('Original form missing from source cells')


def build(tatoeba: Path, kaikki: Path, output: Path, review_verdicts: Path | None = None):
    new_output(output)
    counts = Counter()
    quarantine, review_hash = review_quarantine(review_verdicts, output, 'tatoeba')
    source = {'tatoeba_sha256': file_hash(tatoeba), 'kaikki_sha256': file_hash(kaikki), 'tatoeba_license': 'CC BY 2.0 FR; attribution per source row', 'kaikki_license': 'Wiktionary CC BY-SA; source entry/form references retained', 'kaikki_url': 'https://kaikki.org/dictionary/downloads/de/de-extract.jsonl.gz', 'wiktionary_edition': 'German-language edition; not the English-edition raw export', 'edition_evidence': 'https://kaikki.org/dictionary/rawdata.html (Raw downloads for other Wiktionary editions)', 'selection_seed': 31415}
    source.update(rule_version=RULE_VERSION, review_verdicts_sha256=review_hash, dependency_parser=syntax.provenance())
    save(output / 'sources.json', source)
    nouns, verbs, determiners = load_lexicon(kaikki)
    records = source_records(tatoeba, counts)
    counts['eligible_sentences'] = len(records)
    # Full usable German export is clustered before any target selection.
    clusters = cluster_sentences([(r['id'], r['text']) for r in records])
    counts['source_clusters'] = len(set(clusters.values()))
    jsonl(output / 'corpus_clusters.jsonl', ({'source_record_id': r['id'], 'cluster_id': clusters[r['id']], 'normalized_sentence_sha256': digest(normalized_sentence(r['text']))} for r in records))
    proposals = []
    construction_rejections = []
    for record in records:
        if record['text'].split()[0] not in SUBJECTS and not re.search(r'\b(?:[Dd]er|[Dd]ie|[Dd]as|mit|aus|bei|von|zu|für|ohne|durch|gegen)\b', record['text']):
            continue
        for p in propose(record, nouns, verbs, construction_rejections):
            if record['id'] in quarantine:
                construction_rejections.append({'source_record_id': record['id'], 'skill': p['skill'], 'reason': 'independent_review_quarantine'})
                continue
            certify(p)
            p['cluster'] = clusters[record['id']]
            p['id'] = digest([record['id'], p['skill'], p['start'], p['bad']])
            proposals.append(p)
    counts['certified_proposals'] = len(proposals)
    # Hold out lemmas before development selection. Every sentence touching a
    # held-out lemma is stress-only; no other target from it may enter dev/test.
    heldout = {p['lemma'] for p in proposals if int(order('lemma_holdout', p['lemma'])[:8], 16) % 10 == 0}
    stress_clusters = {p['cluster'] for p in proposals if p['lemma'] in heldout}
    split = {p['cluster']: ('lemma_template_stress' if p['cluster'] in stress_clusters else 'development' if int(order('synthetic_split', p['cluster'])[:8], 16) % 6 == 0 else 'test') for p in proposals}
    selected = []
    rejected = construction_rejections + [{'proposal_id': p['id'], 'skill': p['skill'], 'split': 'lemma_template_stress', 'reason': 'nonheldout_target_in_reserved_stress_cluster'} for p in proposals if split[p['cluster']] == 'lemma_template_stress' and p['lemma'] not in heldout]
    for skill in SKILLS:
        for s, target in [('development', 100), ('test', 500), ('lemma_template_stress', 100)]:
            pool = [p for p in proposals if p['skill'] == skill and split[p['cluster']] == s and (s != 'lemma_template_stress' or p['lemma'] in heldout)]
            # Round-robin subtype, then lemma, then deterministic context order.
            buckets = defaultdict(lambda: defaultdict(list))
            for p in pool:
                buckets[p['subtype']][p['lemma']].append(p)
            queues = []
            for subtype in sorted(buckets, key=lambda x: order('subtype', x, seed=31415)):
                lemmas = buckets[subtype]
                for lemma in lemmas:
                    lemmas[lemma].sort(key=lambda p: order('context', p['id'], seed=31415))
                queue = []
                while any(lemmas.values()):
                    for lemma in sorted(lemmas, key=lambda x: order('lemma', x, seed=31415)):
                        if lemmas[lemma]:
                            queue.append(lemmas[lemma].pop(0))
                queues.append(queue)
            ordered = []
            while any(queues):
                for q in queues:
                    if q:
                        ordered.append(q.pop(0))
            lemma_counts, template_counts, used = Counter(), Counter(), set()
            retained = 0
            for p in ordered:
                reason = None
                if p['cluster'] in used:
                    reason = 'duplicate_sentence_cluster_for_skill'
                elif s == 'test' and lemma_counts[p['lemma']] >= 20:
                    reason = 'lemma_cap'
                elif s == 'test' and template_counts[p['template']] >= 10:
                    reason = 'template_cap'
                elif retained >= target:
                    reason = 'target_reached'
                if reason:
                    rejected.append({'proposal_id': p['id'], 'skill': skill, 'split': s, 'reason': reason})
                    continue
                selected.append((p, s)); retained += 1
                lemma_counts[p['lemma']] += 1; template_counts[p['template']] += 1; used.add(p['cluster'])
    accepted_ids = {p['id'] for p, _ in selected}
    rejected_ids = [r['proposal_id'] for r in rejected if 'proposal_id' in r]
    if len(rejected_ids) != len(set(rejected_ids)) or accepted_ids & set(rejected_ids) or accepted_ids | set(rejected_ids) != {p['id'] for p in proposals}:
        raise ValueError('Certified proposals must partition into retained and excluded records')
    reserved = {p['cluster'] for p, _ in selected}
    jsonl(output / 'corpus_reservation.jsonl', ({'source_record_id': r['id'], 'cluster_id': clusters[r['id']], 'normalized_sentence_sha256': digest(normalized_sentence(r['text']))} for r in records if clusters[r['id']] in reserved))
    labels, certificates = [], []
    for p, s in selected:
        rec = p['record']; start, end = p['start'], p['end']; clean = rec['text']; key = clean[start:end]
        construction = {'noun_gender': 'nominal', 'prep_case': 'prepositional', 'praesens_form': 'present', 'praeteritum_strong': 'preterite', 'partizip_ii': 'perfect', 'perfekt_aux': 'perfect', 'passive_aux': 'process_passive'}[p['skill']]
        facts = [Fact(name=k, value=v, source='independent_local_construction') for k, v in p['facts']]
        certificate = Certificate(pair_id=p['id'], rule_id=p['skill'] + ':' + RULE_VERSION, template=p['template'], subtype=p['subtype'], source_references=[Fact(name=c['ref'], value=json.dumps(c['raw'], ensure_ascii=False, sort_keys=True), source=c['line_hash']) for c in p['competitors']] + [Fact(name='attribution', value=rec['author'], source='https://tatoeba.org/en/sentences/show/' + rec['id'])], original_cells=[c['ref'] for c in p['cells']], competing_cells=([f'{g}:{case}:{surface}' for g, cells in ARTICLES.items() for case, surface in cells.items()] if p['skill'] in {'noun_gender', 'prep_case'} else [c['surface'] for c in p['competitors']]), transformation=facts, raw_sentence=rec['raw'], raw_to_nfc_offsets=nfc_offsets(rec['raw']), original_span=Span(start=nfc_offsets(rec['raw']).index(start), end=max(i for i, v in enumerate(nfc_offsets(rec['raw'])) if v == end)), changed_surface=p['bad'], gold_outcome='incorrect', gold_skills=[p['skill']], coverage_note='Local construction certificate only; dictionary absence is not exhaustive coverage. Corpus clean grammar is silver.')
        certificates.append(certificate)
        for variant, surface in [('clean', key), ('corrupted', p['bad'])]:
            corrupted = variant == 'corrupted'
            grammar = p['grammar'] if corrupted else 'valid'
            strength = ('construction_certified' if grammar in {'valid', 'invalid'} else 'unknown') if corrupted else 'corpus_silver'
            labels.append(Label(example_id=digest([p['id'], variant]), source_dataset='tatoeba', source_release='sha256:' + source['tatoeba_sha256'], source_manifest_hash=digest(source), source_record_id=rec['id'], writer_id=None, source_cluster_id=p['cluster'], split=s, pair_id=p['id'], variant=variant, clean_sentence=clean, candidate_sentence=clean[:start] + surface + clean[end:], key_span=Span(start=start, end=end), candidate_span=Span(start=start, end=start + len(surface)), key_surface=key, candidate_surface=surface, lemma_id='de:' + ('NOUN' if p['skill'] in {'noun_gender', 'prep_case'} else 'VERB') + ':' + p['lemma'], required_construction=construction, fixed_context_facts=facts, expected_form=Morph(**p['morph']), gold_outcome='incorrect' if corrupted else 'correct', gold_skills=[p['skill']] if corrupted else [], merlin_broad_group=None, task_validity='invalid' if corrupted else 'valid', grammaticality=grammar, grammar_label_strength=strength, label_origin='independent_rule', rule_or_annotation_id=certificate.rule_id, certificate_hash=digest(certificate), background='original'))
    # Nonidentical valid alternatives are source-listed indefinite article
    # cells under contracts that assess gender/case/number, not definiteness.
    # No replacement is treated as full-sentence grammatical gold.
    test_pairs = sorted([p for p, s in selected if s == 'test'], key=lambda p: order('controls', p['id'], seed=31415))
    valid_controls = 0
    for p in test_pairs:
        if p['skill'] not in {'noun_gender', 'prep_case'} or valid_controls >= 100:
            continue
        m = p['morph']; tags = {v for k, v in [('Nom', 'nominative'), ('Dat', 'dative'), ('Acc', 'accusative')] if m['case'] == k} | {k for k, v in GENDER.items() if v == m['gender']} | {'singular'}
        options = [c for c in determiners if tags <= set(c['tags'])]
        if not options:
            continue
        c = options[0]; clean_label = next(x for x in labels if x.pair_id == p['id'] and x.variant == 'clean')
        surface = c['surface'].title() if clean_label.key_span.start == 0 else c['surface']
        cert = certificates[[x.pair_id for x in certificates].index(p['id'])]
        control_cert = cert.model_copy(update={'pair_id': p['id'] + ':alternative', 'rule_id': 'source_indefinite_article_variant', 'gold_outcome': 'correct', 'gold_skills': [], 'changed_surface': surface, 'source_references': cert.source_references + [Fact(name=c['ref'], value=json.dumps(c['raw'], ensure_ascii=False, sort_keys=True), source=c['line_hash'])], 'subtype': 'same_assessed_tuple_indefinite_article'})
        certificates.append(control_cert)
        labels.append(clean_label.model_copy(update={'example_id': digest([p['id'], 'valid_alternative']), 'pair_id': control_cert.pair_id, 'variant': 'valid_alternative', 'candidate_surface': surface, 'candidate_sentence': clean_label.clean_sentence[:p['start']] + surface + clean_label.clean_sentence[p['end']:], 'candidate_span': Span(start=p['start'], end=p['start'] + len(surface)), 'grammaticality': 'unknown', 'grammar_label_strength': 'unknown', 'rule_or_annotation_id': control_cert.rule_id, 'certificate_hash': digest(control_cert)}))
        valid_controls += 1
    unknown_controls = 0
    for p in test_pairs[:100]:
        clean_label = next(x for x in labels if x.pair_id == p['id'] and x.variant == 'clean')
        surface = clean_label.key_surface + 'qq' if unknown_controls % 2 == 0 else 'anders'
        cert = certificates[[x.pair_id for x in certificates].index(p['id'])]
        control_cert = cert.model_copy(update={'pair_id': p['id'] + ':unknown', 'rule_id': 'unlicensed_string_control', 'gold_outcome': 'unknown', 'gold_skills': [], 'changed_surface': surface, 'subtype': 'spelling_noise' if unknown_controls % 2 == 0 else 'different_lemma'})
        certificates.append(control_cert)
        labels.append(clean_label.model_copy(update={'example_id': digest([p['id'], 'unknown_control']), 'pair_id': control_cert.pair_id, 'variant': 'unknown_control', 'candidate_surface': surface, 'candidate_sentence': clean_label.clean_sentence[:p['start']] + surface + clean_label.clean_sentence[p['end']:], 'candidate_span': Span(start=p['start'], end=p['start'] + len(surface)), 'gold_outcome': 'unknown', 'gold_skills': [], 'task_validity': 'unknown', 'grammaticality': 'unknown', 'grammar_label_strength': 'unknown', 'rule_or_annotation_id': control_cert.rule_id, 'certificate_hash': digest(control_cert)}))
        unknown_controls += 1
    variable_aux_controls = 0
    for p in test_pairs:
        entry = verbs.get(p['lemma'])
        if p['skill'] != 'partizip_ii' or not entry or entry['aux'] != {'haben', 'sein'} or variable_aux_controls >= 20:
            continue
        rec = p['record']; ts = list(TOKEN.finditer(rec['text']))
        pronoun, person, number = SUBJECTS[ts[0].group()]
        token = ts[1]
        original_aux = next((aux for aux in AUX_FORMS if AUX_FORMS[aux][pronoun] == token.group()), None)
        if original_aux is None:
            continue
        other = 'sein' if original_aux == 'haben' else 'haben'
        surface = AUX_FORMS[other][pronoun]
        base = next(x for x in labels if x.pair_id == p['id'] and x.variant == 'clean')
        cert = certificates[[x.pair_id for x in certificates].index(p['id'])]
        aux_cells = [c for c in entry['cells'] if 'auxiliary' in c['tags'] and 'perfect' in c['tags']]
        control_cert = cert.model_copy(update={'pair_id': p['id'] + ':variable_aux', 'rule_id': 'unresolved_variable_auxiliary_control', 'gold_outcome': 'unknown', 'gold_skills': [], 'changed_surface': surface, 'original_span': Span(start=token.start(), end=token.end()), 'subtype': 'variable_auxiliary_without_context_license', 'transformation': [Fact(name='subject', value=pronoun, source='fixed_overt_subject'), Fact(name='auxiliary_license', value='unresolved', source='both auxiliaries occur in source paradigm')], 'original_cells': [c['ref'] for c in aux_cells], 'source_references': cert.source_references + [Fact(name=c['ref'], value=json.dumps(c['raw'], ensure_ascii=False, sort_keys=True), source=c['line_hash']) for c in aux_cells], 'competing_cells': ['haben', 'sein']})
        certificates.append(control_cert)
        labels.append(base.model_copy(update={'example_id': digest([p['id'], 'variable_aux_control']), 'pair_id': control_cert.pair_id, 'variant': 'unknown_control', 'key_span': Span(start=token.start(), end=token.end()), 'candidate_span': Span(start=token.start(), end=token.start() + len(surface)), 'key_surface': token.group(), 'candidate_surface': surface, 'candidate_sentence': rec['text'][:token.start()] + surface + rec['text'][token.end():], 'required_construction': 'perfect', 'expected_form': Morph(pos='AUX', person=person, number=number, tense='Pres', verb_form='Fin'), 'fixed_context_facts': [Fact(name='subject', value=pronoun, source='fixed_overt_subject')], 'gold_outcome': 'unknown', 'gold_skills': [], 'task_validity': 'unknown', 'grammaticality': 'unknown', 'grammar_label_strength': 'unknown', 'rule_or_annotation_id': control_cert.rule_id, 'certificate_hash': digest(control_cert)}))
        variable_aux_controls += 1
    jsonl(output / 'reference_quality.jsonl', ({'pair_id': p['id'], **p['reference_quality'], 'whole_sentence_reviewed': False} for p, _ in selected))
    jsonl(output / 'followup_reviewer_sample.jsonl', [x for skill in ('passive_aux', 'praeteritum_strong', 'prep_case', 'perfekt_aux', 'praesens_form') for x in sorted([x for x in labels if x.gold_skills == [skill]], key=lambda x: order('followup_review', x.example_id, seed=31415))[:20]])
    jsonl(output / 'exclusions.jsonl', rejected)
    save(output / 'holdout.json', {'kind': 'lemma_holdout', 'heldout_lemmas': sorted(heldout), 'stress_clusters': sorted(stress_clusters), 'template_holdout': False, 'policy': 'All contexts with held-out lexical host lemmas are excluded from development and ordinary test.'})
    jsonl(output / 'reviewer_sample.jsonl', [x for skill in SKILLS for x in sorted([x for x in labels if x.gold_skills == [skill]], key=lambda x: order('review', x.example_id, seed=31415))[:20]])
    distributions = {skill: {s: {field: dict(Counter(str(p.get(field, p['morph'].get(field))) for p, split_name in selected if p['skill'] == skill and split_name == s)) for field in ('lemma', 'template', 'subtype', 'key_surface', 'number', 'person', 'tense')} for s in ('development', 'test', 'lemma_template_stress')} for skill in SKILLS}
    save(output / 'distributions.json', distributions)
    realized = {skill: {s: sum(p['skill'] == skill and sp == s for p, sp in selected) for s in ('development', 'test', 'lemma_template_stress')} for skill in SKILLS}
    report = {'source_counts': dict(counts), 'pairs_by_skill_split': realized, 'proposal_counts_by_skill': dict(Counter(p['skill'] for p in proposals)), 'exclusion_counts': dict(Counter(x['reason'] for x in rejected)), 'targets': {'development': 100, 'test': 500, 'lemma_template_stress': 100}, 'shortfalls': {skill: {s: n - realized[skill][s] for s, n in [('development', 100), ('test', 500), ('lemma_template_stress', 100)]} for skill in SKILLS}, 'length_strata': dict(Counter('preferred_8_25' if 8 <= len(TOKEN.findall(p['record']['text'])) <= 25 else 'short_or_long_retained' for p, _ in selected)), 'controls': {'valid_alternatives': valid_controls, 'unknown_ambiguous': unknown_controls + variable_aux_controls, 'variable_auxiliary': variable_aux_controls, 'status': 'Separate controls, outside primary error denominators; only locally certified alternatives, grammar unknown.'}, 'clustering': {'algorithm': 'Exact NFC whitespace + token 5gram Jaccard .9 deterministic connected components', 'code_sha256': file_hash(Path(__file__).with_name('common.py'))}, 'limitations': ['Test caps are 20 per lemma and 10 per exact local template (construction, host lemma and two tokens on each side of the slot). Caps are not relaxed to fill targets.', 'Shared dictionary assumptions are not independent of dictionary-based diagnosis.', 'Controls cover article variants (including syncretic surfaces), variable auxiliaries, noise and other lemmas; no separate underspecified-article ambiguous-outcome family is certified.']}
    write_dataset(output, labels, certificates, report)
    return report
