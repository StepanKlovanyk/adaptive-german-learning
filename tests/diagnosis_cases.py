"""Authored miniature paradigms and task contracts, not evaluation data.

The small fixture coverage certificates apply only to these declared pedagogical
inventories. They do not assert that an imported dictionary is exhaustive.
"""
from delearn.domain.contracts import Constraint, FormCell, Morph, SourceRef, UnitRef
from delearn.diagnosis.articles import ARTICLE_LEMMA_ID, article_cells
from delearn.diagnosis.keys import build_key
from delearn.diagnosis.resources import EnumerationCertificate, FrozenLexicon, SlotLicense
from delearn.repro import digest

SOURCE = SourceRef(dataset='authored-fixture', release='1.0', record_id='miniature-paradigms',
                   artifact_sha256=digest('authored-miniature-paradigms-v1'), license_id='project-authored',
                   attribution='Handcrafted software test fixture, not independent evaluation gold.', uri='urn:delearn:authored-paradigms')
PERSONS = [(1, 'Sing'), (2, 'Sing'), (3, 'Sing'), (1, 'Plur'), (2, 'Plur'), (3, 'Plur')]
AUX = {'sein': ['bin', 'bist', 'ist', 'sind', 'seid', 'sind'],
       'haben': ['habe', 'hast', 'hat', 'haben', 'habt', 'haben'],
       'werden': ['werde', 'wirst', 'wird', 'werden', 'werdet', 'werden']}
PRESENT = {'fahren': ['fahre', 'fährst', 'fährt', 'fahren', 'fahrt', 'fahren'],
           'gehen': ['gehe', 'gehst', 'geht', 'gehen', 'geht', 'gehen']}
PAST = {'fahren': ['fuhr', 'fuhrst', 'fuhr', 'fuhren', 'fuhrt', 'fuhren'],
        'gehen': ['ging', 'gingst', 'ging', 'gingen', 'gingt', 'gingen']}
PARTICIPLES = [('machen', 'gemacht'), ('arbeiten', 'gearbeitet'), ('lernen', 'gelernt'),
               ('kaufen', 'gekauft'), ('spielen', 'gespielt'), ('sagen', 'gesagt'),
               ('fragen', 'gefragt'), ('suchen', 'gesucht'), ('wohnen', 'gewohnt'),
               ('öffnen', 'geöffnet'), ('gehen', 'gegangen'), ('fahren', 'gefahren')]


def cell(lemma, surface, morph, suffix):
    return FormCell(cell_id=lemma + ':' + suffix, lemma_id=lemma, surface=surface, morph=morph,
                    sources=[SOURCE], coverage='enumerated')


def resource(cells, c, *, complete=True, alternatives=(), sentence='{gap}'):
    manifest = digest([x.model_dump(mode='json') for x in cells])
    license = SlotLicense(license_id=c.auxiliary_license_id or c.government_rule_id or c.constraint_id,
                          target_lemma_id=c.target_lemma_id, construction=c.construction,
                          lookup_lemma_ids=c.lookup_lemma_ids, expected_morph=c.expected_morph,
                          context_sha256=digest(sentence), sources=[SOURCE], grammatical_alternative_cell_ids=list(alternatives))
    lexicon = FrozenLexicon(cells, manifest, licenses=[license])
    coverage = EnumerationCertificate(scope_lemma_ids=c.lookup_lemma_ids, construction=c.construction,
                                      resource_manifest_sha256=manifest, cells_sha256=lexicon.inventory_hash(c.lookup_lemma_ids),
                                      sources=[SOURCE], rationale='Exhaustive enumeration of this handcrafted miniature fixture inventory.')
    return FrozenLexicon(cells, manifest, licenses=[license], enumeration=[coverage] if complete else [])


def task(cells, expected_ids, c, *, complete=True, alternatives=(), sentence='{gap}', host=None):
    lexicon = resource(cells, c, complete=complete, alternatives=alternatives, sentence=sentence)
    host = host or c.target_lemma_id.split(':', 2)[2]
    pos = c.target_lemma_id.split(':')[1]
    # A unit has one slot kind (and so one planning weight): case drills use their own form of the host noun.
    form_id = 'authored.case.v1' if c.skill == 'prep_case' else 'authored.slot.v1'
    unit = UnitRef(unit_id=c.target_lemma_id + '|' + form_id, lemma_id=c.target_lemma_id, lemma=host,
                   form_id=form_id, form=Morph(pos=pos))
    key = build_key(key_id='key-' + c.constraint_id, exercise_id='exercise-' + c.constraint_id, revision=1,
                    sentence_with_marker=sentence, canonical_cell_id=expected_ids[0], accepted_cell_ids=expected_ids,
                    target_unit=unit, constraints=[c], lexicon=lexicon)
    return key, lexicon


def article_tasks(skill):
    cells = article_cells()
    singular = [x for x in cells if x.morph.number == 'Sing']
    selected = singular if skill == 'noun_gender' else (
        [x for case in ('Acc', 'Gen', 'Dat') for x in singular if x.morph.case == case]
        + [x for case in ('Acc', 'Dat', 'Gen') for x in cells if x.morph.number == 'Plur' and x.morph.case == case])
    cases = []
    for index, expected in enumerate(selected):
        host = 'Leute' if expected.morph.number == 'Plur' else {'Masc': 'Mann', 'Neut': 'Kind', 'Fem': 'Frau'}[expected.morph.gender]
        noun = {'Mann': 'Mannes', 'Kind': 'Kindes'}.get(host, host) if expected.morph.case == 'Gen' else 'Leuten' if host == 'Leute' and expected.morph.case == 'Dat' else host
        sentence = {'Nom': 'Hier wartet {gap} ' + noun + '.',
                    'Acc': 'Das Geschenk ist für {gap} ' + noun + '.',
                    'Dat': 'Ich spreche mit {gap} ' + noun + '.',
                    'Gen': 'Angesichts {gap} ' + noun + ' ändert sie ihre Meinung.'}[expected.morph.case]
        # Gender tests use case and number as independent hard facts. Case tests
        # use noun gender and number, never the requested case as a hard filter.
        names = ['gender'] if skill == 'noun_gender' else ['case']
        hard = Morph(pos='DET', number=expected.morph.number, case=expected.morph.case if skill == 'noun_gender' else None,
                     gender=expected.morph.gender if skill == 'prep_case' else None)
        c = Constraint(constraint_id=skill + '-' + str(index), skill=skill,
                       kind='noun_gender' if skill == 'noun_gender' else 'governed_case',
                       target_lemma_id='de:NOUN:' + host, lookup_lemma_ids=[ARTICLE_LEMMA_ID],
                       assessed_feature_names=names, expected_cells=[expected.cell_id], expected_morph=expected.morph,
                       fixed_context_spans=[], construction='nominal' if skill == 'noun_gender' else 'prepositional',
                       government_rule_id='fixed-government' if skill == 'prep_case' else None,
                       evidence_sources=[SOURCE], hard_context_morph=hard, hard_context_source_ids=['fixed-noun-facts'])
        # Dat/Gen Masc and Neut syncretism is deliberately NOT labeled wrong.
        wrong_gender = {'der': 'die', 'den': 'die', 'das': 'die', 'die': 'der', 'dem': 'der', 'des': 'der'}
        wrong_case = {'der': 'dem', 'das': 'dem', 'die': 'der', 'den': 'dem', 'dem': 'den', 'des': 'dem'}
        # For feminine Dat/Gen 'der' use 'die'; for feminine Nom/Acc use 'der'.
        wrong = wrong_gender[expected.surface] if skill == 'noun_gender' else wrong_case[expected.surface]
        if skill == 'noun_gender' and expected.morph.gender == 'Fem' and expected.morph.case in {'Acc', 'Dat', 'Gen'}:
            wrong = {'Acc': 'den', 'Dat': 'dem', 'Gen': 'des'}[expected.morph.case]
        if skill == 'prep_case' and expected.morph.gender == 'Fem':
            wrong = 'die' if expected.surface == 'der' else 'der'
        if skill == 'prep_case' and expected.morph.gender == 'Neut' and expected.surface == 'dem':
            wrong = 'das'
        if expected.morph.number == 'Plur':
            wrong = 'den' if expected.morph.case == 'Acc' else 'die'
        cases.append((*task(cells, [expected.cell_id], c, sentence=sentence), expected.surface, wrong))
    return cases


def verb_cells(lemma, present, past):
    lemma_id = 'de:VERB:' + lemma
    out = []
    for tense, forms in [('Pres', present), ('Past', past)]:
        for i, ((person, number), surface) in enumerate(zip(PERSONS, forms)):
            out.append(cell(lemma_id, surface, Morph(pos='VERB', person=person, number=number,
                                                   tense=tense, mood='Ind', verb_form='Fin'), tense + str(i)))
    return out


def verb_tasks(skill):
    tasks = []
    if skill in {'praesens_form', 'praeteritum_strong'}:
        for lemma in PRESENT:
            cells = verb_cells(lemma, PRESENT[lemma], PAST[lemma])
            for i in range(6):
                expected = cells[(0 if skill == 'praesens_form' else 6) + i]
                # Wrong tense is explicitly assessed, not a focus-label heuristic.
                wrong = (PAST if skill == 'praesens_form' else PRESENT)[lemma][i]
                c = Constraint(constraint_id=skill + '-' + lemma + str(i), skill=skill, kind='paradigm_cell',
                               target_lemma_id=expected.lemma_id, lookup_lemma_ids=[expected.lemma_id],
                               assessed_feature_names=['person', 'number', 'tense', 'verb_form', 'licensed_form'],
                               expected_cells=[expected.cell_id], expected_morph=expected.morph, fixed_context_spans=[],
                               construction='present' if skill == 'praesens_form' else 'preterite', evidence_sources=[SOURCE])
                subject = ('Ich', 'Du', 'Das Kind', 'Wir', 'Ihr', 'Die Kinder')[i]
                sentence = subject + ' {gap} ' + ('heute' if skill == 'praesens_form' else 'damals') + ' zur Schule.'
                tasks.append((*task(cells, [expected.cell_id], c, sentence=sentence), expected.surface, wrong))
    elif skill == 'partizip_ii':
        for lemma, participle in PARTICIPLES:
            lemma_id = 'de:VERB:' + lemma
            expected = cell(lemma_id, participle, Morph(pos='VERB', verb_form='Part'), 'part')
            infinitive = cell(lemma_id, lemma, Morph(pos='VERB', verb_form='Inf'), 'inf')
            c = Constraint(constraint_id=skill + '-' + lemma, skill=skill, kind='paradigm_cell', target_lemma_id=lemma_id,
                           lookup_lemma_ids=[lemma_id], assessed_feature_names=['verb_form', 'licensed_form'],
                           expected_cells=[expected.cell_id], expected_morph=expected.morph, fixed_context_spans=[],
                           construction='perfect', evidence_sources=[SOURCE])
            sentence = {
                'machen': 'Ich habe es {gap}.', 'arbeiten': 'Ich habe gestern {gap}.',
                'lernen': 'Ich habe gestern {gap}.', 'kaufen': 'Ich habe ein Buch {gap}.',
                'spielen': 'Ich habe Fußball {gap}.', 'sagen': 'Ich habe es {gap}.',
                'fragen': 'Ich habe die Lehrerin {gap}.', 'suchen': 'Ich habe den Schlüssel {gap}.',
                'wohnen': 'Ich habe früher hier {gap}.', 'öffnen': 'Ich habe die Tür {gap}.',
                'gehen': 'Ich bin zur Schule {gap}.', 'fahren': 'Ich bin nach Berlin {gap}.',
            }[lemma]
            tasks.append((*task([expected, infinitive], [expected.cell_id], c, sentence=sentence), participle, lemma))
    else:
        cells = [cell('de:AUX:' + aux, surface, Morph(pos='AUX', auxiliary=aux, person=person, number=number,
                                                    tense='Pres', mood='Ind', verb_form='Fin'), str(i))
                 for aux, forms in AUX.items() for i, ((person, number), surface) in enumerate(zip(PERSONS, forms))]
        for host in (('gehen', 'arbeiten') if skill == 'perfekt_aux' else ('impfen', 'prüfen')):
            for i in range(6):
                aux = 'werden' if skill == 'passive_aux' else 'sein' if host == 'gehen' else 'haben'
                expected = next(x for x in cells if x.lemma_id == 'de:AUX:' + aux and x.cell_id.endswith(':' + str(i)))
                wrong_aux = 'sein' if aux != 'sein' else 'haben'
                c = Constraint(constraint_id=skill + '-' + host + str(i), skill=skill,
                               kind='perfect_auxiliary' if skill == 'perfekt_aux' else 'process_passive_auxiliary',
                               target_lemma_id='de:VERB:' + host, lookup_lemma_ids=sorted({'de:AUX:' + a for a in AUX}),
                               assessed_feature_names=['auxiliary'], expected_cells=[expected.cell_id], expected_morph=expected.morph,
                               fixed_context_spans=[], construction='perfect' if skill == 'perfekt_aux' else 'process_passive',
                               auxiliary_license_id='contextual-aux-' + host + str(i), evidence_sources=[SOURCE])
                alternatives = [x.cell_id for x in cells if x.lemma_id == 'de:AUX:sein'
                                and x.morph.person == expected.morph.person and x.morph.number == expected.morph.number] if skill == 'passive_aux' else []
                subject = ('Ich', 'Du', 'Das Kind', 'Wir', 'Ihr', 'Die Kinder')[i]
                ending = 'zur Schule gegangen.' if host == 'gehen' else 'gestern gearbeitet.' if host == 'arbeiten' else 'bereits geimpft.' if host == 'impfen' else 'bereits geprüft.'
                sentence = subject + ' {gap} ' + ending
                tasks.append((*task(cells, [expected.cell_id], c, alternatives=alternatives, sentence=sentence), expected.surface, AUX[wrong_aux][i]))
    return tasks


def all_tasks():
    result = {}
    for skill in ('noun_gender', 'prep_case', 'perfekt_aux', 'partizip_ii', 'praeteritum_strong', 'praesens_form', 'passive_aux'):
        result[skill] = article_tasks(skill) if skill in {'noun_gender', 'prep_case'} else verb_tasks(skill)
    return result
