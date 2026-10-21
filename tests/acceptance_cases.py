"""Small sourced-form controls for answer acceptance, not a precision estimate."""
from delearn.domain.contracts import Constraint, Exercise, LearnerAnswer, Morph
from delearn.storage.repository import payload_hash
from tests.diagnosis_cases import SOURCE, cell, task


def acceptance_task(lemma, spelling, other=None, *, pos='VERB', complete=False, variants=()):
    lemma_id = 'de:' + pos + ':' + lemma
    participle = spelling == 'geblieben'
    morph = (Morph(pos='VERB', verb_form='Part') if participle else
             Morph(pos='VERB', person=3, number='Sing', tense='Pres', verb_form='Fin') if pos == 'VERB'
             else Morph(pos=pos, case='Acc', gender='Masc' if pos == 'NOUN' else 'Fem', number='Sing'))
    skill = 'partizip_ii' if participle else 'praesens_form' if pos == 'VERB' else 'prep_case'
    expected = cell(lemma_id, spelling, morph, 'expected')
    cells = [expected] + [cell(lemma_id, variant, morph, 'variant' + str(i)) for i, variant in enumerate(variants)]
    if other is not None:
        changed = (morph.model_copy(update={'tense': 'Past'}) if other == 'las' else
                   morph if participle else morph.model_copy(update={'person': 2}) if pos == 'VERB'
                   else morph.model_copy(update={'case': 'Dat'}))
        cells.append(cell('de:VERB:gehen' if other == 'gegangen' else lemma_id, other, changed, 'other'))
    c = Constraint(constraint_id='answer-' + lemma, skill=skill,
                   kind='paradigm_cell' if pos == 'VERB' else 'governed_case',
                   target_lemma_id=lemma_id, lookup_lemma_ids=[lemma_id],
                   assessed_feature_names=['verb_form'] if participle else ['person', 'tense'] if pos == 'VERB' else ['case'],
                   expected_cells=[expected.cell_id], expected_morph=morph,
                   fixed_context_spans=[], construction='perfect' if participle else 'present' if pos == 'VERB' else 'prepositional',
                   government_rule_id=None if pos == 'VERB' else 'case-context', evidence_sources=[SOURCE])
    key, lexicon = task(cells, [expected.cell_id], c, complete=complete,
                        sentence='Das Wort ist {gap}.')
    exercise = Exercise(exercise_id=key.exercise_id, revision=1, presentation_id='presentation',
                        format='type_form', sentence_with_marker=key.masked_sentence(),
                        instruction_code='fill_participle' if participle else 'fill_present' if pos == 'VERB' else 'fill_case',
                        target_lemma=lemma, choices=[], topics=['general'], attribution=[],
                        estimated_seconds=60, expires_at_ms=None)
    return key, lexicon, exercise


def learner_answer(exercise, raw=None, *, kind='text'):
    answer = LearnerAnswer(answer_id='answer', presentation_id=exercise.presentation_id,
                           exercise_id=exercise.exercise_id, exercise_revision=exercise.revision,
                           submitted_at_ms=2000, kind=kind, raw_text=raw, choice_id=None,
                           elapsed_ms=1000, idempotency_key='request', payload_sha256='0' * 64)
    return answer.model_copy(update={'payload_sha256': payload_hash(answer)})


def acceptance_bank(*tasks):
    from delearn.api.models import BankBundle, BankEntry, Material
    from delearn.diagnosis import approved_rules
    from delearn.domain.boundaries import template_hash
    from delearn.learning.predictor import FrozenHLR, UnitEncoding
    from delearn.repro import digest
    from tests.e2e.support import bundle

    template = bundle()[0].entries[0]
    entries, encodings = [], []
    for key, lexicon, exercise in tasks:
        th = template_hash(exercise)
        stages = [stage.model_copy(update={'contract_sha256': key.contract_sha256,
                   'resource_manifest_sha256': lexicon.manifest_sha256,
                   'exercise_template_sha256': th}) for stage in template.item.validation]
        item = template.item.model_copy(update={'item_id': key.exercise_id, 'answer_key': key,
            'target_skill': key.tested_constraints[0].skill, 'exercise_template_sha256': th,
            'source_sentence_cluster_id': key.exercise_id, 'validation': stages})
        scope = sorted({lemma for c in key.tested_constraints for lemma in c.lookup_lemma_ids})
        material = Material(cells=lexicon.cells(scope), manifest_sha256=lexicon.manifest_sha256,
                            licenses=[lexicon.license(c) for c in key.tested_constraints],
                            enumeration=lexicon._enumeration, rules=approved_rules(lexicon), certificates=[])
        entries.append(BankEntry(item=item, exercise=exercise, material=material))
        encodings.append(UnitEncoding(unit=key.target_units[0]))
    predictor = FrozenHLR(('bias', 'unit_success', 'unit_failure', 'lemma_success', 'lemma_failure'),
                          (-1., 1.3, -.25, .15, -.1), encodings,
                          model_sha256=digest('authored-control-coefficients'))
    return BankBundle(entries=entries), predictor
