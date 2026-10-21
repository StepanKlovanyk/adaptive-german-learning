"""Answer-level acceptance above the unchanged, conservative feature diagnosis."""
from delearn.diagnosis.text import compare
from delearn.diagnosis.resources import FrozenLexicon
from delearn.domain.contracts import AnswerAcceptance, AnswerKey, Diagnosis, LearnerAnswer
from delearn.domain.normalization import normalize_answer

TRANSLITERATION = str.maketrans({'ä': 'ae', 'ö': 'oe', 'ü': 'ue', 'Ä': 'Ae',
                               'Ö': 'Oe', 'Ü': 'Ue', 'ß': 'ss'})


def accept_answer(key: AnswerKey, answer: LearnerAnswer, diagnosis: Diagnosis,
                  lexicon: FrozenLexicon) -> AnswerAcceptance | None:
    """Keep abstention for invalid, empty and explicit no-recall submissions.

    Positive dictionary licenses may add variants; absence of a license rejects
    the answer without asserting any grammatical violation.
    """
    if diagnosis.outcome == 'invalid_item' or answer.kind == 'dont_know' or not diagnosis.normalized_answer:
        return None
    if diagnosis.outcome == 'correct':
        return AnswerAcceptance(outcome='accepted', reason_code='diagnosis_correct')
    if diagnosis.outcome == 'incorrect':
        return AnswerAcceptance(outcome='not_accepted', reason_code='diagnosis_incorrect')
    if answer.kind == 'text':
        constraints = key.tested_constraints
        scope = sorted({lemma for c in constraints for lemma in c.lookup_lemma_ids})
        cells = lexicon.cells(scope)
        licensed = {normalize_answer(cell.surface, key.normalization_policy)[0]
                    for cell in cells if all(compare(cell, c)[1] for c in constraints)}
        spellings = sorted(set(key.accepted_answers) | licensed)
        surface = diagnosis.normalized_answer
        for spelling in spellings:
            if surface == spelling.translate(TRANSLITERATION) and surface != spelling:
                return AnswerAcceptance(outcome='accepted_with_note', reason_code='umlaut_transliteration',
                                        proper_spelling=spelling)
        for spelling in spellings:
            # lower(), unlike casefold(), never conflates ß with ss.
            if surface.lower() != spelling.lower():
                continue
            if any(c.expected_morph.pos == 'NOUN' for c in constraints):
                return AnswerAcceptance(outcome='not_accepted', reason_code='noun_case', proper_spelling=spelling)
            # A differently cased conflicting dictionary reading makes the
            # case distinction significant for this slot.
            significant = any(
                normalize_answer(cell.surface, key.normalization_policy)[0] != spelling
                and normalize_answer(cell.surface, key.normalization_policy)[0].lower() == spelling.lower()
                and not all(compare(cell, c)[1] for c in constraints) for cell in cells)
            if not significant:
                return AnswerAcceptance(outcome='accepted_with_note', reason_code='letter_case',
                                        proper_spelling=spelling)
    return AnswerAcceptance(outcome='not_accepted', reason_code='answer_mismatch')


def answer_verdict(answer: LearnerAnswer, diagnosis: Diagnosis) -> str:
    if answer.acceptance is None:
        return diagnosis.outcome
    return 'incorrect' if answer.acceptance.outcome == 'not_accepted' else 'correct'
