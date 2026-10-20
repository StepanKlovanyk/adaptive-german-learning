"""The finite definite-article table, including syncretic readings.

Reference: IDS grammis, 'Definiter Artikel', inflection table:
https://grammis.ids-mannheim.de/kontrastive-grammatik/3979
This is a small authored grammatical rule table, not an imported dictionary dump.
"""
from delearn.domain.contracts import Constraint, FormCell, Morph, SourceRef, require
from delearn.repro import digest

ARTICLE_LEMMA_ID = 'de:DET:definite'
ARTICLE_TABLE = {
    'Nom': ('der', 'das', 'die', 'die'),
    'Acc': ('den', 'das', 'die', 'die'),
    'Dat': ('dem', 'dem', 'der', 'den'),
    'Gen': ('des', 'des', 'der', 'der'),
}
ARTICLE_TABLE_SHA256 = digest(ARTICLE_TABLE)
ARTICLE_SOURCE = SourceRef(dataset='ids_grammis_rule', release='definite_article_table_v1',
                           record_id='definite-article-inflection', artifact_sha256=ARTICLE_TABLE_SHA256,
                           license_id='authored-grammatical-rule', attribution='IDS grammis: Definiter Artikel; authored rule transcription.',
                           uri='https://grammis.ids-mannheim.de/kontrastive-grammatik/3979')

MIT_URI = 'https://grammis.ids-mannheim.de/praepositionen/299660'
MIT_SOURCE = SourceRef(dataset='ids_grammis_rule', release='construction_rules_v1', record_id='mit_dative',
                       artifact_sha256=digest({'uri': MIT_URI, 'assertion': 'mit governs an NP in Dativ'}),
                       license_id='authored-grammatical-rule',
                       attribution='IDS grammis; authored narrow grammatical rule transcription.', uri=MIT_URI)
MIT_CASE_CONTRASTS = {'case': ['Acc', 'Nom']}
ARTICLE_FAMILY_CONTRASTS = {('prep_case', 'prepositional'): MIT_CASE_CONTRASTS}


def resolved_contrasts(constraint: Constraint) -> dict[str, list[str]]:
    """Stored declarations override sourced family defaults without editing keys."""
    family = {}
    if (constraint.expected_morph.case == 'Dat' and constraint.government_rule_id is not None
            and MIT_SOURCE in constraint.evidence_sources):
        family = ARTICLE_FAMILY_CONTRASTS.get((constraint.skill, constraint.construction), {})
    return {**family, **constraint.contrasts}


def resolved_reading(constraint: Constraint) -> Morph:
    """Complete the expected reading with fixed, non-assessed context facts."""
    values = constraint.expected_morph.model_dump()
    if constraint.hard_context_morph is not None:
        for feature, value in constraint.hard_context_morph.model_dump(exclude_none=True).items():
            if feature == 'pos' or feature in constraint.assessed_feature_names:
                continue
            require(values[feature] is None or values[feature] == value, 'Conflicting fixed article facts')
            values[feature] = value
    return Morph.model_validate(values)


def article_cells() -> list[FormCell]:
    cells = []
    for case, surfaces in ARTICLE_TABLE.items():
        for index, surface in enumerate(surfaces):
            gender = ('Masc', 'Neut', 'Fem', None)[index]
            number = 'Plur' if index == 3 else 'Sing'
            cells.append(FormCell(cell_id=f'definite.{case.lower()}.{number.lower()}.{(gender or "all").lower()}.v1',
                                  lemma_id=ARTICLE_LEMMA_ID, surface=surface,
                                  morph=Morph(pos='DET', case=case, gender=gender, number=number),
                                  sources=[ARTICLE_SOURCE], coverage='enumerated'))
    return cells


def contrast_observable(expected: Morph, contrast: Morph, paradigm: list[FormCell]) -> bool:
    """Whether two case/gender readings have disjoint article surface sets."""
    differences = [f for f in Morph.model_fields if getattr(expected, f) != getattr(contrast, f)]
    require(differences in (['case'], ['gender']), 'Contrast must change exactly case or gender')
    for reading in (expected, contrast):
        require(reading.pos == 'DET' and reading.case is not None and reading.number is not None,
                'Article contrast requires case and number')
        require((reading.number == 'Sing' and reading.gender is not None)
                or (reading.number == 'Plur' and reading.gender is None), 'Invalid article gender/number')
    surfaces = [{cell.surface for cell in paradigm if cell.morph == reading}
                for reading in (expected, contrast)]
    require(all(surfaces), 'Contrast reading missing from paradigm')
    return surfaces[0].isdisjoint(surfaces[1])


def feature_observable(expected: Morph, feature: str, competitors: list[str] | None = None) -> bool:
    """Compare declared competitors, or every other value when undeclared."""
    if feature not in {'case', 'gender'}:
        return True
    values = ('Nom', 'Acc', 'Dat', 'Gen') if feature == 'case' else ('Masc', 'Fem', 'Neut')
    require(getattr(expected, feature) in values, 'Unknown assessed article value')
    competitors = [value for value in values if value != getattr(expected, feature)] if competitors is None else competitors
    require(bool(competitors) and set(competitors) <= set(values)
            and getattr(expected, feature) not in competitors, 'Invalid article competitors')
    paradigm = article_cells()
    return all(contrast_observable(expected, expected.model_copy(update={feature: value}), paradigm)
               for value in competitors)
