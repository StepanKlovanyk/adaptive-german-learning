"""The finite definite-article table, including syncretic readings.

Reference: IDS grammis, 'Definiter Artikel', inflection table:
https://grammis.ids-mannheim.de/kontrastive-grammatik/3979
This is a small authored grammatical rule table, not an imported dictionary dump.
"""
from delearn.domain.contracts import FormCell, Morph, SourceRef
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
