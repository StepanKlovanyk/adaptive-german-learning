"""Read-only adapter from the local raw paradigm store to domain form cells."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from delearn.domain.contracts import FormCell, Morph, SourceRef, require
from delearn.diagnosis.resources import EnumerationCertificate, FrozenLexicon, SlotLicense


def load_lexicon(database: Path, lemma_ids: list[str], manifest_sha256: str, *,
                 licenses: list[SlotLicense], enumeration: list[EnumerationCertificate] | None = None) -> FrozenLexicon:
    """Caller supplies the frozen resource manifest, never an implicit local path.

    Multi-valued source features remain unknown; they are not turned into an
    unlicensed Cartesian product. Raw source cell IDs remain stable in provenance.
    Kaikki's observed forms remain partial unless reviewed coverage is supplied.
    """
    require(database.is_file(), 'Local paradigm database missing')
    connection = sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)
    connection.row_factory = sqlite3.Row
    cells = []
    try:
        for lemma_id in sorted(set(lemma_ids)):
            language, pos, lemma = lemma_id.split(':', 2)
            require(language == 'de' and pos in {'VERB', 'AUX', 'NOUN', 'ADJ'}, 'Unsupported lemma identity')
            raw_pos = {'VERB': 'verb', 'AUX': 'verb', 'NOUN': 'noun', 'ADJ': 'adj'}[pos]
            rows = connection.execute(
                'SELECT f.* FROM form_cell f JOIN lemma l USING(lemma_id) WHERE l.language_code=? AND l.pos=? AND l.lemma=? ORDER BY f.cell_id',
                ('de', raw_pos, lemma)).fetchall()
            for row in rows:
                features = json.loads(row['features_json'])
                values = {}
                allowed = {
                    'case': {'Nom', 'Acc', 'Dat', 'Gen'}, 'gender': {'Masc', 'Fem', 'Neut'},
                    'number': {'Sing', 'Plur'}, 'tense': {'Pres', 'Past'}, 'mood': {'Ind', 'Sub', 'Imp'},
                    'verb_form': {'Inf', 'Part', 'Fin'},
                }
                translate = {'Subj': 'Sub', 'ParticipleII': 'Part', 'Infinitive': 'Inf'}
                for feature, valid in allowed.items():
                    value = features.get(feature)
                    if isinstance(value, str):
                        value = translate.get(value, value)
                        if value in valid:
                            values[feature] = value
                if features.get('person') in ('1', '2', '3'):
                    values['person'] = int(features['person'])
                if pos in {'VERB', 'AUX'} and 'verb_form' not in values and ('person' in values or 'mood' in values):
                    values['verb_form'] = 'Fin'
                if pos == 'AUX' and lemma in {'haben', 'sein', 'werden'}:
                    values['auxiliary'] = lemma
                sources = [SourceRef(dataset=s['dataset'], release=s['release'], record_id=str(s['record_id']) + ':' + str(s['form_index']),
                                     artifact_sha256=s['artifact_sha256'], license_id=s['license_id'], attribution=s['attribution'], uri=s['source_uri'])
                           for s in connection.execute('SELECT sr.*, sf.form_index FROM source_form sf JOIN source_record sr USING(dataset,release,record_id) WHERE sf.cell_id=? ORDER BY sf.record_id,sf.form_index', (row['cell_id'],))]
                cells.append(FormCell(cell_id='kaikki:' + str(row['cell_id']) + ':' + pos.lower(), lemma_id=lemma_id,
                                      surface=row['surface'], morph=Morph(pos=pos, **values), sources=sources, coverage='partial'))
    finally:
        connection.close()
    return FrozenLexicon(cells, manifest_sha256, licenses=licenses, enumeration=enumeration or [])
