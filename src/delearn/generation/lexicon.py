"""Positive dictionary-cell projection; absence never certifies an invalid form."""
from __future__ import annotations

import json
from contextlib import closing
import sqlite3
from pathlib import Path

from delearn.domain.contracts import FormCell, Morph, SourceRef, require
from delearn.generation.models import Target
from delearn.repro import sha256


class LocalParadigms:
    """Read the resource builder's local database, pinning its byte-level revision.

    Contextual construction licenses still belong to the caller. This adapter does
    not infer government, auxiliary choice, exhaustive absence or distractors.
    """
    def __init__(self, path: Path, *, database_sha256: str, manifest_sha256: str):
        require(sha256(path) == database_sha256, 'Dictionary database hash mismatch')
        self.path, self.manifest_sha256 = path, manifest_sha256
        self.database_sha256 = database_sha256

    def cells(self, lemma_id: str, surface: str) -> list[FormCell]:
        language, pos, lemma = lemma_id.split(':', 2)
        require(language == 'de', 'German dictionary required')
        dictionary_pos = {'NOUN': 'noun', 'VERB': 'verb', 'AUX': 'verb', 'ADJ': 'adj'}.get(pos)
        require(dictionary_pos is not None, 'This raw dictionary has no canonical article table; supply the licensed article resource adapter')
        result = []
        with closing(sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            for row in db.execute('SELECT f.*,l.coverage FROM form_cell f JOIN lemma l USING(lemma_id) WHERE l.language_code=? AND l.pos=? AND l.lemma=? AND f.normalized_surface=? ORDER BY f.cell_id', (language, dictionary_pos, lemma, surface)):
                raw = json.loads(row['features_json'])
                morph = {'pos': pos}
                for name in ('case', 'gender', 'number', 'person', 'tense', 'mood', 'verb_form'):
                    value = raw.get(name)
                    if value is None or isinstance(value, list):
                        continue
                    value = {'Subj': 'Sub', 'ParticipleII': 'Part', 'Infinitive': 'Inf'}.get(value, value)
                    morph[name] = int(value) if name == 'person' else value
                if 'verb_form' not in morph and any(k in morph for k in ('person', 'mood', 'tense')):
                    morph['verb_form'] = 'Fin'
                sources = [SourceRef(dataset=s['dataset'], release=s['release'], record_id=str(s['record_id']),
                    artifact_sha256=s['artifact_sha256'], license_id=s['license_id'], attribution=s['attribution'], uri=s['source_uri'])
                    for s in db.execute('SELECT DISTINCT sr.* FROM source_record sr JOIN source_form sf USING(dataset,release,record_id) WHERE sf.cell_id=? ORDER BY sr.record_id', (row['cell_id'],))]
                result.append(FormCell(cell_id='kaikki:cell:' + str(row['cell_id']), lemma_id=lemma_id,
                    surface=row['normalized_surface'], morph=Morph.model_validate(morph), sources=sources, coverage=row['coverage']))
        return result

    def verify_target(self, target: Target) -> None:
        require(target.dictionary_manifest_sha256 == self.manifest_sha256, 'Target dictionary manifest changed')
        for cell in target.cells:
            require(cell in self.cells(cell.lemma_id, cell.surface), 'Selected key cell differs from the pinned dictionary')
