"""Local Tatoeba index with sentence-level licensing and reserved-ID exclusion."""
from __future__ import annotations

import bz2
import csv
from contextlib import closing
import re
import sqlite3
import unicodedata
from pathlib import Path

from delearn.domain.contracts import SourceRef, require
from delearn.generation.models import Candidate, Target, unique_span
from delearn.repro import canonical, sha256, digest


class TatoebaIndex:
    def __init__(self, path: Path):
        require(path.is_file(), 'Build a corpus index explicitly before retrieval')
        self.path = path

    @classmethod
    def build(cls, path: Path, detailed: Path, cc0: Path, *, detailed_sha256: str,
              cc0_sha256: str, release: str, reserved_ids: set[str]) -> dict:
        require(sha256(detailed) == detailed_sha256 and sha256(cc0) == cc0_sha256, 'Corpus source hash mismatch')
        require(not path.exists(), 'Corpus index already exists')
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.building')
        require(not temporary.exists(), 'Incomplete index exists; inspect it before rebuilding')
        with bz2.open(cc0, 'rt', encoding='utf-8', newline='') as stream:
            public_ids = {row[0] for row in csv.reader(stream, delimiter='\t') if row}
        counts = {'read': 0, 'indexed': 0, 'reserved': 0, 'missing_author': 0, 'not_german': 0}
        try:
            with closing(sqlite3.connect(temporary)) as db, db:
                db.executescript('CREATE TABLE sentences(id TEXT PRIMARY KEY,sentence TEXT NOT NULL,source TEXT NOT NULL);'
                    'CREATE TABLE tokens(token TEXT NOT NULL,id TEXT NOT NULL,PRIMARY KEY(token,id));'
                    'CREATE TABLE metadata(body TEXT NOT NULL);')
                with bz2.open(detailed, 'rt', encoding='utf-8', newline='') as stream:
                    for row in csv.reader(stream, delimiter='\t'):
                        counts['read'] += 1
                        require(len(row) == 6 and row[0].isdigit(), 'Unexpected detailed Tatoeba export schema')
                        sid, language, sentence, author, _, _ = row
                        if language != 'deu':
                            counts['not_german'] += 1
                            continue
                        if sid in reserved_ids:
                            counts['reserved'] += 1
                            continue
                        is_cc0 = sid in public_ids
                        if not is_cc0 and (not author or author == '\\N'):
                            counts['missing_author'] += 1
                            continue
                        require(sentence == unicodedata.normalize('NFC', sentence), 'Non-NFC corpus row requires explicit preprocessing')
                        source = SourceRef(dataset='tatoeba', release=release, record_id=sid,
                            artifact_sha256=detailed_sha256, license_id='CC0-1.0' if is_cc0 else 'CC-BY-2.0-FR',
                            attribution='Tatoeba sentence ' + sid + (' (CC0)' if is_cc0 else ' by ' + author),
                            uri='https://tatoeba.org/en/sentences/show/' + sid)
                        db.execute('INSERT INTO sentences VALUES(?,?,?)', (sid, sentence, canonical(source.model_dump(mode='json')).decode()))
                        db.executemany('INSERT INTO tokens VALUES(?,?)', [(t, sid) for t in sorted(set(re.findall(r'\w+', sentence)))])
                        counts['indexed'] += 1
                metadata = {'release': release, 'detailed_sha256': detailed_sha256, 'cc0_sha256': cc0_sha256,
                            'reserved_ids_sha256': digest(sorted(reserved_ids)), 'counts': counts}
                db.execute('INSERT INTO metadata VALUES(?)', (canonical(metadata).decode(),))
                db.commit()
            temporary.replace(path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
        return metadata

    def search(self, target: Target, *, reserved_ids: set[str], limit: int = 2) -> list[Candidate]:
        require(1 <= limit <= 2, 'Retrieval is bounded to two candidate contexts')
        parts = re.findall(r'\w+', target.required_surface)
        require(bool(parts), 'Searchable target required')
        result = []
        with closing(sqlite3.connect(self.path.resolve().as_uri() + '?mode=ro', uri=True)) as db:
            for sid, sentence, source in db.execute('SELECT s.id,s.sentence,s.source FROM tokens t JOIN sentences s USING(id) WHERE t.token=? ORDER BY CAST(s.id AS INTEGER),s.id', (parts[0],)):
                if sid in reserved_ids or not 8 <= len(sentence.split()) <= 25 or len(sentence) > 240:
                    continue
                try:
                    unique_span(sentence, target.required_surface)
                except ValueError:
                    continue
                result.append(Candidate(sentence=sentence, source_kind='tatoeba', sources=[SourceRef.model_validate_json(source)], cluster_id='tatoeba:' + sid))
                if len(result) == limit:
                    break
        return result
