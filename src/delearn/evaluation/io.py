"""Split-scoped reading and immutable row-first reporting, no implicit test access."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
import polars as pl
import numpy as np
import yaml

from delearn.domain.contracts import require
from delearn.evaluation_data.records import ModelInput, Label
from delearn.repro import canonical, digest, sha256, save_json, environment, source_inventory
from .records import Gold


def read_inputs(data: Path, split='development', *, allow_test=False):
    require(split == 'development' or allow_test, 'Test access requires explicit authorization')
    require(split in {'development', 'test', 'lemma_template_stress'}, 'Unknown split')
    manifest_path = data / (split + '_manifest.json')
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    require(manifest['split'] == split, 'Split manifest mismatch')
    path = data / 'inputs' / (split + '.jsonl')
    seal = json.loads((data / 'sealed_manifest.json').read_text(encoding='utf8'))
    # Authenticate only the requested split, never open/hash the other split files.
    inventory = {a['name']: a for a in seal['artifacts']}
    for p in (path, manifest_path):
        a = inventory[p.relative_to(data).as_posix()]
        require(p.stat().st_size == a['bytes'] and sha256(p) == a['sha256'], 'Requested split differs from seal')
    rows = [ModelInput.model_validate_json(line) for line in path.read_text(encoding='utf8').splitlines()]
    for row in rows:
        require(row.canonical_sentence[row.key_span.start:row.key_span.end]==row.key_surface and
                row.candidate_sentence[row.candidate_span.start:row.candidate_span.end]==row.candidate_surface,
                'Blind slot span/surface mismatch')
        require(row.canonical_sentence[:row.key_span.start]==row.candidate_sentence[:row.candidate_span.start] and
                row.canonical_sentence[row.key_span.end:]==row.candidate_sentence[row.candidate_span.end:], 'Blind input is not one isolated slot')
    ids = [r.example_id for r in rows]
    require(len(ids) == len(set(ids)) and set(ids) == set(manifest['example_ids']), 'Split attempted IDs differ')
    return rows, {'seal_sha256': sha256(data / 'sealed_manifest.json'), 'input_sha256': sha256(path),
                  'split_manifest_sha256': sha256(manifest_path), 'split': split,
                  'reviewer_status': seal['reviewer_status'], 'builder_commit': seal['source_commit']}


def check_gold_path(path: Path, *, split='development'):
    """Reject forbidden artifact names before hashing or opening their bytes."""
    require(path.name != 'labels.jsonl', 'Supply separately exported split gold, not the mixed-split labels artifact')
    require(split!='development' or 'test' not in path.stem.replace('_','-').replace('.','-').split('-'),
            'Development cannot open a test-named gold artifact')


def read_gold(path: Path, ids, *, split='development', frozen_subset=False):
    # In development mode the combined builder artifact is off-limits, including
    # "verify_seal", which would traverse every test file and gold row.
    check_gold_path(path, split=split)
    rows = []
    for line in path.read_text(encoding='utf8').splitlines():
        body = json.loads(line)
        if 'gold_outcome' in body:
            label = Label.model_validate(body)
            require(label.split == split, 'Gold file contains another split')
            rows.append(Gold.from_label(label))
        else:
            require(body.pop('split') == split, 'Split-scoped gold required')
            rows.append(Gold.model_validate(body))
    found={g.example_id for g in rows}
    require(len(rows)==len(found) and (set(ids)<=found if frozen_subset else set(ids)==found), 'Gold join must equal attempted IDs or cover an explicitly frozen subset')
    by_id = {g.example_id:g for g in rows}
    return [by_id[i] for i in ids]


class Artifacts:
    def __init__(self, out: Path, kind, source, resolved, protocol):
        out.mkdir(parents=True, exist_ok=False)
        self.path, self.kind, self.source, self.resolved = out, kind, source, resolved
        self.inventory = source_inventory()
        self.commit = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
        save_json(out/'preregistration.json', protocol)
        save_json(out/'environment.json', environment())
        save_json(out/'source_inventory.json', self.inventory)
        (out/'config.resolved.yaml').write_text(yaml.safe_dump(resolved, sort_keys=True), encoding='utf8')
        (out/'stdout.log').write_text('', encoding='utf8')
        (out/'stderr.log').write_text('', encoding='utf8')
        self.base = {'run_id': out.name, 'split': source['split'], 'source_manifest_hash': source['seal_sha256']}
        self.predictions_finalized = False

    def rows(self, name, rows):
        rows = [{**self.base, **(r.model_dump(mode='json') if hasattr(r,'model_dump') else r)} for r in rows]
        # JSON payload preserves arbitrary nested provider metadata without Parquet
        # struct inference dropping unknown/empty fields. Scalar IDs remain columns.
        flat = []
        for r in rows:
            flat.append({k: canonical(v).decode() if isinstance(v,(dict,list)) else v for k,v in r.items()})
        pl.DataFrame(flat, infer_schema_length=None).write_parquet(self.path/name)
        if name == 'predictions.parquet': self.predictions_finalized = True

    def table(self, name, rows):
        target = self.path/'tables'; target.mkdir(exist_ok=True)
        population='development_engineering_not_independent_evidence' if self.source['split']=='development' else 'held_out_scope_see_approval_and_protocol'
        rows=[{'split':self.source['split'],'evidence_population':population,**row} for row in rows]
        flattened = [{k: canonical(v).decode() if isinstance(v,(dict,list)) else v for k,v in row.items()} for row in rows]
        frame = pl.DataFrame(flattened, infer_schema_length=None)
        frame.write_csv(target/(name+'.csv'))
        columns = frame.columns
        lines = ['| '+' | '.join(columns)+' |', '| '+' | '.join(['---']*len(columns))+' |']
        for row in frame.iter_rows():
            lines.append('| '+' | '.join('NA' if v is None else str(v).replace('|','\\|').replace('\n',' ') for v in row)+' |')
        (target/(name+'.md')).write_text('\n'.join(lines)+'\n', encoding='utf8')

    def finish(self, metrics, audit, *, status='completed', arrays=None):
        save_json(self.path/'metrics.json', metrics)
        save_json(self.path/'audit.json', audit)
        if arrays is not None: np.savez_compressed(self.path/'bootstrap.npz', **arrays)
        save_json(self.path/'manifest.json', {'schema_version':'1.0', 'experiment':self.kind, 'code_commit':self.commit,
                  'source_inventory_hash':digest(self.inventory), 'source': self.source,
                  'config_hash':digest(self.resolved), 'status':status, **self.base})
        files = {p.relative_to(self.path).as_posix(): {'sha256':sha256(p),'bytes':p.stat().st_size} for p in sorted(self.path.rglob('*')) if p.is_file()}
        relevant = {'predictions.parquet','stage_results.parquet','llm_calls.parquet','exclusions.parquet','bootstrap.npz','trajectories.parquet'}
        save_json(self.path/'artifact_index.json', {'files':files, 'not_applicable':{p:'Not produced by this experiment/mode; see audit limitations' for p in sorted(relevant-set(files))}})


def publish_json(path, value):
    """Publish a small final marker/freeze only after its bytes are durable."""
    descriptor,temporary=tempfile.mkstemp(prefix='.'+path.name+'-',dir=path.parent)
    try:
        with os.fdopen(descriptor,'wb') as stream:
            stream.write(canonical(value)+b'\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary,path)
    finally:
        if os.path.exists(temporary): os.unlink(temporary)


def verify_artifacts(path):
    index = json.loads((path/'artifact_index.json').read_text(encoding='utf8'))
    require({p.relative_to(path).as_posix() for p in path.rglob('*') if p.is_file()} - {'artifact_index.json','completion.json'} == set(index['files']), 'Artifact inventory changed')
    if (path/'completion.json').exists():
        marker=json.loads((path/'completion.json').read_text(encoding='utf8'))
        require(marker=={'artifact_index_sha256':sha256(path/'artifact_index.json'),
                        'attempted_panel_sha256':sha256(path/'attempted_panel.json') if (path/'attempted_panel.json').exists() else None},'Final completion marker differs')
    for name, row in index['files'].items():
        p = path/name
        require(p.resolve().is_relative_to(path.resolve()), 'Artifact traversal')
        require(p.stat().st_size == row['bytes'] and sha256(p) == row['sha256'], 'Artifact changed')
    return json.loads((path/'manifest.json').read_text(encoding='utf8'))
