"""Portable immutable experiment records, with no wall-clock-dependent numeric data."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from delearn.repro import ROOT, digest, environment, load_json, save_json, sha256, source_inventory

REGISTRATION = Path(__file__).with_name('registration.json')


def registration() -> dict:
    return load_json(REGISTRATION)


def create(run_id: str, operation: str) -> Path:
    import re
    if not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}', run_id):
        raise ValueError('Invalid run identifier')
    path = ROOT / 'runs' / run_id
    path.mkdir(parents=True, exist_ok=False)
    save_json(path / 'preregistration.json', registration())
    save_json(path / 'environment.json', environment())
    inventory = source_inventory()
    save_json(path / 'source_inventory.json', inventory)
    save_json(path / 'manifest.json', {
        'operation': operation, 'status': 'running', 'code_commit': subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'source_inventory_sha256': digest(inventory), 'registration_sha256': sha256(REGISTRATION),
        'command': ['python', '-m', 'delearn.simulation', *sys.argv[1:]],
    })
    return path


def finish(path: Path, **details) -> None:
    manifest = load_json(path / 'manifest.json')
    save_json(path / 'manifest.json', {**manifest, 'status': 'completed', **details})
    save_json(path / 'artifact_index.json', {'files': {
        p.relative_to(path).as_posix(): {'sha256': sha256(p), 'bytes': p.stat().st_size}
        for p in sorted(path.rglob('*')) if p.is_file() and p.name != 'artifact_index.json'},
        'not_applicable': {'llm_calls.parquet': 'No language model calls in simulation.',
                           'stage_results.parquet': 'No linguistic cascade evaluation.'}})


def verify(path: Path) -> dict:
    manifest = load_json(path / 'manifest.json')
    if manifest['status'] != 'completed':
        raise ValueError('Incomplete simulation artifact')
    for name, entry in load_json(path / 'artifact_index.json')['files'].items():
        if sha256(path / name) != entry['sha256']:
            raise ValueError('Simulation artifact hash mismatch: ' + name)
    return manifest
