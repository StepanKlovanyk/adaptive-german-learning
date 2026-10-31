"""Separate nested-family fits using only the frozen original training users."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy import sparse

from delearn.data.resolution import documented_tag_map
from delearn.experiments.fit import optimize, select_regularization
from delearn.knowledge.fitting import acceptance_controls, make_start_plan
from delearn.knowledge.history import build_history, family_indices, fit_vocabulary, sign_bounds
from delearn.knowledge.hlr import log_losses, predict_z
from delearn.repro import config, load_json, save_json, sha256
from delearn.simulation.artifacts import finish, registration, require_registration


def ranked(users: list[str], namespace: str) -> list[str]:
    seed = registration()['fit_seed']
    return sorted(users, key=lambda u: (hashlib.sha256(f'{namespace}|{seed}|{u}'.encode()).digest(), u))


def partition(users: list[str]) -> dict[str, tuple[list[str], list[str]]]:
    if len(users) < 10 or len(users) != len(set(users)):
        raise ValueError('Need unique original training users')
    ordered = ranked(users, 'simulation-halves-v1')
    halves = (ordered[:len(ordered)//2], ordered[len(ordered)//2:])
    result = {}
    for role, half in zip(('simulator', 'scheduler'), halves, strict=True):
        ordered_half = ranked(half, role + '-fit-validation-v1')
        cutoff = int(.8 * len(ordered_half))
        result[role] = ordered_half[:cutoff], ordered_half[cutoff:]
    return result


def fit_models(path: Path, data_dir: Path) -> None:
    # Only train/rows is opened. Neither original validation nor test labels are read.
    source = data_dir / 'train' / 'rows.parquet'
    frame = pl.read_parquet(source)
    if frame['split'].unique().to_list() != ['train']:
        raise ValueError('Simulation may fit only on original training users')
    feature_manifest = load_json(data_dir / 'features.json')
    if sha256(source) != feature_manifest['files']['train/rows.parquet']:
        raise ValueError('Original training input hash mismatch')
    splits = partition(frame['user_id'].unique().to_list())
    split_rows = [dict(user_id=u, role=role, split=split)
                  for role, halves in splits.items()
                  for split, users in zip(('train', 'validation'), halves, strict=True) for u in users]
    pl.DataFrame(split_rows).sort('role', 'split', 'user_id').write_parquet(path / 'users.parquet')
    settings = config()['fit']
    controls = acceptance_controls(settings)
    save_json(path / 'fit_acceptance.json', controls)
    if not controls['passed']:
        raise ValueError('Recovery controls failed')
    save_json(path / 'fit_config.json', settings)
    tags = documented_tag_map()
    summary = {}
    for role, family in (('simulator', 'hlr_counts'), ('scheduler', 'hlr_history')):
        destination = path / role
        destination.mkdir()
        training_users, validation_users = splits[role]
        tx_frame = frame.filter(pl.col('user_id').is_in(training_users)).with_columns(pl.lit('train').alias('split'))
        vx_frame = frame.filter(pl.col('user_id').is_in(validation_users)).with_columns(pl.lit('validation').alias('split'))
        vocabulary = fit_vocabulary(tx_frame, tags)
        save_json(destination / 'vocabulary.json', vocabulary)
        matrices, rows = {}, {}
        for split, raw in (('train', tx_frame), ('validation', vx_frame)):
            x, metadata = build_history(raw, vocabulary, tags)
            metadata = metadata.with_columns((1 / (pl.lit(metadata['user_id'].n_unique(), dtype=pl.Int64) *
                                                   pl.len().over('user_id').cast(pl.Int64))).alias('weight'))
            metadata.write_parquet(destination / (split + '.parquet'))
            indices = family_indices(vocabulary, family)
            matrices[split], rows[split] = x[:, indices].tocsr(), metadata
            sparse.save_npz(destination / (split + '.npz'), matrices[split])
        plan = make_start_plan(rows['train']['delta_days'].to_numpy(), rows['train']['y'].to_numpy(),
                               rows['train']['weight'].to_numpy(), 'log_loss', settings)
        save_json(destination / 'start_plan.json', plan)
        candidates = []
        for penalty in (1e-6, 1e-4, .01, 1.):
            coefficients, status = optimize(matrices['train'], rows['train'], penalty, 'log_loss', settings, start_plan=plan)
            from delearn.knowledge.hlr import log_losses, predict_z
            p, _, _ = predict_z(np.asarray(matrices['validation'] @ coefficients), rows['validation']['delta_days'].to_numpy())
            loss = float(np.dot(rows['validation']['weight'].to_numpy(), log_losses(rows['validation']['y'].to_numpy(), p)))
            candidate = dict(regularization=penalty, selection_loss=loss, optimizer=status)
            candidates.append(candidate)
            np.save(destination / f'candidate-{penalty:g}.npy', coefficients, allow_pickle=False)
            save_json(destination / 'candidates.json', candidates)
            print(f'{role} lambda={penalty:g} validation={loss:.9f} accepted={status["accepted"]}', flush=True)
        if any(not c['optimizer']['accepted'] for c in candidates):
            raise RuntimeError('A registered regularization candidate was not accepted')
        selected = select_regularization(candidates)
        coefficients, status = optimize(matrices['train'], rows['train'], selected['regularization'], 'log_loss', settings, start_plan=plan)
        if not status['accepted'] or not np.array_equal(coefficients, np.load(destination / f'candidate-{selected["regularization"]:g}.npy')):
            raise RuntimeError('Training-only deterministic refit failed')
        np.save(destination / 'coefficients.npy', coefficients, allow_pickle=False)
        save_json(destination / 'model.json', {
            'schema': 'simulation-hlr-v1', 'family': family, 'role': role,
            'feature_names': [vocabulary['names'][int(i)] for i in indices],
            'coefficients_sha256': sha256(destination / 'coefficients.npy'),
            'split_sha256': sha256(path / 'users.parquet'), 'fit_config_sha256': sha256(path / 'fit_config.json'),
            'vocabulary_sha256': sha256(destination / 'vocabulary.json'),
            'train_rows_sha256': sha256(destination / 'train.parquet'),
            'validation_rows_sha256': sha256(destination / 'validation.parquet'),
            'regularization': selected['regularization'], 'validation_log_loss': selected['selection_loss'],
            'optimizer': status, 'selected_on_validation': True,
        })
        summary[role] = dict(family=family, train_users=len(training_users), validation_users=len(validation_users),
                             train_rows=rows['train'].height, validation_rows=rows['validation'].height,
                             regularization=selected['regularization'], validation_log_loss=selected['selection_loss'],
                             model_sha256=sha256(destination / 'model.json'))
    save_json(path / 'fit_summary.json', summary)
    finish(path, original_training_rows_sha256=sha256(source), original_feature_manifest_sha256=sha256(data_dir / 'features.json'),
           fit_summary=summary, original_heldout_labels_opened=False)


GRID = (1e-6, 1e-4, .01, 1.)


def fit_monotone(path: Path, fit_dir: Path) -> None:
    """Refit the scheduler family under sign bounds on the same training users and select on the same validation users.

    Only the scheduler training and validation artifacts of the finished fit are opened, each checked against its recorded hash.
    """
    require_registration(fit_dir)
    if load_json(fit_dir / 'manifest.json')['status'] != 'completed':
        raise ValueError('Incomplete simulation fit')
    recorded = load_json(fit_dir / 'artifact_index.json')['files']
    source = fit_dir / 'scheduler'
    for name in ('model.json', 'train.npz', 'validation.npz', 'train.parquet', 'validation.parquet', 'start_plan.json'):
        if sha256(source / name) != recorded['scheduler/' + name]['sha256']:
            raise ValueError('Simulation fit artifact hash mismatch: ' + name)
    model = load_json(source / 'model.json')
    if model['family'] != 'hlr_history' or model['role'] != 'scheduler':
        raise ValueError('Monotone refit needs the unconstrained scheduler fit')
    if sha256(fit_dir / 'fit_config.json') != model['fit_config_sha256']:
        raise ValueError('Fit configuration changed')
    settings = load_json(fit_dir / 'fit_config.json')
    plan = load_json(source / 'start_plan.json')
    names = model['feature_names']
    bounds = sign_bounds(names)
    x = {split: sparse.load_npz(source / (split + '.npz')).tocsr() for split in ('train', 'validation')}
    rows = {split: pl.read_parquet(source / (split + '.parquet')) for split in ('train', 'validation')}
    destination = path / 'scheduler'
    destination.mkdir()
    candidates, fits = [], {}
    for penalty in GRID:
        coefficients, status = optimize(x['train'], rows['train'], penalty, 'log_loss', settings, start_plan=plan, bounds=bounds)
        p, _, _ = predict_z(np.asarray(x['validation'] @ coefficients), rows['validation']['delta_days'].to_numpy())
        loss = float(np.dot(rows['validation']['weight'].to_numpy(), log_losses(rows['validation']['y'].to_numpy(), p)))
        candidates.append(dict(regularization=penalty, selection_loss=loss, optimizer=status))
        fits[penalty] = coefficients
        print(f'scheduler monotone lambda={penalty:g} validation={loss:.9f} accepted={status["accepted"]}', flush=True)
    save_json(destination / 'candidates.json', candidates)
    if any(not c['optimizer']['accepted'] for c in candidates):
        raise RuntimeError('A registered regularization candidate was not accepted')
    selected = select_regularization(candidates)
    coefficients = fits[selected['regularization']]
    np.save(destination / 'coefficients.npy', coefficients, allow_pickle=False)
    save_json(destination / 'model.json', {
        'schema': 'simulation-hlr-v1', 'family': 'hlr_history_monotone', 'role': 'scheduler', 'feature_names': names,
        'coefficients_sha256': sha256(destination / 'coefficients.npy'), 'source_model_sha256': sha256(source / 'model.json'),
        **{key: model[key] for key in ('split_sha256', 'fit_config_sha256', 'vocabulary_sha256', 'train_rows_sha256', 'validation_rows_sha256')},
        'regularization': selected['regularization'], 'validation_log_loss': selected['selection_loss'],
        'unconstrained_validation_log_loss': model['validation_log_loss'], 'optimizer': selected['optimizer'],
        'sign_rule': 'success history coefficients in [0, 20], failure history coefficients in [-20, 0], others in [-20, 20]',
        'selected_on_validation': True})
    finish(path, source_fit_manifest_sha256=sha256(fit_dir / 'manifest.json'), original_heldout_labels_opened=False,
           regularization=selected['regularization'], validation_log_loss=selected['selection_loss'])
    print(json.dumps(dict(regularization=selected['regularization'], validation_log_loss=selected['selection_loss'],
                          unconstrained_validation_log_loss=model['validation_log_loss'],
                          head={n: round(float(c), 4) for n, c in zip(names, coefficients) if '|' not in n})))

