"""Offline CLI artifacts authenticate inputs and recompute their conclusions."""
import sys

import pytest

from delearn.diagnosis.evaluation import verify_development
from delearn.repro import Run, load_json, save_json
from tests.unit.test_diagnosis_adapters import panel_fixture
from tests.unit.test_run_manifest import isolated_root


@pytest.mark.parametrize('component,operation', [('diagnosis', 'evaluate-dev'), ('distractors', 'audit')])
def test_cli_development_and_read_only_verification(isolated_root, monkeypatch, component, operation):
    import delearn.cli as cli
    panel = panel_fixture()
    panel = panel.model_copy(update={'cases': panel.cases[:2]})
    source = isolated_root / 'portable-input.json'
    save_json(source, panel.model_dump(mode='json'))
    monkeypatch.setattr(cli, 'ROOT', isolated_root)
    monkeypatch.setattr(sys, 'argv', ['dlab', component, operation, '--from-file', str(source),
                                    '--dataset', panel.dataset_id, '--run', 'authored-development'])
    cli.main()
    path = isolated_root / 'runs/authored-development'
    before = load_json(path / 'manifest.json')
    assert all(str(source) not in part for part in before['command'])
    monkeypatch.setattr(sys, 'argv', ['dlab', 'verify', component, '--run', 'authored-development'])
    cli.main()
    assert load_json(path / 'manifest.json') == before
    result = verify_development(path)
    assert result['recomputation'] == 'identical'
    assert result['matched'] == result['total'] == 2 if component == 'diagnosis' else result['keys'] == 1


def test_development_identity_mismatch_fails_before_grading(isolated_root, monkeypatch):
    import delearn.cli as cli
    panel = panel_fixture().model_copy(update={'cases': panel_fixture().cases[:1]})
    source = isolated_root / 'portable-input.json'
    save_json(source, panel.model_dump(mode='json'))
    monkeypatch.setattr(cli, 'ROOT', isolated_root)
    monkeypatch.setattr(sys, 'argv', ['dlab', 'diagnosis', 'evaluate-dev', '--from-file', str(source),
                                    '--dataset', 'different-input', '--run', 'mismatched'])
    with pytest.raises(ValueError, match='identity mismatch'):
        cli.main()
    assert load_json(isolated_root / 'runs/mismatched/manifest.json')['status'] == 'failed'


def test_semantically_wrong_but_byte_authenticated_result_is_rejected(isolated_root):
    panel = panel_fixture().model_copy(update={'cases': panel_fixture().cases[:1]})
    with Run('incorrect-conclusion', 'diagnosis', []) as run:
        save_json(run.path / 'panel.json', panel.model_dump(mode='json'))
        save_json(run.path / 'diagnosis.json', {'artifact_kind': 'diagnosis', 'total': 999})
    with pytest.raises(ValueError, match='recomputation'):
        verify_development(run.path)
    with Run('other-artifact', 'bootstrap', []) as other:
        pass
    with pytest.raises(ValueError, match='Not a diagnosis'):
        verify_development(other.path)
