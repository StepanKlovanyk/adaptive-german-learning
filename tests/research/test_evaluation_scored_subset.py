"""Subset LLM observations remain available for independent scored-row audits."""
import json

import polars as pl

from delearn.evaluation.independent import recompute
from delearn.evaluation.io import Artifacts
from delearn.evaluation.runner import PROTOCOL, e2_predictions, summarize_e2
from delearn.evaluation.transport import Budget, EvaluationClient
from delearn.evaluation.adapters import SpacyBaseline
from delearn.repro import digest
from tests.integration.test_diagnosis_validation_runner import development_fixture, save_gold
from tests.research.test_evaluation_transport import route, response


def test_common_subset_llm_is_scored_without_padding_or_altering_full_scope(tmp_path):
    items,gold,resources=development_fixture()
    selected=[item.example_id for item in items[:2]]
    budget=Budget(tmp_path/'budget.sqlite','40')
    assert budget.reserve_panel('authored-subset',{},0)
    client=EvaluationClient(budget,'authored-subset',transport=lambda payload:response())
    predictions,raw=e2_predictions(items,resources,SpacyBaseline(),client=client,route=route(),allowed_llm_ids=set(selected))
    gold_path=tmp_path/'development.jsonl'; save_gold(gold_path,gold)
    out=tmp_path/'scored'
    artifacts=Artifacts(out,'e2',{'split':'development','seal_sha256':digest('authored-subset')},{'mode':'fixtures'},PROTOCOL)
    metrics=summarize_e2(artifacts,items,predictions,raw,gold_path=gold_path,draws=20,
        budget_report=budget.report('authored-subset'),llm_attempted_ids=selected)
    rows=pl.read_parquet(out/'scored.parquet').to_dicts()
    assert 'llm' not in metrics['full']['methods']
    assert metrics['llm_common']['methods']['llm']['attempted']==2
    assert len(rows)==3*len(items)+len(selected)
    assert {row['example_id'] for row in rows if row['method']=='llm'}==set(selected)
    assert len({(r['example_id'],r['method']) for r in rows})==len(rows)
    assert all(json.loads(r['prediction'])['method']==r['method'] for r in rows)
    assert recompute(out)['status']=='exact_agreement'
