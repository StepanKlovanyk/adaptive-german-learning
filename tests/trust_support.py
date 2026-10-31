"""Authored fixtures for content trust: grammar fixtures re-cast as model-written tasks whose judge has not run."""

from pathlib import Path

from fastapi.testclient import TestClient

from delearn.api.http import create_app
from delearn.api.models import BankBundle
from delearn.api.service import Application
from delearn.domain.contracts import TaskBankItem
from tests.e2e.support import SECRET, Clock, bundle


def unjudged(entry, source_kind="llm"):
    """The entry as a model-written task whose deterministic checks passed and whose judge has not run."""
    stages = [s.model_copy(update={"result": "not_run", "reason_codes": ["judge_deferred"]}) if s.stage == "judge" else s
              for s in entry.item.validation]
    item = TaskBankItem.model_validate({**entry.item.model_dump(), "source_kind": source_kind, "validation": stages, "judge_model_identity": None})
    return entry.model_copy(update={"item": item})


def judged(entry, judge, source_kind="llm"):
    """The entry as a model-written task that a judge named `judge` accepted."""
    item = TaskBankItem.model_validate({**entry.item.model_dump(), "source_kind": source_kind, "judge_model_identity": judge})
    return entry.model_copy(update={"item": item})


def trust_setup(path: Path, *, skills=(), author=None, serve_unjudged=False, clock=None):
    """The fixture bank with the entries of `skills` unjudged; `author` declares the model that wrote them (None: not stated)."""
    bank, predictor, surfaces = bundle()
    entries = [unjudged(e) if e.item.target_skill in skills else e for e in bank.entries]
    clock = clock or Clock()
    application = Application(path, predictor, clock=clock, serve_unjudged=serve_unjudged)
    application.import_bank(BankBundle(entries=entries), authors={(e.item.item_id, e.item.revision): author for e in entries if e.item.target_skill in skills})
    client = TestClient(create_app(application, SECRET))
    client.headers["Authorization"] = "Bearer " + SECRET
    return application, client, clock, surfaces
