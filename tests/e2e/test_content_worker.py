"""Queue-to-generation-to-serving with authored transport/LT and the real analyzer."""

import pytest
from fastapi.testclient import TestClient

from delearn.api.content import CertifiedBank, process_content
from delearn.api.http import create_app
from delearn.api.models import Material
from delearn.api.service import Application
from delearn.diagnosis import approved_rules
from delearn.generation.checks import SpacyAnalyzer
from delearn.generation.ledger import Ledger
from delearn.generation.llm import PortableClient
from delearn.generation.models import Target
from delearn.generation.service import GenerationService
from delearn.learning.predictor import FrozenHLR, UnitEncoding
from delearn.repro import digest
from tests.diagnosis_cases import all_tasks
from tests.e2e.support import SECRET, Clock, ack, session, submit
from tests.integration.test_cascade import (
    JUDGMENT,
    CorpusFixture,
    RecordedCheck,
    response,
    route,
)

pytestmark = pytest.mark.e2e


@pytest.mark.parametrize("outage", [False, True])
def test_durable_empty_bank_job_certifies_before_cascade_or_remains_pending(
    tmp_path, outage
):
    key, lexicon, good, _bad = all_tasks()["praesens_form"][0]
    constraint = key.tested_constraints[0]
    target = Target(
        target_id="present",
        unit=key.target_units[0],
        constraint=constraint,
        cells=[lexicon.cell(cid) for cid in key.accepted_cell_ids],
        required_surface=good,
        dictionary_manifest_sha256=lexicon.manifest_sha256,
        topics=["general"],
    )
    material = Material(
        cells=lexicon.cells(constraint.lookup_lemma_ids),
        manifest_sha256=lexicon.manifest_sha256,
        licenses=[],
        enumeration=lexicon._enumeration,
        rules=approved_rules(lexicon),
    )
    predictor = FrozenHLR(
        ("bias", "unit_success", "unit_failure"),
        (0.0, 1.0, -0.5),
        [UnitEncoding(unit=target.unit)],
        model_sha256=digest("authored"),
    )
    clock = Clock()
    app = Application(tmp_path / "app.sqlite", predictor, clock=clock)
    client = TestClient(
        create_app(app, SECRET), headers={"Authorization": "Bearer " + SECRET}
    )
    sid = session(client, "praesens_form", format="multiple_choice")
    pending = client.get(f"/sessions/{sid}/next")
    assert pending.status_code == 202
    ledger = Ledger(app.store())
    ledger.configure("1")
    calls = []

    def transport(payload):
        calls.append(payload)
        if outage:
            raise TimeoutError()
        return response(
            "deepseek-model" if payload["model"] == "generator" else "gpt-model",
            {"sentence": "Ich fahre heute mit meiner Schwester gemeinsam zur Schule."}
            if payload["model"] == "generator"
            else JUDGMENT,
        )

    adapter = CertifiedBank({"present": material})
    generation = GenerationService(
        app.store(),
        CorpusFixture(),
        SpacyAnalyzer(),
        RecordedCheck(),
        PortableClient(ledger, transport, mode="live", clock=clock),
        route("generator", "deepseek"),
        route("judge", "gpt"),
        reserved_ids=set(),
        clock=clock,
        prepare=adapter.prepare,
        on_publish=adapter.publish,
    )
    result = process_content(app, generation, [target])
    if outage:
        assert result[0]["status"] == "pending"
        assert client.get(f"/sessions/{sid}/next").status_code == 202
        assert len(calls) == 2  # Two bounded candidates, no transport retry.
        assert process_content(app, generation, [target]) == []
    else:
        assert result[0]["status"] == "ready", result
        public = client.get(f"/sessions/{sid}/next")
        assert public.status_code == 200, public.text
        public = public.json()
        assert public["format"] == "multiple_choice"
        selected = next(o["id"] for o in public["options"] if o["text"] == good)
        answer, _ = submit(client, clock, public, choice=selected)
        assert answer.status_code == 200, answer.text
        assert answer.json()["verdict"] == "correct"
        assert ack(client, clock, answer.json()).status_code == 200
        assert app.store().verify_replay()["equal"]
        assert len(calls) == 2
