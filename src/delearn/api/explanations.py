"""Optional prose uses the same atomic call/budget ledger as content generation."""

from __future__ import annotations

import json
from uuid import uuid4

from delearn.api.repository import dump
from delearn.domain.contracts import require
from delearn.generation.ledger import Ledger
from delearn.generation.llm import ExplanationOutput, LLMFailure, PortableClient
from delearn.repro import digest
from delearn.storage.database import transaction


class Explanations:
    def __init__(self, store, route, client: PortableClient):
        self.store, self.route, self.client = store, route, client
        self.ledger = Ledger(store)

    def explain(self, result):
        fallback = {
            "diagnosis_id": result["diagnosis_id"],
            "outcome": result["verdict"],
            "key": result["filled"],
            "deterministic": result["explanation"],
            "explanation_uk": None,
            "source": "deterministic",
            "reason": "provider_unavailable",
            "call_id": None,
        }
        if self.client.mode == "off":
            return {**fallback, "reason": "inference_disabled"}
        answer_id = result["answer_id"]
        job_id = "explanation-" + digest(answer_id)
        with self.store.connection() as db, transaction(db):
            prior = db.execute(
                "SELECT body FROM app_explanations WHERE answer_id=?", (answer_id,)
            ).fetchone()
            if prior:
                return (
                    json.loads(prior[0])
                    if prior[0]
                    else {**fallback, "reason": "request_pending_or_interrupted"}
                )
            data = {
                "diagnosis_id": result["diagnosis_id"],
                "outcome": result["verdict"],
                "key": result["filled"],
                "learner_surface": result["your_answer"],
                "fact_table": result["facts"],
                "language": "uk",
            }
            db.execute(
                "INSERT INTO generation_jobs(job_id,cohort,target_hash,target_json,status) VALUES (?,'explanations',?,?,'queued')",
                (job_id, digest(data), dump(data)),
            )
            db.execute(
                "INSERT INTO app_explanations VALUES (?,?,NULL)", (answer_id, job_id)
            )
        owner = str(uuid4())
        now = self.client.clock()
        if not self.ledger.claim(job_id, owner, now, 180_000):
            return fallback
        response = fallback
        try:
            require(
                self.ledger.reserve(job_id, owner, now, 2 * self.route.maximum),
                "Explanation budget exhausted",
            )
            number = self.ledger.candidate(job_id, owner, now)
            output, call_id, _ = self.client.complete(
                job_id, owner, number, "explanation", self.route, data
            )
            require(isinstance(output, ExplanationOutput), "Wrong explanation schema")
            text = output.explanation_uk
            require(
                output.diagnosis_id == result["diagnosis_id"]
                and bool(output.used_fact_ids)
                and set(output.used_fact_ids)
                <= {f["fact_id"] for f in result["facts"]},
                "Explanation fact identity mismatch",
            )
            require(
                result["filled"] in text
                and not any(c in text.lower() for c in "ыэёъ")
                and any(c in text.lower() for c in "іїєґ"),
                "Explanation language/key check failed",
            )
            if result["verdict"] != "correct":
                require(
                    "відповідь правильна" not in text.lower(),
                    "Explanation contradicts authoritative outcome",
                )
            response = {
                **fallback,
                "explanation_uk": text,
                "source": "llm",
                "reason": None,
                "call_id": call_id,
            }
        except (LLMFailure, ValueError, OSError):
            pass  # The deterministic outcome/key remains visible; no evidence changes.
        finally:
            self.ledger.terminal(
                job_id, owner, self.client.clock(), "pending", "explanation_finished"
            )
            with self.store.connection() as db, transaction(db):
                db.execute(
                    "UPDATE app_explanations SET body=? WHERE answer_id=?",
                    (dump(response), answer_id),
                )
        return response
