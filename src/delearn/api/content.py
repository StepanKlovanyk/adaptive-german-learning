"""Explicit bounded content worker; HTTP next only enqueues and returns."""

from __future__ import annotations

import json
import re
from pathlib import Path

from delearn.api.models import Material, SessionInput
from delearn.diagnosis.distractors import ChoiceSet, attach_choices, build_choices, passive_aux_foils
from delearn.diagnosis.resources import FrozenLexicon, SlotLicense
from delearn.domain.boundaries import template_hash
from delearn.domain.contracts import AnswerKey, Exercise, FormCell, TaskBankItem, require
from delearn.generation.checks import LanguageToolCheck, RulePolicy, SpacyAnalyzer
from delearn.generation.corpus import TatoebaIndex
from delearn.generation.ledger import Ledger
from delearn.generation.llm import PortableClient, ReplayCache, Route
from delearn.generation.models import Target
from delearn.generation.service import GenerationService
from delearn.repro import digest
from delearn.storage.database import transaction
from delearn.storage.repository import encoded
from delearn.trust.certify import certify


def nominal_choice_ambiguities(
    key: AnswerKey, exercise: Exercise, cells: list[FormCell],
) -> dict:
    """Find context-independent nominal readings compatible with a choice.

    This checks the visible noun rather than the key's intended singular reading.
    Callers may supply the original source inventory when older material contains
    only article cells. This does not resolve adjective agreement or sentence syntax.
    Missing singular/plural evidence remains an explicit unknown.
    """
    constraints = [c for c in key.tested_constraints
                   if c.skill in {"noun_gender", "prep_case"}]
    result = {"applicable": bool(constraints), "ambiguities": [], "count": 0,
              "unknown_reasons": [], "host_surface": None,
              "scope": "context_independent_nominal_readings"}
    if not constraints:
        return result
    require(len(constraints) == 1, "Nominal choices require one nominal constraint")
    constraint = constraints[0]
    nouns = [c for c in cells if c.lemma_id == constraint.target_lemma_id
             and c.morph.pos == "NOUN" and c.sources and c.coverage != "unknown"]
    case = constraint.expected_morph.case
    genders = {c.morph.gender for c in nouns if c.morph.number == "Sing"
               and c.morph.case == "Nom" and c.morph.gender is not None}
    if not genders or any(not any(c.morph.case == case and c.morph.number == number
                                 for c in nouns) for number in ("Sing", "Plur")):
        result["unknown_reasons"].append("nominal_host_readings_unavailable")
    # A sourced host can follow up to three adjective words. Do not cross
    # punctuation or select between multiple possible hosts without evidence.
    suffix = exercise.sentence_with_marker.split("{gap}", 1)[1]
    surfaces = {c.surface.casefold() for c in nouns}
    hosts = []
    for _ in range(4):
        match = re.match(r"\s+([^\W\d_]+)(?=\W|$)", suffix)
        if match is None:
            break
        if match.group(1).casefold() in surfaces:
            hosts.append(match.group(1))
        suffix = suffix[match.end():]
    if len(hosts) != 1:
        result["unknown_reasons"].append("nominal_host_surface_unavailable"
                                         if not hosts else "nominal_host_surface_not_unique")
        result["unknown_reasons"] = sorted(set(result["unknown_reasons"]))
        return result
    host = hosts[0]
    result["host_surface"] = host
    visible = [c for c in nouns if c.surface.casefold() == host.casefold()]
    if not visible or any(c.morph.case is None or c.morph.number is None for c in visible):
        result["unknown_reasons"].append("nominal_visible_reading_unconfirmed")
    readings = [c for c in visible if c.morph.case == case and c.morph.number is not None]
    if not readings:
        result["unknown_reasons"].append("nominal_visible_reading_unconfirmed")
    articles = [c for c in cells if c.lemma_id in constraint.lookup_lemma_ids
                and c.morph.pos == "DET" and c.sources and c.coverage != "unknown"]
    for tag in key.distractors:
        evidence = []
        for noun in readings:
            for article in articles:
                if (article.surface.casefold() == tag.surface.casefold()
                        and article.morph.case == case
                        and article.morph.number == noun.morph.number
                        and (noun.morph.number == "Plur" or article.morph.gender in
                             ({noun.morph.gender} if noun.morph.gender else genders))):
                    evidence.append({"noun_cell_id": noun.cell_id,
                                     "article_cell_id": article.cell_id,
                                     "number": noun.morph.number, "case": case,
                                     "noun_sources": [s.model_dump(mode="json") for s in noun.sources],
                                     "article_sources": [s.model_dump(mode="json") for s in article.sources]})
        if evidence:
            plural_dative = any(e["number"] == "Plur" and e["case"] == "Dat" for e in evidence)
            result["ambiguities"].append({"choice_id": tag.choice_id, "surface": tag.surface,
                "reason": "plural_dative_distractor" if plural_dative else "grammatical_nominal_distractor",
                "readings": evidence})
    result["unknown_reasons"] = sorted(set(result["unknown_reasons"]))
    result["count"] = len(result["ambiguities"])
    return result


class CertifiedBank:
    """Install certificates before validation, never relabel an already ready key."""

    def __init__(self, materials: dict[str, Material]):
        self.materials, self.prepared = materials, {}
        self.preparation_report = {}

    def prepare(self, target, item, exercise):
        if target.content_policy is not None:
            require(item.status == "validating" and not item.validation,
                    "Opt-in choices must be prepared before validation")
        material = self.materials[target.target_id]
        require(
            material.manifest_sha256 == target.dictionary_manifest_sha256,
            "Target resource changed",
        )
        constraint = item.answer_key.tested_constraints[0]
        # The trusted target declares its joint construction facts before search.
        # Bind them to the actual context; analyzer/LT/independent judge still must
        # validate that context before publication. No negative coverage is invented.
        license = SlotLicense(
            license_id=constraint.auxiliary_license_id
            or constraint.government_rule_id
            or constraint.constraint_id,
            target_lemma_id=constraint.target_lemma_id,
            construction=constraint.construction,
            lookup_lemma_ids=constraint.lookup_lemma_ids,
            expected_morph=constraint.expected_morph,
            context_sha256=digest(item.answer_key.masked_sentence()),
            sources=constraint.evidence_sources,
        )
        lexicon = FrozenLexicon(
            material.cells,
            material.manifest_sha256,
            licenses=[license],
            enumeration=material.enumeration,
        )
        # The opt-in bank offers a passive-auxiliary gap only foils that are not valid passives themselves.
        foils = (passive_aux_foils(item.answer_key, lexicon)
                 if target.content_policy is not None and constraint.skill == "passive_aux" else None)
        choices = build_choices(item.answer_key, lexicon, rules=material.rules, candidates=foils)
        reason = choices.reason_code
        available_options = len(choices.choices)
        nominal_evidence = None
        if target.content_policy is not None and choices.format == "multiple_choice":
            # The opt-in bank uses only three or four fully certified options.
            # Dropping the choices precedes validation and changes no sentence or key.
            adjective = None
            if constraint.skill == "prep_case":
                adjective = re.search(
                    r"\{gap\}\s+([\wÄÖÜäöüß]+(?:en|em|er|es|e))\s+"
                    + re.escape(target.unit.lemma) + r"(?!\w)",
                    exercise.sentence_with_marker, re.IGNORECASE)
            if len(choices.choices) < 3 or adjective is not None:
                reason = ("visible_adjective_case_cue" if adjective is not None
                          else "fewer_than_three_certified_options")
                choices = ChoiceSet(format="type_form", choices=[], distractors=[],
                                    certificates=[], reason_code=reason)
            else:
                nominal_evidence = nominal_choice_ambiguities(
                    attach_choices(item.answer_key, choices), exercise, material.cells)
                removed = {a["choice_id"] for a in nominal_evidence["ambiguities"]}
                if nominal_evidence["unknown_reasons"]:
                    reason = nominal_evidence["unknown_reasons"][0]
                elif removed:
                    reason = nominal_evidence["ambiguities"][0]["reason"]
                    choices = ChoiceSet(
                        format="multiple_choice",
                        choices=[c for c in choices.choices if c.choice_id not in removed],
                        distractors=[d for d in choices.distractors if d.choice_id not in removed],
                        certificates=[c for c in choices.certificates if c.choice_id not in removed],
                        reason_code=reason)
                if nominal_evidence["unknown_reasons"] or (removed and len(choices.choices) < 3):
                    self.preparation_report[item.item_id] = {
                        "target_id": target.target_id, "format": "rejected", "reason": reason,
                        "certified_options": len(choices.choices),
                        "available_certified_options": available_options,
                        "nominal_evidence": nominal_evidence,
                    }
                    raise ValueError(reason + ": nominal multiple-choice safety not established")
        self.preparation_report[item.item_id] = {
            "target_id": target.target_id, "format": choices.format, "reason": reason,
            "certified_options": len(choices.choices),
            "available_certified_options": available_options,
        }
        if nominal_evidence is not None and nominal_evidence["applicable"]:
            self.preparation_report[item.item_id]["nominal_evidence"] = nominal_evidence
        key = attach_choices(item.answer_key, choices)
        public = Exercise.model_validate(
            {
                **exercise.model_dump(),
                "format": choices.format,
                "choices": choices.choices,
            }
        )
        prepared = TaskBankItem.model_validate(
            {
                **item.model_dump(),
                "answer_key": key,
                "exercise_template_sha256": template_hash(public),
            }
        )
        bound = Material.model_validate(
            {
                **material.model_dump(),
                "licenses": [license],
                "certificates": choices.certificates,
            }
        )
        bound.validate_for(prepared, public)
        self.prepared[item.item_id] = bound
        return prepared, public

    def publish(self, db, item, exercise):
        material = self.prepared[item.item_id]
        db.execute(
            "INSERT INTO app_materials VALUES (?,?,?)",
            (item.item_id, item.revision, encoded(material)),
        )


def process_content(application, generation, targets: list[Target]):
    """Drain each durable request once; interrupted work remains explicitly pending."""
    store = application.store()
    ledger = generation.ledger
    ledger.recover(application.clock())
    with store.connection() as db, transaction(db):
        db.execute(
            "UPDATE app_content_jobs SET status='pending',reason='worker_interrupted' WHERE status='running'"
        )
        jobs = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM app_content_jobs WHERE status='queued' ORDER BY job_id"
            )
        ]
    results = []
    for job in jobs:
        with store.connection() as db, transaction(db):
            claimed = db.execute(
                "UPDATE app_content_jobs SET status='running',reason=NULL WHERE job_id=? AND status='queued'",
                (job["job_id"],),
            ).rowcount
        if not claimed:
            continue
        body = json.loads(job["body"])
        if "certify" in body:
            status, reason = certify(application, generation, body["certify"]["item_id"], body["certify"]["revision"])
            with store.connection() as db, transaction(db):
                db.execute("UPDATE app_content_jobs SET status=?,reason=? WHERE job_id=?", (status, reason, job["job_id"]))
            results.append({"job_id": job["job_id"], "status": status, "reason": reason})
            continue
        scope = SessionInput.model_validate_json(job["body"])
        selected = [
            t
            for t in targets
            if (not scope.skills or t.constraint.skill in scope.skills)
            and (not scope.topics or set(t.topics) & set(scope.topics))
            and (not scope.unit_ids or t.unit.unit_id in scope.unit_ids)
        ]
        reason, status = "no_configured_target", "pending"
        for target in selected:
            require(
                target.unit.unit_id in application.predictor.encodings,
                "Generation target outside app catalog",
            )
            generation_id = "content-" + digest([job["job_id"], target.identity])
            ledger.enqueue(generation_id, "app-content", target)
            try:
                output = generation.run(generation_id)
            except (ValueError, OSError, RuntimeError):
                reason = "content_worker_error"
                continue
            reason = output.get("reason")
            if output["status"] == "ready":
                with store.connection() as db:
                    compatible = db.execute(
                        "SELECT 1 FROM app_materials WHERE item_id=? AND revision=?",
                        (output["result_item_id"], output["result_item_revision"]),
                    ).fetchone()
                if compatible:
                    status, reason = "ready", None
                    break
                reason = "bank_materials_unavailable"
        with store.connection() as db, transaction(db):
            db.execute(
                "UPDATE app_content_jobs SET status=?,reason=? WHERE job_id=?",
                (status, reason, job["job_id"]),
            )
        results.append({"job_id": job["job_id"], "status": status, "reason": reason})
    return results


def configured_worker(application, config_path: Path, *, mode="off", cache=None):
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    targets = [
        Target.model_validate_json(json.dumps(t))
        for t in json.loads(Path(raw["targets"]).read_text(encoding="utf-8"))
    ]
    resources = {
        k: Material.model_validate_json(json.dumps(v))
        for k, v in json.loads(
            Path(raw["materials"]).read_text(encoding="utf-8")
        ).items()
    }
    store = application.store()
    ledger = Ledger(store)
    ledger.configure(raw["cap_usd"])
    policy = RulePolicy(
        **{
            k: frozenset(v) if k != "server_version" else v
            for k, v in raw["languagetool_policy"].items()
        }
    )
    adapter = CertifiedBank(resources)
    service = GenerationService(
        store,
        TatoebaIndex(Path(raw["corpus"])),
        SpacyAnalyzer(),
        LanguageToolCheck(policy, raw.get("languagetool_url", "http://127.0.0.1:8081")),
        PortableClient(ledger, mode=mode, cache=ReplayCache(cache) if cache else None),
        Route.model_validate(raw["generator"]),
        Route.model_validate(raw["judge"]),
        reserved_ids=set(
            json.loads(Path(raw["reserved_ids"]).read_text(encoding="utf-8"))
        ),
        prepare=adapter.prepare,
        on_publish=adapter.publish,
    )
    return process_content(application, service, targets)
