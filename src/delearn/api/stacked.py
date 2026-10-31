"""Stacked lexical tasks in the application: the tasks a bank entry stands for, the public form of a presentation,
and the grading of an answer to one or two slots.

A bank entry with a composite record is served as itself (its anchor slot alone) or inside its one- or two-slot task.
The learner sees one exercise with one control per typed slot, per flat choice slot and per sub-choice. The choice of
each control is made among presentation aliases; the module keeps the alias map beside the presentation and reads it
back when the answer arrives. Nothing here reaches a model: every slot is judged by its kind's dictionary handlers.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

from delearn.api.models import ALL_LABELS, AnswerInput, Material
from delearn.api.wording import shown_instruction, wording_for
from delearn.domain.contracts import Diagnosis, Exercise, LearnerAnswer, TaskBankItem, require
from delearn.domain.handlers import handlers
from delearn.domain.kinds import LATEST
from delearn.domain.slot_credit import credit_task
from delearn.domain.task import Slot, SubChoice, Task, task_from_bank
from delearn.lexical.leak import option_groups
from delearn.lexical.models import REFLEXIVE, Composite
from delearn.repro import digest
from delearn.storage.repository import ScoredTask, payload_hash

MARKER = re.compile(r"\{([^{}]+)\}")
CONTROL_LABELS = {
    "lexeme": "Німецьке слово",
    "reflexive": "Зворотність",
    "preposition": "Прийменник",
    "frame_case": "Відмінок після прийменника",
}
CHOICE_INSTRUCTION = "Оберіть відповідь у кожному списку."
NEUTRAL_NOTE = "Не оцінювалося: попереднє поле заповнено неправильно, тому це поле не зараховано."
SUB_NOTE = {"right": "правильно", "wrong": "неправильно"}


def entry_tasks(item: TaskBankItem, exercise: Exercise, composite: Composite | None) -> list[Task]:
    """The tasks the entry can be served and credited as, in the order anchor-alone, whole task.

    An ordinary entry is its one-slot task. A one-slot composite is that task under the item's own id. A two-slot
    composite gives the anchor alone (the entry's item, with its anchor slot) and the two-slot task.
    """
    if composite is None:
        return [task_from_bank(item, exercise)]
    task = composite.task
    require(task.revision == item.revision, "The composite task is a task of the item's revision")
    if len(task.slots) == 1:
        return [task.model_copy(update={"task_id": item.item_id})]
    anchor = task.slots[0]
    alone = Task(registry_id=task.registry_id, task_id=item.item_id, revision=item.revision, status=task.status,
                 sentence_with_marker=exercise.sentence_with_marker.replace("{gap}", "{" + anchor.slot_id + "}"),
                 slots=[anchor], bank=None)
    return [alone, task]


@dataclass(frozen=True)
class Control:
    control_id: str
    slot: Slot
    sub: SubChoice | None
    options: tuple[tuple[str, str], ...]  # (internal choice id, text); none for a typed control

    @property
    def label(self) -> str | None:
        return CONTROL_LABELS[self.sub.feature] if self.sub is not None else None


def controls_of(task: Task, modes: Mapping[str, str]) -> list[Control]:
    """The controls a task presents in the given modes: typing, a flat choice, or a choice per sub-choice."""
    found = []
    for slot in task.slots:
        if modes[slot.slot_id] == "type_form":
            found.append(Control(slot.slot_id, slot, None, ()))
        elif slot.sub_choices:
            found += [Control(f"{slot.slot_id}.{s.sub_id}", slot, s, tuple((c.choice_id, c.text) for c in s.choices))
                      for s in slot.sub_choices]
        else:
            found.append(Control(slot.slot_id, slot, None, tuple((c.choice_id, c.text) for c in slot.choices)))
    return found


def issue_controls(task: Task, modes: Mapping[str, str], aliases, shuffle) -> dict[str, list[list[str]]]:
    """Random alias and order of the options of every choice control; ``aliases`` makes a fresh alias."""
    issued = {}
    for control in controls_of(task, modes):
        if control.options:
            rows = [[aliases(), internal, text] for internal, text in control.options]
            shuffle(rows)
            issued[control.control_id] = rows
    return issued


def _segments(task: Task, modes: Mapping[str, str], composite: Composite) -> list[dict]:
    sentence = task.sentence_with_marker
    last = task.slots[-1]
    if last.kind == "lex_frame" and modes[last.slot_id] == "type_form":
        sentence += composite.typing_shown
    parts = MARKER.split(sentence)
    return [{"slot": part} if i % 2 else {"text": part} for i, part in enumerate(parts) if part]


def payload(task: Task, modes: Mapping[str, str], issued: Mapping[str, list[list[str]]], composite: Composite) -> dict:
    """What the client receives of the task: the sentence with its slots and, per slot, its controls. Only option
    aliases and texts leave the server."""
    slots = []
    for index, slot in enumerate(task.slots):
        kind = LATEST.slot(slot.kind)
        wording = wording_for(slot.key)
        prompt_language, answer_language = wording.languages(slot.key)
        controls = controls_of(Task.model_construct(slots=[slot]), modes)
        choice = modes[slot.slot_id] == "multiple_choice"
        slots.append({
            "slot_id": slot.slot_id,
            "label": ALL_LABELS[slot.kind],
            "mode": "multiple_choice" if choice else "typed",
            "instruction": CHOICE_INSTRUCTION if choice and slot.sub_choices else shown_instruction(slot.key, True),
            "hint": slot.unit.lemma if kind.lemma_hint and index == 0 else None,
            "prompt_lang": prompt_language,
            "answer_lang": answer_language,
            "controls": [{"control_id": c.control_id, "label": c.label,
                          "options": [{"id": alias, "text": text} for alias, _, text in issued[c.control_id]] if c.options else None}
                         for c in controls],
        })
    return {"segments": _segments(task, modes, composite), "slots": slots}


def _slot_view(slot: Slot, mode: str, base: Exercise, anchor: bool) -> Exercise:
    """The exercise a slot's handlers judge an answer against; the anchor's is the entry's own typed exercise."""
    if anchor and mode == "type_form":
        return base
    kind = LATEST.slot(slot.kind)
    return Exercise(exercise_id=slot.key.exercise_id, revision=slot.key.revision, presentation_id=base.presentation_id, format=mode,
                    sentence_with_marker=slot.key.masked_sentence(), instruction_code=kind.instruction_code,
                    target_lemma=slot.unit.lemma if kind.lemma_hint else None,
                    choices=slot.choices if mode == "multiple_choice" else [], topics=base.topics, attribution=base.attribution,
                    estimated_seconds=base.estimated_seconds, expires_at_ms=base.expires_at_ms)


def _slot_material(material: Material, composite: Composite, index: int) -> Material:
    if index == 0:
        return material
    return material.model_copy(update={"lexical": composite.attached_material, "translation": None,
                                       "manifest_sha256": composite.attached_material.facts_sha256})


class Graded(NamedTuple):
    answer: LearnerAnswer        # the answer record: the anchor slot's surface
    diagnosis: Diagnosis         # its diagnosis
    scored: ScoredTask
    detail: dict                 # kept beside the answer: units, values, per-slot rows
    result: dict                 # the answer-level result fields that need no database state


def _right_option(options, choice_id: str) -> bool | None:
    return next((o.correct for o in options if o.choice_id == choice_id), None)


def grade(request: AnswerInput, request_key: str, answer_id: str, task: Task, modes: Mapping[str, str],
          issued: Mapping[str, list[list[str]]], item: TaskBankItem, exercise: Exercise, material: Material,
          composite: Composite) -> Graded:
    """Judge each slot through its kind's handlers, then credit the whole answer.

    ``exercise`` is the entry's typed exercise of this presentation. A choice sub-choice is right or wrong by the
    certificate of the option chosen; the anchor's record is the surface of its first control, judged as typing.
    """
    dont_know = request.kind == "dont_know"
    controls = controls_of(task, modes)
    chosen: dict[str, str] = {}      # control id -> internal option id
    if not dont_know:
        require(request.kind == "slots" and set(request.values) == {c.control_id for c in controls},
                "One value per control required")
        for control in controls:
            if control.options:
                alias = request.values[control.control_id]
                by_alias = {row[0]: row[1] for row in issued[control.control_id]}
                require(alias in by_alias, "Unknown presentation choice")
                chosen[control.control_id] = by_alias[alias]
    groups = option_groups(composite)

    def base_answer(slot_answer_id, slot, kind, text=None, choice=None) -> LearnerAnswer:
        return LearnerAnswer(answer_id=slot_answer_id, presentation_id=request.presentation_id, exercise_id=slot.key.exercise_id,
                             exercise_revision=slot.key.revision, submitted_at_ms=request.submitted_at_ms, kind=kind, raw_text=text,
                             choice_id=choice, elapsed_ms=request.elapsed_ms, idempotency_key=request_key, payload_sha256="0" * 64)

    inputs, rows, anchor = [], [], None
    for index, slot in enumerate(task.slots):
        mode = modes[slot.slot_id]
        slot_material = _slot_material(material, composite, index)
        wording = wording_for(slot.key)
        # Next to its own article slot the noun is shown bare, so feedback does not read "der der Bildschirm".
        shown_material = slot_material
        if index == 0 and len(task.slots) == 2 and task.slots[1].kind == "lex_gender":
            shown_material = slot_material.model_copy(update={"translation": slot_material.translation.model_copy(update={"display": slot.key.canonical_answer})})
        kind = handlers(slot.kind)
        by_sub_choices = bool(slot.sub_choices) and mode == "multiple_choice"
        slot_id = answer_id if index == 0 else digest([answer_id, slot.slot_id])
        row: dict[str, Any] = {"slot_id": slot.slot_id, "label": ALL_LABELS[slot.kind], "mode": mode, "controls": []}
        if by_sub_choices:
            results, picks = {}, []
            for sub in slot.sub_choices:
                control_id = f"{slot.slot_id}.{sub.sub_id}"
                if dont_know:
                    continue
                correct = _right_option(groups[(slot.slot_id, sub.sub_id)], chosen[control_id])
                require(correct is not None, "The chosen option has no certificate")
                text = next(t for i, t in next(c.options for c in controls if c.control_id == control_id) if i == chosen[control_id])
                expected = next(o.surface for o in groups[(slot.slot_id, sub.sub_id)] if o.correct)
                results[sub.sub_id] = "right" if correct else "wrong"
                picks.append(text)
                row["controls"].append({"control_id": control_id, "label": CONTROL_LABELS[sub.feature], "your_answer": text,
                                        "expected": expected, "status": "ok" if correct else "error",
                                        "note": SUB_NOTE[results[sub.sub_id]]})
            inputs.append(None if dont_know else results)
            # The record of the anchor is the verb as the controls compose it, so its diagnosis agrees with the credit.
            surface = None if dont_know else picks[0]
            if not dont_know and "reflexive" in results and dict(zip(results, picks))["reflexive"] == REFLEXIVE[0]:
                surface = "sich " + picks[0]
            row["your_answer"] = " · ".join(picks)
            slot_answer = base_answer(slot_id, slot, "dont_know" if dont_know else "text", None if dont_know else surface)
            typed_view = _slot_view(slot, "type_form", exercise, index == 0) if index == 0 else None
            diagnosis = kind.diagnose(slot.key, slot_answer, slot_material, typed_view) if index == 0 else None
            row["diagnosis"], row["note"] = [], None
        else:
            view = _slot_view(slot, mode, exercise, index == 0)
            if dont_know:
                slot_answer = base_answer(slot_id, slot, "dont_know")
            elif mode == "type_form":
                slot_answer = base_answer(slot_id, slot, "text", request.values[slot.slot_id])
            else:
                slot_answer = base_answer(slot_id, slot, "choice", None, chosen[slot.slot_id])
            diagnosis = kind.diagnose(slot.key, slot_answer, slot_material, view)
            slot_answer = slot_answer.model_copy(update={"acceptance": kind.accept(slot.key, slot_answer, diagnosis, slot_material)})
            inputs.append(None if dont_know else [] if diagnosis.outcome == "invalid_item"
                          else kind.credit(slot_answer, diagnosis, slot.key, view))
            row["your_answer"] = diagnosis.raw_answer or ""
            row["diagnosis"] = wording.rows(slot.key, diagnosis)
            _, row["facts"] = wording.facts(slot.key, diagnosis, shown_material, slot_answer.acceptance)
            row["note"] = None
        accepted, filled = wording.answers(slot.key, shown_material)
        row["accepted"], row["filled"] = list(accepted), filled
        if index == 0:
            anchor = (slot_answer, diagnosis)
        rows.append(row)
    answer, diagnosis = anchor
    answer = LearnerAnswer.model_validate({**answer.model_dump(), "answer_id": answer_id, "presentation_id": request.presentation_id,
                                           "exercise_id": item.item_id, "exercise_revision": item.revision,
                                           "payload_sha256": "0" * 64})
    answer = LearnerAnswer.model_validate({**answer.model_dump(), "payload_sha256": payload_hash(answer)})
    if diagnosis.outcome == "invalid_item":
        atoms = []
    else:
        atoms = credit_task(answer_id, task, inputs, dont_know=dont_know, modes=modes)
    unit_atoms = {a.unit_id: a for a in atoms if a.skill is None}
    for slot, row in zip(task.slots, rows):
        atom = unit_atoms.get(slot.unit.unit_id)
        row["status"] = {"success": "ok", "failure": "error", "neutral": "neutral", None: "unknown"}[atom.outcome if atom else None]
        if row["status"] == "neutral":
            row["note"] = NEUTRAL_NOTE
            row["diagnosis"] = [{"feature": row["label"], "status": "unknown", "note": "не оцінювалося"}]
        elif row["controls"]:
            row["diagnosis"] = [{"feature": c["label"], "status": c["status"], "note": c["note"]} for c in row["controls"]]
    exposure = sorted(u for u, a in unit_atoms.items() if a.outcome == "success")
    statuses = {r["status"] for r in rows}
    verdict = "correct" if statuses == {"ok"} else "incorrect" if "error" in statuses or dont_know else "unknown"
    detail = {"unit_ids": sorted(s.unit.unit_id for s in task.slots), "task_id": task.task_id,
              "values": None if dont_know else dict(request.values), "slots": rows}
    result = {
        "verdict": verdict,
        "stacked": True,
        "slots": rows,
        "answer_kind": request.kind,
        "your_answer": " · ".join(r["your_answer"] for r in rows) if not dont_know else "",
        "accepted": [r["filled"] for r in rows],
        "filled": " · ".join(r["filled"] for r in rows),
        "diagnosis": [d for r in rows for d in r["diagnosis"]],
        "features": [],
        "certain_features": [],
        "certain_skills": [],
        "unit_scoreable": bool(atoms),
        "skill_scoreable": verdict == "correct",
        "task_compatibility": diagnosis.task_compatibility,
        "grammaticality": diagnosis.grammaticality,
        "explanation": " ".join(f["statement"] for r in rows for f in r.get("facts", [])),
        "facts": [{"fact_id": f"{r['slot_id']}.{f['fact_id']}", "statement": f["statement"]} for r in rows for f in r.get("facts", [])],
        "acceptance": answer.acceptance.model_dump(mode="json") if answer.acceptance else None,
    }
    return Graded(answer, diagnosis, ScoredTask(atoms, exposure, dict(modes)), detail, result)
