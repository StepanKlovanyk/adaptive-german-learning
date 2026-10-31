"""Served balance: what a learner was actually asked, read from an app database or a simulation result.

The bank report (``bank_balance``) counts the entries of a bank; this module counts the asked slots. A presentation is
one asked task: a single slot, or an anchor with an attached slot. Numbers are per presentation and per asked slot, split
by new (introduction) and review. The output is a flat metric dictionary that ``bank_balance`` evaluates with the same
quota rules as the bank metrics (``served.*``).

An app database gives everything: families, skills, new/review, seconds, the shown position of the key, the days and the
feasible pool of every decision. A simulation result (the stacked simulation's daily rows, actions and endpoint list) has
units, new/review and seconds only, so it gives families, unit kinds and per-day exposure and no skills or key positions.
"""
from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from importlib.resources import files
from pathlib import Path

from delearn.learning.dose import DoseShares, load_dose_shares

WINDOW = 100          # served slots needed before a family share is compared with its dose share
FAMILY_BAND = 0.10    # a feasible family stays within this many points of its dose share
KEY_SAMPLE = 30       # presentations per option count needed before key positions are compared with 1/k


def load_shares(path: Path | None = None) -> DoseShares:
    return load_dose_shares(path or files("delearn").joinpath("data/dose-shares.json"))


def _kind(unit_id: str) -> str:
    return unit_id.partition("|")[2].split(".")[0]


def _lemma(unit_id: str) -> str:
    return unit_id.partition("|")[0]


def _summarise(slots: list[dict], shares: DoseShares, days: list[list[dict]], feasible: Counter, decisions: int) -> dict:
    """Metrics from slot records ``{unit_id, kind: introduction|review, seconds, skill?, day}``."""
    m: dict = {"served.slots": len(slots)}
    families = Counter(shares.family(s["unit_id"]) for s in slots)
    for family in shares.families:
        m[f"served.family.{family}.share"] = families[family] / len(slots) if slots else None
        for action in ("introduction", "review"):
            m[f"served.family.{family}.{action}"] = sum(1 for s in slots if s["kind"] == action and shares.family(s["unit_id"]) == family)
        m[f"served.family.{family}.seconds_share"] = (sum(s["seconds"] for s in slots if shares.family(s["unit_id"]) == family)
                                                     / sum(s["seconds"] for s in slots)) if slots and sum(s["seconds"] for s in slots) else None
    for action in ("introduction", "review"):
        m[f"served.{action}.slots"] = sum(1 for s in slots if s["kind"] == action)
        m[f"served.{action}.seconds"] = sum(s["seconds"] for s in slots if s["kind"] == action)
    # A family that was feasible at every decision must stay within the band of its dose share (windows of at least WINDOW slots).
    always = [f for f in shares.families if decisions and feasible[f] == decisions]
    m["served.feasible_families"] = len(always)
    deviations = {f: abs(m[f"served.family.{f}.share"] - shares.shares[f]) for f in always if m[f"served.family.{f}.share"] is not None}
    m["served.family_deviation"] = max(deviations.values()) if deviations and len(slots) >= WINDOW else None
    kinds = Counter(_kind(s["unit_id"]) for s in slots)
    for kind, count in kinds.items():
        m[f"served.kind.{kind}"] = count
    skills = Counter(s["skill"] for s in slots if s.get("skill"))
    for skill, count in skills.items():
        m[f"served.skill.{skill}"] = count
    gender = Counter(s["answer"] for s in slots if s.get("answer") in ("der", "die", "das") and s.get("skill") in ("lex_gender", "noun_gender"))
    total = sum(gender.values())
    for article in ("der", "die", "das"):
        m[f"served.gender.{article}"] = gender[article] / total if total else None
    m["served.gender.slots"] = total
    perday_units = [len({s["unit_id"] for s in day}) for day in days]
    perday_lemmas = [len({_lemma(s["unit_id"]) for s in day}) for day in days]
    m["served.days"] = len(days)
    m["served.day.units_min"], m["served.day.units_max"] = (min(perday_units), max(perday_units)) if days else (None, None)
    m["served.day.lemmas_min"], m["served.day.lemmas_max"] = (min(perday_lemmas), max(perday_lemmas)) if days else (None, None)
    m["served.day.units_mean"] = sum(perday_units) / len(days) if days else None
    m["served.day.lemmas_mean"] = sum(perday_lemmas) / len(days) if days else None
    return m


def _positions(presentation_key_positions: list[tuple[int, int]]) -> dict:
    """Largest distance of a key position's share from 1/k among the option counts with enough presentations."""
    m: dict = {}
    groups = Counter(k for k, _ in presentation_key_positions)
    worst = []
    for k, total in sorted(groups.items()):
        counts = Counter(p for kk, p in presentation_key_positions if kk == k)
        m[f"served.key_position.k{k}.presentations"] = total
        if total >= KEY_SAMPLE:
            spread = max(abs(counts[i] / total - 1 / k) for i in range(k))
            m[f"served.key_position.k{k}.deviation"] = spread
            worst.append(spread)
    m["served.key_position_deviation"] = max(worst) if worst else None
    return m


def measure_database(path: Path, shares: DoseShares) -> dict:
    """Served metrics of an app database."""
    # Opened read-only: the report never changes the database it measures.
    with sqlite3.connect(f"file:{Path(path).resolve().as_posix()}?mode=ro", uri=True) as db:
        sessions = {sid: day for day, (sid,) in enumerate(db.execute("select session_id from app_sessions order by rowid"))}
        active = dict(db.execute("select item_id, revision from active_items"))
        units: dict[tuple[str, int], tuple[str, str]] = {}
        for item_id, revision, body in db.execute("select item_id, revision, body from items"):
            key = json.loads(body)["answer_key"]
            units[(item_id, revision)] = (key["target_units"][0]["unit_id"], key["canonical_answer"])
        certificate = {}
        for item_id, revision, body in db.execute("select item_id, revision, body from app_tasks"):
            options = json.loads(body).get("certificate", {}).get("options", [])
            certificate[item_id] = {o["choice_id"]: o["correct"] for o in options}
        controls = {pid: json.loads(raw) for pid, raw in db.execute("select presentation_id, controls from app_task_presentations")}
        slots, positions, feasible, decisions = [], [], Counter(), 0
        days: dict[int, list[dict]] = defaultdict(list)
        rows = db.execute("select presentation_id, session_id, exercise, selection, choice_map from app_presentations order by rowid").fetchall()
        for pid, session_id, exercise_raw, selection_raw, choice_map_raw in rows:
            selection, exercise, choice_map = json.loads(selection_raw), json.loads(exercise_raw), json.loads(choice_map_raw)
            action, day = selection["action"], sessions[session_id]
            candidate = action["candidate"]
            attached = candidate.get("attached")
            attached_seconds = (action.get("attached") or {}).get("cost_seconds", 0.0) if attached else 0.0
            _, answer = units.get((candidate["item_id"], candidate["revision"]), (None, None))
            made = [dict(unit_id=candidate["unit_id"], kind=action["action_kind"], seconds=action["cost_seconds"] - attached_seconds,
                         skill=candidate["target_skill"], answer=answer, day=day)]
            if attached:
                made.append(dict(unit_id=attached["unit_id"], kind=action["attached"]["action_kind"], seconds=attached_seconds,
                                 skill=attached["target_skill"], day=day))
            slots += made
            days[day] += made
            pool = {shares.family(units[(i, active[i])][0]) for i in selection["decision"]["candidate_item_ids"] if i in active}
            decisions += 1
            feasible.update(pool)
            # Key position: the position the learner saw among the options of each multiple-choice control.
            if pid in controls:
                correct = certificate.get(candidate["item_id"], {})
                for options in controls[pid].values():
                    flags = [correct.get(opaque) for _, opaque, _ in options]
                    if True in flags:
                        positions.append((len(options), flags.index(True)))
            elif exercise["format"] == "multiple_choice" and exercise["choices"]:
                texts = [c["text"] for c in exercise["choices"]]
                keyed = [i for i, c in enumerate(exercise["choices"]) if choice_map.get(c["choice_id"]) == "accepted"]
                if not keyed and answer in texts:
                    keyed = [texts.index(answer)]
                if keyed:
                    positions.append((len(texts), keyed[0]))
    metrics = _summarise(slots, shares, [days[d] for d in sorted(days)], feasible, decisions)
    metrics["served.presentations"] = len(rows)
    metrics.update(_positions(positions))
    return metrics


def measure_simulation(path: Path, shares: DoseShares) -> dict:
    """Served metrics of a stacked-simulation result file (``[daily rows, actions, endpoints]``); units and time only."""
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    actions = result[1] if isinstance(result, list) else result["actions"]
    slots, days = [], defaultdict(list)
    for a in actions:
        attached = a.get("attached_unit_id")
        attached_seconds = a.get("attached_seconds") or 0.0
        made = [dict(unit_id=a["unit_id"], kind=a["action_kind"], seconds=a["actual_seconds"] - attached_seconds, day=a["day"])]
        if attached:
            made.append(dict(unit_id=attached, kind=a["attached_action_kind"], seconds=attached_seconds, day=a["day"]))
        slots += made
        days[a["day"]] += made
    # A simulation stores no candidate pools: every family counts as feasible, so the deviation is the strict reading.
    metrics = _summarise(slots, shares, [days[d] for d in sorted(days)], Counter({f: 1 for f in shares.families}), 1)
    metrics["served.presentations"] = len(actions)
    return metrics
