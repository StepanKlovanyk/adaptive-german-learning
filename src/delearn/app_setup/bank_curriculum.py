"""Small source-bound curriculum; no exercise text or answer from a model.

Kaikki head forms retain pronoun groups and noun articles in raw_form_json even
when the generic normalized store cannot express them. This adapter interprets
only exact documented groups, retaining unknown values and all source links.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, model_validator

from delearn.api.models import Material
from delearn.diagnosis.articles import (
    ARTICLE_LEMMA_ID,
    ARTICLE_SOURCE,
    ARTICLE_TABLE,
    MIT_CASE_CONTRASTS,
    MIT_SOURCE as MIT,
    article_cells,
)
from delearn.diagnosis.resources import EnumerationCertificate, FrozenLexicon
from delearn.diagnosis.rules import approved_rules
from delearn.domain.contracts import (
    Constraint,
    FormCell,
    Morph,
    Skill,
    SourceRef,
    Strict,
    UnitRef,
    require,
)
from delearn.generation.models import Target
from delearn.repro import digest

NOUNS = (
    "Mann",
    "Frau",
    "Kind",
    "Zug",
    "Termin",
    "Stadt",
    "Wohnung",
    "Brief",
    "Hund",
    "Tisch",
)
PERFECT = (
    "gehen",
    "kommen",
    "bleiben",
    "machen",
    "lesen",
    "finden",
    "sehen",
    "arbeiten",
    "lernen",
    "spielen",
)
STRONG = (
    "fahren",
    "gehen",
    "kommen",
    "sehen",
    "lesen",
    "nehmen",
    "geben",
    "sprechen",
    "essen",
    "laufen",
)
PASSIVE = (
    "öffnen",
    "bauen",
    "lesen",
    "suchen",
    "reparieren",
    "schließen",
    "machen",
    "fragen",
    "kaufen",
    "zeigen",
)
PRONOUN_GROUPS = {
    frozenset(["ich"]): (1, "Sing"),
    frozenset(["du"]): (2, "Sing"),
    frozenset(["er", "sie", "es"]): (3, "Sing"),
    frozenset(["wir"]): (1, "Plur"),
    frozenset(["ihr"]): (2, "Plur"),
    frozenset(["sie", "Sie"]): (3, "Plur"),
}


def rule_source(name: str, uri: str, assertion: str) -> SourceRef:
    return SourceRef(
        dataset="ids_grammis_rule",
        release="construction_rules_v1",
        record_id=name,
        artifact_sha256=digest({"uri": uri, "assertion": assertion}),
        license_id="authored-grammatical-rule",
        attribution="IDS grammis; authored narrow grammatical rule transcription.",
        uri=uri,
    )


AUX = rule_source(
    "perfect_auxiliary",
    "https://grammis.ids-mannheim.de/kontrastive-grammatik/4147",
    "Perfect auxiliary selection is lexical and construction-dependent; variable auxiliaries are excluded here",
)
PASSIVE_SOURCE = rule_source(
    "process_passive",
    "https://grammis.ids-mannheim.de/kontrastive-grammatik/3770",
    "werden plus Partizip II forms the werden passive",
)


FINITE_SUBJECTS = {
    (1, "Sing"): "ich", (2, "Sing"): "du", (3, "Sing"): "er",
    (1, "Plur"): "wir", (2, "Plur"): "ihr", (3, "Plur"): "sie",
}


class Seed(Strict):
    skill: Skill
    lemma: str
    person: Literal[1, 2, 3] | None = Field(default=None, exclude_if=lambda value: value is None)
    number: Literal["Sing", "Plur"] | None = Field(default=None, exclude_if=lambda value: value is None)
    subject: str | None = Field(default=None, exclude_if=lambda value: value is None)
    generation_setting: Annotated[str, Field(min_length=1, max_length=500)] | None = Field(
        default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def explicit_finite_slot(self):
        require(self.generation_setting is None or bool(self.generation_setting.strip()),
                "Generation setting must not be blank")
        specified = (self.person is not None, self.number is not None, self.subject is not None)
        require(not any(specified) or all(specified), "Finite seed needs person, number and subject")
        if all(specified):
            require(self.skill in {"perfekt_aux", "passive_aux", "praesens_form", "praeteritum_strong"},
                    "Finite seed requires a finite-form skill")
            require(self.subject == FINITE_SUBJECTS[(self.person, self.number)],
                    "Finite seed subject differs from the explicit person and number")
        return self


def default_seeds() -> list[Seed]:
    groups = {
        "noun_gender": NOUNS,
        "prep_case": NOUNS,
        "perfekt_aux": PERFECT,
        "partizip_ii": PERFECT,
        "praeteritum_strong": STRONG,
        "praesens_form": STRONG,
        "passive_aux": PASSIVE,
    }
    return [
        Seed(skill=skill, lemma=lemma)
        for skill, lemmas in groups.items()
        for lemma in lemmas
    ]


def source_cells(
    db: sqlite3.Connection, lemma: str, pos: str
) -> tuple[list[FormCell], set[str]]:
    """Interpret each source form separately; never union incompatible readings."""
    raw_pos = "noun" if pos == "NOUN" else "verb"
    query = """SELECT f.surface,f.features_json,sf.raw_form_json,sf.form_index,sr.*
        FROM lemma l JOIN form_cell f USING(lemma_id) JOIN source_form sf USING(cell_id)
        JOIN source_record sr USING(dataset,release,record_id)
        WHERE l.language_code='de' AND l.pos=? AND l.lemma=? ORDER BY f.cell_id,sr.record_id,sf.form_index"""
    cells, auxiliaries = {}, set()
    for row in db.execute(query, (raw_pos, lemma)):
        raw = json.loads(row["raw_form_json"])
        tags = set(raw.get("tags", []))
        surface = row["surface"]
        if "auxiliary" in tags:
            if "perfect" in tags and surface in {"sein", "haben"}:
                auxiliaries.add(surface)
            continue  # Auxiliary declarations are not forms of the lexical verb.
        if not surface or any(c.isspace() for c in surface) or not surface.isalpha():
            continue
        features = json.loads(row["features_json"])
        values = {}
        allowed = {
            "case": {"Nom", "Acc", "Dat", "Gen"},
            "gender": {"Masc", "Fem", "Neut"},
            "number": {"Sing", "Plur"},
            "tense": {"Pres", "Past"},
            "mood": {"Ind", "Sub", "Imp"},
            "verb_form": {"Inf", "Fin", "Part"},
        }
        translation = {"ParticipleII": "Part", "Infinitive": "Inf", "Subj": "Sub"}
        for field, choices in allowed.items():
            raw_value = features.get(field)
            value = (
                translation.get(raw_value, raw_value)
                if isinstance(raw_value, str)
                else None
            )
            if value in choices:
                values[field] = value
        if features.get("person") in ("1", "2", "3"):
            values["person"] = int(features["person"])
        group = PRONOUN_GROUPS.get(frozenset(raw.get("pronouns", [])))
        if group is not None:
            values.update(person=group[0], number=group[1], verb_form="Fin")
        if any("subjunctive" in t for t in tags):
            values["mood"] = "Sub"
        elif "indicative" in tags:
            values["mood"] = "Ind"
        # A lexical gender is sourced from the noun's own explicit nominative
        # singular article, not inferred from an analyzer or suffix.
        if (
            pos == "NOUN"
            and values.get("case") == "Nom"
            and values.get("number") == "Sing"
        ):
            gender = {"der": "Masc", "das": "Neut", "die": "Fem"}.get(
                raw.get("article")
            )
            if gender:
                values["gender"] = gender
        if pos == "AUX":
            values["auxiliary"] = lemma
        source = SourceRef(
            dataset=row["dataset"],
            release=row["release"],
            record_id=f"{row['record_id']}:{row['form_index']}",
            artifact_sha256=row["artifact_sha256"],
            license_id=row["license_id"],
            attribution=row["attribution"],
            uri=row["source_uri"],
        )
        morph = Morph(pos=pos, **values)
        body = {
            "lemma": lemma,
            "pos": pos,
            "surface": surface,
            "morph": morph.model_dump(mode="json"),
            "source": source.model_dump(mode="json"),
        }
        identity = "dictionary-" + digest(body)
        cells[identity] = FormCell(
            cell_id=identity,
            lemma_id=f"de:{pos}:{lemma}",
            surface=surface,
            morph=morph,
            sources=[source],
            coverage="partial",
        )
    return list(cells.values()), auxiliaries


def selected(cells: list[FormCell], **features) -> list[FormCell]:
    return [
        c for c in cells if all(getattr(c.morph, k) == v for k, v in features.items())
    ]


def compile_curriculum(
    config, paths: dict[str, Path]
) -> tuple[list[Target], dict[str, Material], dict]:
    seeds = (
        default_seeds()
        if "curriculum" not in paths
        else [
            Seed.model_validate(v)
            for v in json.loads(paths["curriculum"].read_text(encoding="utf-8"))
        ]
    )
    require(
        len({s.model_dump_json() for s in seeds}) == len(seeds),
        "Duplicate curriculum seed",
    )
    manifest = digest(
        {
            "dictionary_database": config.dictionary.database_sha256,
            "source_manifest": config.dictionary.manifest_sha256,
            "adapter": "source_pronouns_articles_context_v2",
            "article_table": ARTICLE_TABLE,
        }
    )
    targets, materials, excluded, hints = [], {}, [], {}
    db = sqlite3.connect(
        paths["dictionary_database"].resolve().as_uri() + "?mode=ro", uri=True
    )
    db.row_factory = sqlite3.Row
    cache = {}

    def load(lemma, pos):
        if (lemma, pos) not in cache:
            cache[(lemma, pos)] = source_cells(db, lemma, pos)
        return cache[(lemma, pos)]

    try:
        aux_cells = [
            cell
            for lemma in ("haben", "sein", "werden")
            for cell in load(lemma, "AUX")[0]
        ]
        for seed in seeds:
            skill, lemma = seed.skill, seed.lemma
            variant = seed.person is not None
            policy = getattr(config, "content_policy", None)
            if seed.generation_setting is not None:
                require(policy is not None, "Generation setting requires an explicit content policy")
                policy = type(policy).model_validate({**policy.model_dump(),
                                                     "generation_setting": seed.generation_setting})
            pos = "NOUN" if skill in {"noun_gender", "prep_case"} else "VERB"
            cells, aux_values = load(lemma, pos)
            lookup, enumeration, facts, host_surfaces = cells, [], {}, []
            reason = None
            if variant:
                facts.update(subject=seed.subject, person=str(seed.person), number=seed.number)
            if pos == "NOUN":
                nominal = selected(cells, case="Nom", number="Sing")
                genders = {
                    c.morph.gender
                    for c in nominal
                    if c.surface == lemma and c.morph.gender is not None
                }
                if len(genders) != 1:
                    reason = "noun_gender_not_uniquely_sourced"
                else:
                    gender = next(iter(genders))
                    case = "Nom" if skill == "noun_gender" else "Dat"
                    facts.update(case=case, gender=gender, number="Sing")
                    expected = Morph(pos="DET", case=case, gender=gender, number="Sing")
                    lookup = article_cells()
                    chosen = selected(lookup, case=case, gender=gender, number="Sing")
                    assessed = ["gender"] if skill == "noun_gender" else ["case"]
                    hard = Morph(
                        pos="DET",
                        case=case if skill == "noun_gender" else None,
                        gender=gender if skill == "prep_case" else None,
                        number="Sing",
                    )
                    form = Morph(pos="NOUN", case=case, gender=gender, number="Sing")
                    construction = (
                        "nominal" if skill == "noun_gender" else "prepositional"
                    )
                    sources = [ARTICLE_SOURCE] + [
                        s
                        for c in nominal
                        if c.morph.gender == gender
                        for s in c.sources
                    ]
                    if skill == "prep_case":
                        sources.append(MIT)
                        facts["preposition"] = "mit"
                    host_surfaces = sorted(
                        {
                            c.surface
                            for c in cells
                            if c.morph.number == "Sing" and c.morph.case == case
                        }
                    )
                    lexicon = FrozenLexicon(lookup, manifest)
                    enumeration = [
                        EnumerationCertificate(
                            scope_lemma_ids=[ARTICLE_LEMMA_ID],
                            construction=construction,
                            resource_manifest_sha256=manifest,
                            cells_sha256=lexicon.inventory_hash([ARTICLE_LEMMA_ID]),
                            sources=[ARTICLE_SOURCE],
                            rationale="Complete finite standard definite-article inflection table transcribed from IDS grammis; all syncretic readings retained.",
                        )
                    ]
            elif skill in {"praesens_form", "praeteritum_strong"}:
                tense = "Pres" if skill == "praesens_form" else "Past"
                person = seed.person if variant else (3 if skill == "praesens_form" else 1)
                number = seed.number if variant else "Sing"
                chosen = [
                    c
                    for c in selected(
                        cells,
                        tense=tense,
                        person=person,
                        number=number,
                        verb_form="Fin",
                    )
                    if c.morph.mood != "Sub"
                ]
                # Headword summaries source ich for preterite. Keep that exact
                # assessed person and require the corresponding subject, rather
                # than silently repurposing the cell as third person.
                if skill == "praeteritum_strong" and not variant:
                    facts["subject"] = "ich"
                if not chosen:
                    reason = "finite_slot_not_sourced"
                else:
                    surfaces = {c.surface for c in chosen}
                    if len(surfaces) != 1:
                        reason = "multiple_finite_surfaces_excluded"
                    expected = chosen[0].morph
                    assessed = [
                        "licensed_form",
                        "person",
                        "number",
                        "tense",
                        "verb_form",
                    ]
                    hard = None
                    form = expected
                    construction = (
                        "present" if skill == "praesens_form" else "preterite"
                    )
                    sources = [s for c in chosen for s in c.sources]
            else:
                parts = selected(cells, verb_form="Part")
                parts = [c for c in parts if c.surface != lemma]
                if not parts or (skill != "passive_aux" and len(aux_values) != 1):
                    reason = "participle_or_unique_lexical_auxiliary_unavailable"
                else:
                    auxiliary = (
                        "werden" if skill == "passive_aux" else next(iter(aux_values))
                    )
                    construction = (
                        "process_passive" if skill == "passive_aux" else "perfect"
                    )
                    facts["auxiliary"] = auxiliary
                    sources = [s for c in parts for s in c.sources] + [
                        PASSIVE_SOURCE if skill == "passive_aux" else AUX
                    ]
                    if skill == "partizip_ii":
                        # Multiple spellings could be genuine joint variants, but
                        # the initial catalog deliberately excludes them.
                        chosen = parts
                        if len({c.surface for c in parts}) != 1:
                            reason = "multiple_participle_surfaces_excluded"
                        expected = Morph(pos="VERB", verb_form="Part")
                        assessed = ["licensed_form", "verb_form"]
                        hard = None
                        form = expected
                    else:
                        person = seed.person if variant else 3
                        number = seed.number if variant else "Sing"
                        lookup = aux_cells
                        chosen = [
                            c
                            for c in selected(
                                aux_cells,
                                auxiliary=auxiliary,
                                tense="Pres",
                                person=person,
                                number=number,
                                verb_form="Fin",
                            )
                            if c.morph.mood != "Sub"
                        ]
                        if not chosen or len({c.surface for c in chosen}) != 1:
                            reason = "auxiliary_finite_slot_not_sourced"
                        expected = Morph(
                            pos="AUX",
                            auxiliary=auxiliary,
                            tense="Pres",
                            person=person,
                            number=number,
                            verb_form="Fin",
                        )
                        assessed = ["auxiliary"]
                        hard = Morph(
                            pos="AUX",
                            tense="Pres",
                            person=person,
                            number=number,
                            verb_form="Fin",
                        )
                        form = Morph(pos="VERB", auxiliary=auxiliary,
                                     **({"person": person, "number": number} if variant else {}))
                        host_surfaces = sorted({c.surface for c in parts})
            if reason:
                excluded.append({**seed.model_dump(mode="json"), "reason": reason})
                continue
            # Deterministically choose one representative cell per distinct
            # positive source reading; all retained cells share the assessed tuple.
            unique = {}
            for cell in sorted(chosen, key=lambda c: c.cell_id):
                unique.setdefault((cell.surface, cell.morph.model_dump_json()), cell)
            chosen = list(unique.values())
            require(bool(chosen), "Empty selected curriculum slot")
            form_id = skill.replace("_", ".") + (
                f".p{seed.person}.{seed.number.lower()}" if variant else "") + ".v1"
            unit = UnitRef(
                unit_id=f"de:{pos}:{lemma}|{form_id}",
                lemma_id=f"de:{pos}:{lemma}",
                lemma=lemma,
                form_id=form_id,
                form=form,
            )
            identity = [skill, lemma]
            if variant:
                identity.extend([seed.person, seed.number, seed.subject])
            if seed.generation_setting is not None:
                identity.append(seed.generation_setting)
            target_id = "curriculum-" + digest(identity)[:24]
            cid = target_id + ":constraint"
            kind = {
                "noun_gender": "noun_gender",
                "prep_case": "governed_case",
                "perfekt_aux": "perfect_auxiliary",
                "passive_aux": "process_passive_auxiliary",
            }.get(skill, "paradigm_cell")
            constraint = Constraint(
                constraint_id=cid,
                skill=skill,
                kind=kind,
                target_lemma_id=unit.lemma_id,
                lookup_lemma_ids=sorted({c.lemma_id for c in lookup}),
                assessed_feature_names=assessed,
                contrasts=MIT_CASE_CONTRASTS if skill == "prep_case" else {},
                expected_cells=[c.cell_id for c in chosen],
                expected_morph=expected,
                fixed_context_spans=[],
                construction=construction,
                government_rule_id=cid if skill == "prep_case" else None,
                auxiliary_license_id=cid
                if skill in {"perfekt_aux", "passive_aux"}
                else None,
                evidence_sources=sources,
                hard_context_morph=hard,
                hard_context_source_ids=sorted({s.record_id for s in sources})
                if hard
                else [],
            )
            target = Target(
                target_id=target_id,
                unit=unit,
                constraint=constraint,
                cells=chosen,
                required_surface=chosen[0].surface,
                dictionary_manifest_sha256=manifest,
                topics=list(config.topics),
                fixed_argument_facts=facts,
                content_policy=policy,
            )
            # Compiler does not assert coverage for the imported dictionary.
            lexicon = FrozenLexicon(lookup, manifest, enumeration=enumeration)
            material = Material(
                cells=lookup + cells if policy is not None and pos == "NOUN" else lookup,
                manifest_sha256=manifest,
                licenses=[],
                enumeration=enumeration,
                rules=approved_rules(lexicon),
                certificates=[],
            )
            targets.append(target)
            materials[target_id] = material
            hints[target_id] = {
                "topic_keywords": config.topic_keywords,
                "host_surfaces": host_surfaces,
                "required_phrases": [
                    " ".join(
                        (["mit"] if skill == "prep_case" else [])
                        + [target.required_surface, host]
                    )
                    for host in host_surfaces
                ]
                if skill in {"noun_gender", "prep_case"}
                else [],
                "required_tokens": ["mit"]
                if skill == "prep_case"
                else [facts["subject"]]
                if "subject" in facts
                else [],
            }
    finally:
        db.close()
    return (
        targets,
        materials,
        {
            "policy": "source_pronouns_articles_context_v2",
            "requested": len(seeds),
            "compiled": len(targets),
            "excluded": excluded,
            "dictionary_manifest_sha256": manifest,
            "retrieval_hints": hints,
        },
    )
