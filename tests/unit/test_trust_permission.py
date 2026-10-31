"""The serving permission rule: authors, judges, families and stage results."""

import pytest

from delearn.domain.contracts import TaskBankItem
from delearn.trust.families import family_of
from delearn.trust.permission import UNKNOWN_AUTHOR, Verdict, content_hash, permission
from tests.e2e.support import bundle
from tests.trust_support import judged, unjudged


@pytest.fixture(scope="module")
def entry():
    return next(e for e in bundle()[0].entries if e.item.target_skill == "praesens_form")


def verdict(item, judge, result="pass"):
    return Verdict(judge, result, content_hash(item))


@pytest.mark.parametrize("identity,family", [
    ("gpt-6.1-sol", "openai"), ("openai/gpt-6.1-sol", "openai"), ("deepseek-flash", "deepseek"),
    ("claude-sonnet-5-5", "anthropic"), ("anthropic/claude-haiku-5-5", "anthropic"),
    ("gen-model", None), ("authored-fixture", None), ("", None), (None, None),
])
def test_family_table(identity, family):
    assert family_of(identity) == family


def test_no_model_author_is_ready_without_a_judge(entry):
    item = unjudged(entry, source_kind="tatoeba").item
    assert permission(item, set()) == "ready"


def test_model_author_without_judge_is_unjudged(entry):
    assert permission(unjudged(entry).item, {"deepseek-flash"}) == "unjudged"


def test_judge_of_another_family_makes_it_ready(entry):
    item = judged(entry, "gpt-6.1-sol").item
    assert permission(item, {"deepseek-flash"}) == "ready"


def test_judge_of_the_authors_family_does_not(entry):
    item = judged(entry, "deepseek-pro").item
    assert permission(item, {"deepseek-flash"}) == "unjudged"


@pytest.mark.parametrize("author,judge", [("gen-model", "gpt-6.1-sol"), ("deepseek-flash", "jud-model"), (UNKNOWN_AUTHOR, "gpt-6.1-sol")])
def test_unknown_family_never_counts_as_different(entry, author, judge):
    assert permission(judged(entry, judge).item, {author}) == "unjudged"


def test_a_generated_item_keeps_its_build_time_judge_when_its_generator_is_not_recorded(entry):
    # The generation service never pairs a generator with a judge of the same family.
    built = judged(entry, "gpt-6.1-sol").item.model_copy(update={"generator_call_id": "call-1"})
    assert permission(built, {UNKNOWN_AUTHOR}) == "ready"
    assert permission(judged(entry, "jud-model").item.model_copy(update={"generator_call_id": "call-1"}), {UNKNOWN_AUTHOR}) == "unjudged"
    assert permission(unjudged(entry).item.model_copy(update={"generator_call_id": "call-1"}), {UNKNOWN_AUTHOR}) == "unjudged"
    assert permission(built, {UNKNOWN_AUTHOR, "deepseek-flash"}) == "unjudged"


def test_every_author_must_differ_from_the_judge(entry):
    item = judged(entry, "gpt-6.1-sol").item
    assert permission(item, {"deepseek-flash", "gpt-6.1-nova"}) == "unjudged"
    assert permission(item, {"deepseek-flash", "claude-sonnet-5-5"}) == "ready"


def test_a_later_passing_verdict_certifies(entry):
    item = unjudged(entry).item
    assert permission(item, {"deepseek-flash"}, [verdict(item, "gpt-6.1-sol")]) == "ready"
    assert permission(item, {"deepseek-flash"}, [verdict(item, "deepseek-pro")]) == "unjudged"


@pytest.mark.parametrize("result", ["abstain", "error"])
def test_abstain_and_error_leave_it_unjudged(entry, result):
    item = unjudged(entry).item
    assert permission(item, {"deepseek-flash"}, [verdict(item, "gpt-6.1-sol", result)]) == "unjudged"


def test_a_rejection_quarantines_even_a_judged_item(entry):
    item = judged(entry, "gpt-6.1-sol").item
    assert permission(item, {"deepseek-flash"}, [verdict(item, "claude-sonnet-5-5", "fail")]) == "quarantined"


def test_a_verdict_on_other_content_is_ignored(entry):
    item = unjudged(entry).item
    other = Verdict("gpt-6.1-sol", "pass", "0" * 64)
    assert permission(item, {"deepseek-flash"}, [other]) == "unjudged"


def test_flag_and_failed_stage_quarantine(entry):
    item = judged(entry, "gpt-6.1-sol").item
    assert permission(item, {"deepseek-flash"}, quarantined=True) == "quarantined"
    failed = item.model_copy(update={"status": "pending", "validation": [item.validation[0].model_copy(update={"result": "fail"}), *item.validation[1:]]})
    assert permission(failed, set()) == "quarantined"


def test_a_ready_body_may_defer_only_the_judge(entry):
    item = unjudged(entry).item
    assert item.status == "ready" and item.validation[-1].result == "not_run"
    broken = [s.model_copy(update={"result": "not_run"}) if s.stage == "analyzer" else s for s in item.validation]
    with pytest.raises(ValueError, match="passing checks"):
        TaskBankItem.model_validate({**item.model_dump(), "validation": broken})
    with pytest.raises(ValueError, match="passing checks"):
        TaskBankItem.model_validate({**item.model_dump(), "judge_model_identity": "gpt-6.1-sol"})
