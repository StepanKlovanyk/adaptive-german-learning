"""A topic session serves only tasks of the chosen topic, and the badge of a task shows that topic."""
import pytest

from tests.e2e.support import stacked_setup

pytestmark = pytest.mark.e2e

# Table rows of the fixture lemmas: Bildschirm media; suchen housing and job_search; vorbereiten education and job_search; warten general.
LEMMA_TOPICS = {"Bildschirm": ["media"], "suchen": ["housing", "job_search"], "vorbereiten": ["education", "job_search"], "warten": ["general"]}


def served(client, topics, tries=6):
    """The first task of each of several sessions with the given topics, with its session id."""
    found = []
    for _ in range(tries):
        created = client.post("/sessions", json={"budget_seconds": 600, "topics": topics, "format": "multiple_choice"})
        assert created.status_code == 201, created.text
        response = client.get(f"/sessions/{created.json()['id']}/next")
        if response.status_code == 200:
            found.append((created.json()["id"], response.json()))
    return found


def lemma_of(bank, exercise):
    entry = next(e for e in bank.entries if e.exercise.exercise_id == exercise["exercise_id"])
    return entry.item.answer_key.target_units[0].lemma


@pytest.mark.parametrize("chosen", ["job_search", "media", "housing", "education"])
def test_a_topic_session_serves_only_lemmas_of_the_topic_and_its_badge_is_that_topic(tmp_path, chosen):
    _, client, _, bank = stacked_setup(tmp_path / "app.sqlite")
    responses = served(client, [chosen])
    assert responses
    for sid, exercise in responses:
        assert exercise["situation"] == chosen
        assert chosen in LEMMA_TOPICS[lemma_of(bank, exercise)]
        # An open task read again shows the same badge.
        assert client.get(f"/sessions/{sid}/next").json()["situation"] == chosen


def test_a_general_lemma_is_served_only_without_a_topic_or_when_general_is_chosen(tmp_path):
    _, client, _, bank = stacked_setup(tmp_path / "app.sqlite")
    general = served(client, ["general"])
    assert general
    for _, exercise in general:
        assert LEMMA_TOPICS[lemma_of(bank, exercise)] == ["general"] and exercise["situation"] == "general"
    for topic in ("job_search", "media", "housing", "education"):
        assert all(lemma_of(bank, exercise) != "warten" for _, exercise in served(client, [topic]))
