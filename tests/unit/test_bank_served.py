"""Served balance: the metrics read from an app database and from a simulation result, on small hand-made inputs."""
import json
import sqlite3

import pytest

from delearn.app_setup import bank_served


SHARES = bank_served.load_shares()


def action(unit, kind='review', seconds=10.0, day=0, attached=None):
    a = {'unit_id': unit, 'action_kind': kind, 'actual_seconds': seconds + (5.0 if attached else 0.0), 'day': day,
         'attached_unit_id': attached, 'attached_action_kind': 'review' if attached else None, 'attached_seconds': 5.0 if attached else 0.0}
    return a


def test_a_simulation_result_gives_families_new_and_review_seconds_and_distinct_units_per_day(tmp_path):
    actions = [action('de:NOUN:Haus|gender.v1', 'introduction'), action('de:VERB:gehen|part2.v1', day=0, attached='de:OTHER:mit|rule.prep.dat.v1'),
               action('de:NOUN:Haus|gender.v1', day=1)]
    path = tmp_path / 'sim.json'
    path.write_text(json.dumps([[], actions, []]), encoding='utf-8')
    m = bank_served.measure_simulation(path, SHARES)
    assert m['served.slots'] == 4 and m['served.presentations'] == 3
    assert m['served.introduction.slots'] == 1 and m['served.review.slots'] == 3
    assert m['served.family.gender.share'] == pytest.approx(.5)
    assert m['served.family.rule.review'] == 1
    assert m['served.day.units_min'] == 1 and m['served.day.units_max'] == 3 and m['served.days'] == 2
    assert m['served.kind.gender'] == 2 and m['served.kind.part2'] == 1
    # fewer than the window of slots: no deviation is computed
    assert m['served.family_deviation'] is None


def test_a_family_far_from_its_dose_share_over_a_full_window_is_a_deviation(tmp_path):
    actions = [action('de:NOUN:Haus|gender.v1', day=i // 10) for i in range(120)]
    path = tmp_path / 'sim.json'
    path.write_text(json.dumps([[], actions, []]), encoding='utf-8')
    m = bank_served.measure_simulation(path, SHARES)
    assert m['served.family_deviation'] == pytest.approx(.8)


def make_database(path, key_positions):
    """Items with three options each; one presentation per entry of key_positions (the shown position of the key)."""
    db = sqlite3.connect(path)
    db.executescript('''
        create table app_sessions(session_id text);
        create table active_items(item_id text, revision int, status text);
        create table items(item_id text, revision int, body text);
        create table app_tasks(item_id text, revision int, body text);
        create table app_task_presentations(presentation_id text, controls text);
        create table app_presentations(presentation_id text, session_id text, exercise text, selection text, choice_map text);
    ''')
    db.execute("insert into app_sessions values ('s0')")
    body = {'answer_key': {'target_units': [{'unit_id': 'de:NOUN:Haus|gender.v1'}], 'canonical_answer': 'das'}}
    db.execute("insert into items values ('i1', 1, ?)", (json.dumps(body),))
    db.execute("insert into active_items values ('i1', 1, 'active')")
    for n, position in enumerate(key_positions):
        texts = ['der', 'die', 'das']
        choices = [{'choice_id': f'c{j}', 'text': t} for j, t in enumerate(texts)]
        shown = ['der', 'die', 'das']
        shown[position], shown[2] = shown[2], shown[position]
        choices = [{'choice_id': f'c{j}', 'text': t} for j, t in enumerate(shown)]
        choice_map = {c['choice_id']: ('accepted' if c['text'] == 'das' else 'rejected') for c in choices}
        selection = {'action': {'action_kind': 'review', 'cost_seconds': 10.0,
                                'candidate': {'item_id': 'i1', 'revision': 1, 'unit_id': 'de:NOUN:Haus|gender.v1', 'target_skill': 'lex_gender', 'attached': None}},
                     'decision': {'candidate_item_ids': ['i1']}}
        db.execute('insert into app_presentations values (?, ?, ?, ?, ?)',
                   (f'p{n}', 's0', json.dumps({'format': 'multiple_choice', 'choices': choices}), json.dumps(selection), json.dumps(choice_map)))
    db.commit()
    db.close()


def test_a_database_gives_the_shown_position_of_the_key_and_the_feasible_pool(tmp_path):
    make_database(tmp_path / 'app.sqlite', [0] * 30 + [1] * 30 + [2] * 30)
    m = bank_served.measure_database(tmp_path / 'app.sqlite', SHARES)
    assert m['served.slots'] == 90 and m['served.key_position.k3.presentations'] == 90
    assert m['served.key_position_deviation'] == pytest.approx(0, abs=1e-9)
    assert m['served.gender.das'] == 1.0 and m['served.skill.lex_gender'] == 90
    assert m['served.feasible_families'] == 1


def test_a_key_that_always_sits_in_one_place_is_a_deviation(tmp_path):
    make_database(tmp_path / 'app.sqlite', [2] * 40)
    m = bank_served.measure_database(tmp_path / 'app.sqlite', SHARES)
    assert m['served.key_position_deviation'] == pytest.approx(1 - 1 / 3)
