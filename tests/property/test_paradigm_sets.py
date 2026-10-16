"""Set-valued diagnosis invariants, independent of a preferred reading order."""
from itertools import permutations

import pytest
from hypothesis import given, strategies as st

from delearn.diagnosis.engine import diagnose_text, minimal_sets
from delearn.diagnosis.resources import FrozenLexicon
from tests.diagnosis_cases import all_tasks


@given(st.lists(st.sets(st.sampled_from(['case', 'gender', 'person', 'number', 'tense'])), max_size=12))
def test_minimal_family_is_an_antichain_covering_every_nonempty_input(family):
    minimal = [set(s) for s in minimal_sets(family)]
    assert all(not a < b for a in minimal for b in minimal)
    assert all(any(m <= s for m in minimal) for s in family if s)
    assert minimal_sets(family) == minimal_sets(list(reversed(family)))


@given(st.permutations(range(16)))
def test_article_cell_order_cannot_choose_a_preferred_reading(order):
    key, lexicon, _, wrong = all_tasks()['prep_case'][6]
    c = key.tested_constraints[0]
    cells = lexicon.cells(c.lookup_lemma_ids)
    reordered = FrozenLexicon([cells[i] for i in order], lexicon.manifest_sha256,
                              licenses=[lexicon.license(c)], enumeration=lexicon._enumeration)
    assert diagnose_text(key, wrong, reordered) == diagnose_text(key, wrong, lexicon)


def test_dictionary_and_rules_make_zero_model_calls():
    import ast
    from pathlib import Path
    import delearn.diagnosis.engine as engine
    forbidden = {'spacy', 'httpx', 'requests', 'openai', 'socket', 'urllib', 'subprocess'}
    for path in Path(engine.__file__).parent.glob('*.py'):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert not {n.name.split('.')[0] for n in node.names} & forbidden
            if isinstance(node, ast.ImportFrom):
                assert (node.module or '').split('.')[0] not in forbidden
