"""Reference semantics: authored numeric cases and an offline real-data slice."""
import math
import random

import numpy as np
import pytest

from delearn.reference import compat
from delearn.reference.metrics import binary_auc, raw_correlation
from delearn.reference.packed import DTYPE, encode, instance, packed_batches
from delearn.reference.porting import verify_port
from delearn.reference.runner import permutation
from delearn.repro import ROOT

pytestmark = pytest.mark.research


def test_port_contains_only_the_declared_compatibility_changes():
    verify_port()


def test_source_left_to_right_sum_is_preserved():
    values = [1e16, 1., -1e16]
    assert compat.legacy_sum(values) == 0.
    assert sum(values) == 1.  # Python 3.12 compensated float sum differs.


def test_three_sequential_updates_and_coordinate_rate_are_not_combined():
    fv = [("authored-a", 2.), ("authored-b", 3.)]
    row = compat.Instance(.6, 1., fv, 2., None, None, None, None, None, None, None)
    model = compat.SpacedRepetitionModel(initial_weights={"authored-a": .1, "authored-b": -.2})
    model.fcounts["authored-a"] = 3
    model.fcounts["authored-b"] = 8
    h = 2. ** (.1 * 2 + -.2 * 3)
    p = 2. ** (-1 / h)
    dlp = 2 * (p - .6) * math.log(2) ** 2 * p / h
    dlh = 2 * (h - 2) * math.log(2) * h
    expected = {}
    for k, x, initial, count in [("authored-a", 2., .1, 3), ("authored-b", 3., -.2, 8)]:
        rate = (1 / (1 + .6)) * .001 / math.sqrt(1 + count)
        value = initial - rate * dlp * x
        value -= rate * .01 * dlh * x
        value -= rate * .1 * value
        expected[k] = value
    model.train_update(row)
    assert dict(model.weights) == expected
    assert model.fcounts == {"authored-a": 4, "authored-b": 9}


def test_source_clips_are_not_modern_loss_clips():
    assert compat.pclip(0) == .0001
    assert compat.pclip(1) == .9999
    assert compat.hclip(0) == 15 / 1440
    assert compat.hclip(10000) == 274
    row = compat.Instance(.5, 1., [("authored", 1.)], 1., None, None, None, None, None, None, None)
    model = compat.SpacedRepetitionModel(initial_weights={"authored": 1e100})
    assert model.predict(row)[1] == 274


def test_permutation_matches_explicit_python_list_and_survives_storage(tmp_path):
    expected = list(range(1000))
    random.Random(1729).shuffle(expected)
    order = permutation(1000, 1729, tmp_path / "order.npy")
    assert order.tolist() == expected
    assert np.load(tmp_path / "order.npy", allow_pickle=False).tolist() == expected
    assert sorted(expected) == list(range(1000))


def test_packing_preserves_feature_order_and_original_counter_semantics():
    row = {"p_recall": "0.5", "delta": "86400", "history_seen": "9", "history_correct": "4", "learning_language": "de", "lexeme_string": "authored/lemma<n>"}
    vocabulary = {}
    packed = encode(row, vocabulary)
    rebuilt = instance(packed, list(vocabulary))
    assert (rebuilt.p, rebuilt.t, rebuilt.h) == (.5, 1., 1.)
    assert rebuilt.fv == [("right", math.sqrt(5)), ("wrong", math.sqrt(6)), ("bias", 1.), ("de:authored/lemma<n>", 1.)]
    data = np.array([packed] * 3, dtype=DTYPE)
    assert [r for _, batch in packed_batches(data, batch_size=2) for r in batch] == [packed] * 3


def test_raw_correlation_is_not_mislabeled_rank_correlation():
    x = np.array([1., 2., 100.])
    y = np.array([1., 2., 3.])
    assert math.isclose(compat.spearmanr(x.tolist(), y.tolist()), raw_correlation(x, y), abs_tol=1e-15)
    assert raw_correlation(x, y) < .9


def test_binary_auc_ties_and_invalid_soft_labels():
    assert binary_auc(np.array([0., 1., 0., 1.]), np.array([.5] * 4)) == .5
    assert binary_auc(np.array([0., 1.]), np.array([.1, .9])) == 1.
    with pytest.raises(ValueError):
        binary_auc(np.array([.25, .75]), np.array([.1, .9]))


@pytest.mark.real_data
def test_real_slice_packed_and_object_updates_match_under_saved_order(tmp_path):
    raw = ROOT / "data/raw/duolingo/learning_traces.13m.csv.gz"
    if not raw.exists():
        pytest.skip("Frozen local resource is absent")
    train, test = compat.read_data(str(raw), "hlr", max_lines=1000)
    assert len(train) == 900 and len(test) == 100
    vocabulary = list(dict.fromkeys(i.fv[-1][0] for i in train + test))
    lookup = {key: i for i, key in enumerate(vocabulary)}
    packed = [(i.p, i.t, i.h, i.fv[0][1], i.fv[1][1], lookup[i.fv[3][0]]) for i in train + test]
    a, b = compat.SpacedRepetitionModel(), compat.SpacedRepetitionModel()
    for index in permutation(len(train), 1729, tmp_path / "order.npy").tolist():
        a.train_update(train[index])
        b.train_update(instance(packed[index], vocabulary))
        assert dict(a.weights) == dict(b.weights)
        assert dict(a.fcounts) == dict(b.fcounts)
    for original, row in zip(test, packed[len(train):], strict=True):
        assert a.predict(original) == b.predict(instance(row, vocabulary))
