"""Handcrafted duration invariants; no model implementation is implied."""
import math

import pytest
from hypothesis import given, strategies as st

from delearn.time import seconds_to_days

pytestmark = pytest.mark.unit


def test_day_is_exactly_86400_seconds():
    assert seconds_to_days(86400) == 1.0
    assert seconds_to_days(0) == 0.0
    assert seconds_to_days(43200) == 0.5


@pytest.mark.parametrize("value", [-1, math.inf, -math.inf, math.nan, True])
def test_invalid_duration_rejected(value):
    with pytest.raises(ValueError):
        seconds_to_days(value)


@pytest.mark.property
@given(st.floats(min_value=0, max_value=1e12, allow_nan=False, allow_infinity=False))
def test_conversion_roundtrip(seconds):
    assert math.isclose(seconds_to_days(seconds) * 86400, seconds, rel_tol=1e-15, abs_tol=1e-9)
