"""Explicit reasoning controls preserve existing route serialization when absent."""

import pytest

from tests.integration.test_cascade import route
from delearn.generation.llm import Route


def test_reasoning_is_opt_in_and_serialized_for_replay():
    original = route('generator', 'openai')
    assert 'reasoning_effort' not in original.model_dump(mode='json')
    assert 'reasoning_effort' not in original.payload('Return JSON.')
    configured = Route.model_validate({**original.model_dump(), 'reasoning_effort': 'low'})
    assert configured.payload('Return JSON.')['reasoning_effort'] == 'low'
    assert configured.model_dump(mode='json')['reasoning_effort'] == 'low'


def test_unknown_reasoning_value_fails_closed():
    with pytest.raises(ValueError):
        Route.model_validate({**route('generator', 'openai').model_dump(), 'reasoning_effort': 'none'})
