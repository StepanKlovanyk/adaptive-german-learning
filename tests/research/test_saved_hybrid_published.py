"""Optional regression against privately retained, authenticated published runs.

Set DELEARN_E2_SAVED_RUNS to a read-only runs root to enable these checks. No
research data is bundled; the ordinary authored controls need no local runs.
"""
import os
from pathlib import Path

import pytest

from delearn.evaluation.hybrid import summarize


@pytest.mark.real_data
@pytest.mark.parametrize(
    'relative,scope,attempted,clusters,exact,macro',
    [
        ('accepted-development-final/e2-synthetic', 'six_skill_scope', 1200, 584,
         (813, 797), (0.384920635, 0.622693999)),
        ('accepted-development-final/e2-synthetic', 'full', 1208, 588,
         (817, 805), (0.329931973, 0.676594856)),
        ('accepted-development-final/e2-merlin', 'full', 30, 13,
         (16, 21), (0.166666667, 0.600000000)),
        ('accepted-test/e2/e2-synthetic', 'six_skill_llm_common', 600, 300,
         (405, 400), (0.3883, 0.6383)),
        ('accepted-test/e2/e2-synthetic', 'full', 5994, 2822,
         (4019, 4087), (0.3252, 0.6843)),
        ('accepted-test/e2/e2-merlin', 'full', 110, 50,
         (60, 80), (0.2564, 0.8389)),
    ],
)
def test_published_dictionary_spacy_metrics(relative, scope, attempted, clusters, exact, macro):
    root = os.environ.get('DELEARN_E2_SAVED_RUNS')
    if root is None:
        pytest.skip('Privately retained published E2 runs not configured')
    result = summarize(Path(root) / relative, scope=scope)
    assert result['baseline_reproduction']['mismatches'] == 0
    assert result['metadata']['attempted'] == attempted
    assert result['metadata']['clusters'] == clusters
    # Published prose rounds F1; summarize additionally requires exact equality
    # of every point metric and full-precision CI object with the saved panel.
    tolerance = 5e-5 if relative.startswith('accepted-test') else 5e-10
    for index, method in enumerate(('dictionary', 'spacy')):
        metrics = result['methods'][method]
        assert metrics['exact_accuracy']['numerator'] == exact[index]
        assert metrics['exact_accuracy']['denominator'] == attempted
        assert metrics['macro_f1'] == pytest.approx(macro[index], abs=tolerance, rel=0)
