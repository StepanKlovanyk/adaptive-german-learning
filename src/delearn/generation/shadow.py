"""Read-only standalone-stage adapter; this path can never publish a bank item."""
from delearn.domain.contracts import AnswerKey, Span, require
from delearn.generation.models import Target, CheckResult


def shadow_checks(target: Target, original_key: AnswerKey, candidate_sentence: str, candidate_span: Span,
                  analyzer, languagetool, judge, *, job_id: str, owner: str, candidate_number: int) -> dict[str, CheckResult]:
    """Judge calls need their own pre-reserved, leased evaluation job/candidate.

    The original key stays authoritative even when a corruption would fail normal
    preflight. All three stages see the actual candidate. No gold labels, earlier
    verdicts or canonical replacement text are supplied to the judge. A technical
    failure is an error, never an inferred pass/fail or a not-run verdict.
    """
    require(candidate_span.end <= len(candidate_sentence), 'Candidate span outside actual sentence')
    options = {'candidate_sentence': candidate_sentence, 'candidate_span': candidate_span}
    actions = {'analyzer': lambda: analyzer.evaluate(target, original_key, **options),
               'languagetool': lambda: languagetool.evaluate(target, original_key, **options),
               'judge': lambda: judge.evaluate(target, original_key, job_id, owner, candidate_number, **options)}
    results = {}
    for name, action in actions.items():
        try:
            results[name] = CheckResult.model_validate_json(action().model_dump_json())
        except Exception as exc:
            results[name] = CheckResult(result='error', reason_codes=['technical_' + type(exc).__name__])
    return results
