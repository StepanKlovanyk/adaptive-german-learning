"""Single-boundary conversion for source durations."""
import math

SECONDS_PER_DAY = 86_400


def seconds_to_days(seconds: float) -> float:
    if isinstance(seconds, bool) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Duration must be a finite nonnegative number of seconds")
    return seconds / SECONDS_PER_DAY
