"""Encounter-keyed random channels; no policy or selection retry in the key."""
from __future__ import annotations
import hashlib
import math
from statistics import NormalDist

VERSION = 'sha256-encounter-v1'


def uniform(seed: int, learner: int, unit: str, ordinal: int, channel: str) -> float:
    if min(seed, learner, ordinal) < 0 or not unit or not channel:
        raise ValueError('Invalid encounter key')
    import json
    key = json.dumps([VERSION, seed, learner, unit, ordinal, channel], ensure_ascii=False, separators=(',', ':'))
    bits = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big') >> 11
    return (bits + .5) / 2**53


def normal(seed: int, learner: int, unit: str, ordinal: int, channel: str) -> float:
    # Use paired uniforms rather than a platform RNG stream or mutable generator.
    u = uniform(seed, learner, unit, ordinal, channel + ':radius')
    v = uniform(seed, learner, unit, ordinal, channel + ':angle')
    return math.sqrt(-2*math.log(u))*math.cos(2*math.pi*v)


def duration(seed: int, learner: int, unit: str, ordinal: int, introduced: bool, variable: bool) -> float:
    mean = 35. if introduced else 60.
    if not variable:
        return mean
    variance = math.log1p(.35**2)
    cost = math.exp(math.log(mean)-variance/2 + math.sqrt(variance)*normal(seed, learner, unit, ordinal, 'duration'))
    # Millisecond-resolution active time, sampled once per encounter. Quantization
    # is fixed before selection and bounded by half a millisecond.
    return round(min(180., max(5., cost)), 3)
