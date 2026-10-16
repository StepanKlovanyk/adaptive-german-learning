"""The complete, reviewable compatibility recipe for the pinned MIT source."""
from pathlib import Path

from delearn.repro import ROOT


REPLACEMENTS = [
    ("import sys\n", "import sys\nfrom sys import intern\n\n\ndef legacy_sum(values):\n    # Python 2 used left-to-right accumulation, unlike Python 3.12 float sum.\n    result = 0\n    for value in values:\n        result += value\n    return result\n\n\nsum = legacy_sum\n"),
    ("        except:\n", "        except OverflowError:\n"),
    (".iteritems()", ".items()"),
    ("open(fname, 'wb')", "open(fname, 'w', encoding='utf-8', newline='\\n')"),
    ("gzip.open(input_file, 'rb')", "gzip.open(input_file, 'rt', encoding='utf-8', newline='')"),
    ("open(input_file, 'rb')", "open(input_file, 'r', encoding='utf-8', newline='')"),
]


def port_source() -> str:
    source = (ROOT / "vendor/hlr_reference/experiment.py").read_text(encoding="utf-8")
    for before, after in REPLACEMENTS:
        if before not in source:
            raise ValueError("Pinned upstream source no longer matches compatibility recipe")
        source = source.replace(before, after)
    return source


def verify_port() -> None:
    target = Path(__file__).with_name("compat.py")
    if target.read_text(encoding="utf-8") != port_source():
        raise ValueError("Compatibility port contains changes outside the declared recipe")
