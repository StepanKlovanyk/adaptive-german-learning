"""Declare numerical threading before importing numerical libraries."""
import os

from delearn.repro import config


def configure_threads() -> None:
    if config()["fit"]["threads"] != 1:
        raise ValueError("The deterministic fitting workflow requires one numerical thread")
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "POLARS_MAX_THREADS"):
        os.environ[variable] = "1"
