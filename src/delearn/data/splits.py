"""Registered held-out-user assignments; dataset bytes do not enter the sort key."""
import hashlib
import math

import polars as pl


def user_split(user_ids: list[str], seed: int = 1729) -> pl.DataFrame:
    if seed != 1729 or not user_ids or len(set(user_ids)) != len(user_ids) or any(not isinstance(u, str) or not u for u in user_ids):
        raise ValueError("Split needs unique nonempty users and the registered seed")
    ranked = sorted((hashlib.sha256(f"e1-user-split-v1|{seed}|{u}".encode("utf-8")).hexdigest(), u) for u in user_ids)
    n_train, n_validation = math.floor(.8 * len(ranked)), math.floor(.1 * len(ranked))
    return pl.DataFrame({"user_id": [u for _, u in ranked], "split_key": [h for h, _ in ranked], "split": ["train"] * n_train + ["validation"] * n_validation + ["test"] * (len(ranked) - n_train - n_validation)})
