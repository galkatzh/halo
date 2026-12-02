"""Deterministic seeds: every random draw of a clip derives from its id, so any shard reproduces it."""

from __future__ import annotations

import hashlib

import numpy as np


def resolve_seed(*parts: object) -> int:
    """A 63-bit seed from the string form of `parts`; independent of process, platform and `PYTHONHASHSEED`."""
    digest = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "little") >> 1


def build_rng(*parts: object) -> np.random.Generator:
    """A numpy generator seeded by `resolve_seed(*parts)`."""
    return np.random.default_rng(resolve_seed(*parts))
