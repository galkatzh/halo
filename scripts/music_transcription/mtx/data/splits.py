"""Split rules shared by the sources: hash splits for unsplit datasets and cross-dataset protection.

A piece's split never depends on the build: hash splits read only the piece's group key, and protection lists come
from the datasets' own metadata, so every render of one composition lands in one split.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable
from pathlib import Path

from mtx.data.seeding import resolve_seed
from mtx.data.sources.base import Split

# A piece claimed by several splits goes to the most protected one.
_PRIORITY = {"train": 0, "val": 1, "test": 2}
_HASH_BUCKETS = 10_000


def resolve_hash_split(key: str, val_fraction: float, test_fraction: float) -> Split:
    """A stable split for group `key` from its hash; the same key always gets the same split."""
    bucket = resolve_seed("split", key) % _HASH_BUCKETS
    if bucket < test_fraction * _HASH_BUCKETS:
        return "test"
    if bucket < (test_fraction + val_fraction) * _HASH_BUCKETS:
        return "val"
    return "train"


def merge_splits(splits: Iterable[Split]) -> Split:
    """The most protected of `splits` (test over val over train)."""
    return max(splits, key=_PRIORITY.__getitem__)


def normalize_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def load_protected_composers(raw_root: Path) -> set[str]:
    """Surnames of the composers of every real val/test piece whose metadata is on disk (MAESTRO, MusicNet)."""
    names: set[str] = set()
    maestro = raw_root / "maestro-midi" / "maestro-v3.0.0.csv"
    if maestro.is_file():
        with maestro.open(newline="") as f:
            for row in csv.DictReader(f):
                if row["split"] != "train":
                    names.update(normalize_name(c).split()[-1] for c in row["canonical_composer"].split("/"))
    musicnet = raw_root / "musicnet" / "musicnet_metadata.csv"
    if musicnet.is_file():
        with musicnet.open(newline="") as f:
            names.update(normalize_name(row["composer"]).split()[-1] for row in csv.DictReader(f))
    return {n for n in names if n}
