"""Overlap check of clip builds: exact and near duplicates across splits, by audio and by note content.

Per clip, from its stored FLAC and its in-window notes:
- `audio`: sha256 of the FLAC bytes (the same window twice);
- `notes`: hash of the note sequence as pitch intervals and onset gaps (the same passage, in any key);
- `note-ngrams`: MinHash of (pitch interval, onset gap) 4-grams (the same passage re-rendered, effected, cut
  elsewhere); a pair counts when the exact Jaccard of the n-gram sets reaches `--threshold`;
- `melody-ngrams`: the same over pitch-interval 6-grams of the top line, ignoring time (the same tune in another
  performance or arrangement). Common figures (scales, arpeggios) can match here, so these pairs are listed for
  review and do not fail the check.
A clip with fewer than `MIN_GRAMS` distinct note 4-grams has too little content to tell pieces apart (one octave
dyad matches windows of any piece): its `notes` matches are listed as `notes-low-content` for review, and it is
left out of the n-gram comparisons. Pieces shared between splits are listed too.
Exits 1 when test or val clips duplicate train clips (or test duplicates val) by `audio`, `notes` or `note-ngrams`.

    python -m mtx.data.overlap <build dir> [<build dir> ...] [--out <build dir>/overlap.json]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from mtx.fmt import FPS

COLUMNS = ["clip_id", "source", "piece_id", "split", "audio_flac", "notes"]
NOTE_GRAM = 4
MELODY_GRAM = 6
MIN_GRAMS = 8  # distinct n-grams a clip needs before its matches can fail the check (about 11 notes)
MAX_GAP_FRAMES = 50  # onset gaps longer than 2 s are one symbol
CHORD_FRAMES = 1  # onsets this close form one chord when finding the top line
N_PERM = 64
BAND_ROWS = 4
GATING = ("audio", "notes", "note-ngrams")
# Split pairs that must not share content: (evaluated split, split it must be fresh against).
CHECKED_PAIRS = (("test", "train"), ("val", "train"), ("test", "val"))
_MASK = np.uint64(2**64 - 1)


@dataclass(frozen=True)
class Fingerprint:
    clip_id: str
    piece_id: str
    source: str
    split: str
    audio: str
    notes: str
    note_grams: frozenset[int]
    melody_grams: frozenset[int]

    @property
    def has_content(self) -> bool:
        return len(self.note_grams) >= MIN_GRAMS


def _hash(*parts: object) -> int:
    return int.from_bytes(hashlib.blake2b(repr(parts).encode(), digest_size=8).digest(), "little")


def _ngrams(symbols: list, n: int) -> frozenset[int]:
    return frozenset(_hash(*symbols[i : i + n]) for i in range(len(symbols) - n + 1))


def build_fingerprint(row: dict) -> Fingerprint:
    """Fingerprints of one clip-table row; only notes with onsets inside the window count."""
    notes = sorted(
        (round(n["onset_s"] * FPS), n["pitch"]) for n in row["notes"] if n["onset_s"] >= 0 and not n["is_drum"]
    )
    symbols = [(b[1] - a[1], min(b[0] - a[0], MAX_GAP_FRAMES)) for a, b in zip(notes, notes[1:], strict=False)]
    top: list[int] = []
    last_onset = None
    for onset, pitch in notes:
        if last_onset is not None and onset - last_onset <= CHORD_FRAMES:
            top[-1] = max(top[-1], pitch)
        else:
            top.append(pitch)
            last_onset = onset
    intervals = [b - a for a, b in zip(top, top[1:], strict=False)]
    return Fingerprint(
        clip_id=row["clip_id"],
        piece_id=row["piece_id"],
        source=row["source"],
        split=row["split"],
        audio=hashlib.sha256(row["audio_flac"]).hexdigest(),
        notes=hashlib.sha256(repr(symbols).encode()).hexdigest() if symbols else "",
        note_grams=_ngrams(symbols, NOTE_GRAM),
        melody_grams=_ngrams(intervals, MELODY_GRAM),
    )


def iter_rows(build_dirs: Iterable[Path]) -> Iterator[dict]:
    for build_dir in build_dirs:
        for path in sorted(build_dir.glob("*/part-*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=COLUMNS):
                yield from batch.to_pylist()


def compute_minhash(grams: frozenset[int], seeds: np.ndarray, multipliers: np.ndarray) -> np.ndarray:
    """`N_PERM` minima of xor-multiply hashes of the n-grams (wrapping uint64 arithmetic)."""
    values = np.fromiter(grams, dtype=np.uint64, count=len(grams))
    with np.errstate(over="ignore"):
        mixed = ((values[None, :] ^ seeds[:, None]) * multipliers[:, None]) & _MASK
    return mixed.min(axis=1)


def find_near_pairs(prints: list[Fingerprint], kind: str, threshold: float) -> list[tuple[int, int, float]]:
    """Index pairs from different splits whose `kind` n-gram sets have Jaccard >= threshold (MinHash LSH + check)."""
    rng = np.random.default_rng(0)
    seeds = rng.integers(0, 2**63, N_PERM, dtype=np.uint64)
    multipliers = rng.integers(0, 2**63, N_PERM, dtype=np.uint64) * np.uint64(2) + np.uint64(1)
    grams = [p.note_grams if kind == "note-ngrams" else p.melody_grams for p in prints]
    buckets: dict[tuple, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, g in enumerate(grams):
        if len(g) < MIN_GRAMS:
            continue
        signature = compute_minhash(g, seeds, multipliers)
        for band in range(N_PERM // BAND_ROWS):
            key = (band, *signature[band * BAND_ROWS : (band + 1) * BAND_ROWS].tolist())
            buckets[key][prints[i].split].append(i)
    candidates = {
        (min(i, j), max(i, j))
        for by_split in buckets.values()
        for a, b in CHECKED_PAIRS
        for i in by_split.get(a, [])
        for j in by_split.get(b, [])
    }
    out = []
    for i, j in sorted(candidates):
        jaccard = len(grams[i] & grams[j]) / len(grams[i] | grams[j])
        if jaccard >= threshold:
            out.append((i, j, round(jaccard, 3)))
    return out


def find_exact_pairs(prints: list[Fingerprint], kind: str) -> list[tuple[int, int, float]]:
    groups: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, p in enumerate(prints):
        key = getattr(p, kind)
        if key:
            groups[key][p.split].append(i)
    return [
        (min(i, j), max(i, j), 1.0)
        for by_split in groups.values()
        for a, b in CHECKED_PAIRS
        for i in by_split.get(a, [])
        for j in by_split.get(b, [])
    ]


def build_report(prints: list[Fingerprint], threshold: float, max_examples: int = 50) -> dict:
    """Counts and examples per fingerprint kind and split pair, plus pieces that appear in more than one split."""
    notes = find_exact_pairs(prints, "notes")
    pairs = {
        "audio": find_exact_pairs(prints, "audio"),
        # Equal hashes mean equal n-gram sets, so both clips of a pair have the same content.
        "notes": [pair for pair in notes if prints[pair[0]].has_content],
        "notes-low-content": [pair for pair in notes if not prints[pair[0]].has_content],
        "note-ngrams": find_near_pairs(prints, "note-ngrams", threshold),
        "melody-ngrams": find_near_pairs(prints, "melody-ngrams", threshold),
    }
    kinds = {}
    for kind, found in pairs.items():
        by_pair = Counter("/".join(sorted((prints[i].split, prints[j].split))) for i, j, _ in found)
        examples = [
            {"clips": [prints[i].clip_id, prints[j].clip_id], "jaccard": jac} for i, j, jac in found[:max_examples]
        ]
        piece_pairs = sorted({tuple(sorted((prints[i].piece_id, prints[j].piece_id))) for i, j, _ in found})
        kinds[kind] = {
            "gating": kind in GATING,
            "pairs": dict(sorted(by_pair.items())),
            "piece_pairs": len(piece_pairs),
            "examples": examples,
            "piece_examples": [list(p) for p in piece_pairs[:max_examples]],
        }
    splits_of_piece: dict[tuple[str, str], set[str]] = defaultdict(set)
    for p in prints:
        splits_of_piece[(p.source, p.piece_id)].add(p.split)
    shared = sorted(f"{s}:{pid}" for (s, pid), splits in splits_of_piece.items() if len(splits) > 1)
    too_short = Counter(p.split for p in prints if not p.has_content)
    clean = not shared and all(not v["pairs"] for k, v in kinds.items() if v["gating"])
    return {
        "clean": clean,
        "clips": dict(sorted(Counter(p.split for p in prints).items())),
        "threshold": threshold,
        "too_short_to_fingerprint": dict(sorted(too_short.items())),
        "pieces_in_several_splits": shared[:max_examples],
        "pieces_in_several_splits_count": len(shared),
        "kinds": kinds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build_dirs", type=Path, nargs="+")
    parser.add_argument("--threshold", type=float, default=0.5, help="n-gram Jaccard of a near duplicate")
    parser.add_argument("--out", type=Path, help="default: <first build dir>/overlap.json")
    args = parser.parse_args()
    prints = [build_fingerprint(row) for row in iter_rows(args.build_dirs)]
    report = build_report(prints, args.threshold)
    out = args.out or args.build_dirs[0] / "overlap.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    for kind, r in report["kinds"].items():
        print(
            f"{kind:17s} {'gating' if r['gating'] else 'review':6s} pairs={r['pairs']} piece_pairs={r['piece_pairs']}"
        )
    print(f"pieces in several splits: {report['pieces_in_several_splits_count']}; clean={report['clean']} -> {out}")
    sys.exit(0 if report["clean"] else 1)


if __name__ == "__main__":
    main()
