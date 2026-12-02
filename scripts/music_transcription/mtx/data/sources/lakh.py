"""Lakh MIDI (CC BY 4.0) to render: `clean_midi` (Artist/Title.mid) or `lmd_matched` / `lmd_full` (md5 names).

Pieces are grouped by song (clean_midi: artist and title without the `.N` version suffix; lmd_matched: the MSD
track) so versions of one song share a split. A song behind a Slakh2100 track takes that track's split, other
songs a stable hash split, and songs credited to a composer of a real val/test piece are left out entirely.
The first listing parses every file once into `index.jsonl` beside the data (in parallel).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from mtx.data.resources import resolve_workers
from mtx.data.sources.base import Piece, SourceBase, Split, Track
from mtx.data.sources.midi_files import load_midi_tracks
from mtx.data.sources.slakh import resolve_track_split
from mtx.data.splits import load_protected_composers, merge_splits, normalize_name, resolve_hash_split

LAKH_LICENSE = "CC-BY-4.0"
INDEX_FILE = "index.jsonl"
SLAKH_SPLITS_FILE = Path("slakh-splits") / "duplicates.json"
MIN_PITCHED_NOTES = 50
INDEX_WORKER_PEAK_GB = 0.4  # one pretty_midi parse of a large file
TASKS_PER_INDEX_WORKER = 2000
MAX_DURATION_S = 900.0


def _song_group(relpath: str) -> str:
    parts = Path(relpath).parts
    if len(parts) >= 2 and not re.fullmatch(r"[0-9a-f]{32}\.midi?", parts[-1]):
        title = re.sub(r"(\.\d+)?\.midi?$", "", parts[-1], flags=re.IGNORECASE)
        return f"{normalize_name(parts[-2])}/{normalize_name(title)}"
    if len(parts) >= 2 and parts[-2].startswith("TR"):
        return parts[-2]  # lmd_matched: <c3>/<c4>/<c5>/<MSD id>/<md5>.mid
    return Path(relpath).stem


def _index_entry(args: tuple[Path, Path]) -> dict:
    root, path = args
    data = path.read_bytes()
    entry = {"md5": hashlib.md5(data).hexdigest(), "path": str(path.relative_to(root)), "group": ""}
    entry["group"] = _song_group(entry["path"])
    try:
        tracks = load_midi_tracks(path)
    except Exception as err:  # Lakh holds files no MIDI parser accepts; they are indexed as bad
        return {**entry, "error": f"{type(err).__name__}: {err}"[:200]}
    pitched = [n for t in tracks if not t.is_drum for n in t.notes]
    entry["duration_s"] = round(max((n.offset_s for t in tracks for n in t.notes), default=0.0), 3)
    entry["pitched_notes"] = len(pitched)
    return entry


def build_lakh_index(root: Path, workers: int | None = None) -> list[dict]:
    """Parse every `.mid` under `root` and save `index.jsonl` there; returns the entries sorted by path."""
    files = sorted(p for p in root.rglob("*") if p.suffix.lower() in {".mid", ".midi"})
    n = resolve_workers(workers, INDEX_WORKER_PEAK_GB)
    with ProcessPoolExecutor(n, mp_context=get_context("spawn"), max_tasks_per_child=TASKS_PER_INDEX_WORKER) as pool:
        entries = list(pool.map(_index_entry, [(root, f) for f in files], chunksize=64))
    tmp = root / (INDEX_FILE + ".tmp")
    tmp.write_text("".join(json.dumps(e) + "\n" for e in entries))
    tmp.replace(root / INDEX_FILE)
    return entries


def load_slakh_md5_splits(raw_root: Path) -> dict[str, Split]:
    """Lakh md5 -> split of the Slakh2100 track rendered from it (and its listed duplicates)."""
    path = raw_root / SLAKH_SPLITS_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; fetch it with `python -m mtx.data.download slakh-splits`")
    out: dict[str, Split] = {}
    for track, info in json.loads(path.read_text()).items():
        split = resolve_track_split(track)
        for md5 in [info["midi_md5"], *info["midi_duplicates"]]:
            out[md5] = merge_splits([split, out.get(md5, "train")])
    return out


class LakhSource(SourceBase):
    name = "synth-lakh"
    kind = "synthetic"

    def __init__(
        self,
        raw_root: Path,
        clips: Mapping[Split, int],
        asset: str = "lakh-clean",
        val_fraction: float = 0.02,
        test_fraction: float = 0.02,
    ) -> None:
        super().__init__(raw_root, clips)
        self.root = raw_root / asset
        self.val_fraction, self.test_fraction = val_fraction, test_fraction

    def load_index(self) -> list[dict]:
        path = self.root / INDEX_FILE
        if not path.is_file():
            return build_lakh_index(self.root)
        return [json.loads(line) for line in path.read_text().splitlines()]

    def list_pieces(self) -> list[Piece]:
        entries = [
            e
            for e in self.load_index()
            if "error" not in e and e["pitched_notes"] >= MIN_PITCHED_NOTES and 0 < e["duration_s"] <= MAX_DURATION_S
        ]
        slakh = load_slakh_md5_splits(self.raw_root)
        protected = load_protected_composers(self.raw_root)
        groups: dict[str, list[dict]] = defaultdict(list)
        for e in entries:
            groups[e["group"]].append(e)
        pieces, seen = [], set()
        for group, members in sorted(groups.items()):
            artist = group.split("/")[0] if "/" in group else ""
            if protected & set(artist.split()):
                continue
            hashed = resolve_hash_split(group, self.val_fraction, self.test_fraction)
            split = merge_splits([hashed, *(slakh[m["md5"]] for m in members if m["md5"] in slakh)])
            for m in members:
                if m["md5"] in seen:  # byte-identical copies under two names render once
                    continue
                seen.add(m["md5"])
                pieces.append(
                    Piece(
                        self.name,
                        m["md5"],
                        split,
                        LAKH_LICENSE,
                        midi_path=self.root / m["path"],
                        duration_s=m["duration_s"],
                        meta={"group": group},
                    )
                )
        return sorted(pieces, key=lambda p: p.piece_id)

    def load_tracks(self, piece: Piece) -> list[Track]:
        return load_midi_tracks(piece.midi_path)
