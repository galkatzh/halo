"""Slakh2100 (CC BY 4.0): Lakh MIDI rendered with sample-based virtual instruments, mixes with aligned MIDI.

Reads the full redux release (`<raw_root>/slakh2100/`, split folders) or BabySlakh (`<raw_root>/babyslakh/`,
its first 20 tracks). Only stems with both MIDI and rendered audio are labelled; drum stems stay unlabelled.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import yaml

from mtx.data.sources.base import Piece, SourceBase, Split, Track
from mtx.data.sources.midi_files import load_midi_tracks

SLAKH_LICENSE = "CC-BY-4.0"
_FOLDER_SPLITS: dict[str, Split] = {"train": "train", "validation": "val", "test": "test"}
# Slakh2100's original split by track number; the redux release keeps it and drops duplicates ("omitted").
SPLIT_BY_TRACK: tuple[tuple[int, Split], ...] = ((1500, "train"), (1875, "val"), (2100, "test"))


def resolve_track_split(track: str) -> Split:
    number = int(track.removeprefix("Track"))
    return next(split for last, split in SPLIT_BY_TRACK if number <= last)


class SlakhSource(SourceBase):
    name = "slakh"
    kind = "synthetic"  # rendered from MIDI, not recorded: real-audio metrics leave it out

    def __init__(self, raw_root: Path, clips: Mapping[Split, int], asset: str = "babyslakh") -> None:
        super().__init__(raw_root, clips)
        self.asset = asset

    def list_pieces(self) -> list[Piece]:
        pieces = []
        for meta in sorted((self.raw_root / self.asset).rglob("Track*/metadata.yaml")):
            track = meta.parent
            mix = next((p for p in (track / "mix.flac", track / "mix.wav") if p.is_file()), None)
            folder = track.parent.name
            if mix is None or folder == "omitted":
                continue
            split = _FOLDER_SPLITS.get(folder) or resolve_track_split(track.name)
            pieces.append(Piece(self.name, track.name, split, SLAKH_LICENSE, audio_path=mix, meta={"dir": str(track)}))
        return sorted(pieces, key=lambda p: p.piece_id)

    def load_tracks(self, piece: Piece) -> list[Track]:
        track_dir = Path(piece.meta["dir"])
        meta = yaml.safe_load((track_dir / "metadata.yaml").read_text())
        tracks = []
        for stem, info in sorted(meta["stems"].items()):
            midi = track_dir / "MIDI" / f"{stem}.mid"
            rendered = any((track_dir / "stems" / f"{stem}{ext}").is_file() for ext in (".flac", ".wav"))
            if not (midi.is_file() and rendered):
                continue
            is_drum = bool(info["is_drum"])
            program = 0 if is_drum else int(info["program_num"])
            tracks += load_midi_tracks(midi, program=program, is_drum=is_drum)
        return tracks
