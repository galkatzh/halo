"""MAESTRO v3: piano performances with aligned MIDI (CC BY-NC-SA 4.0), as MIDI to render and as real audio.

The MIDI-only zip is small; the audio of each performance is fetched on its own (`mtx.data.maestro_audio`).
"""

from __future__ import annotations

import csv
from pathlib import Path

from mtx.data.sources.base import Piece, SourceBase, Split, Track
from mtx.data.sources.midi_files import load_midi_tracks

MAESTRO_LICENSE = "CC-BY-NC-SA-4.0"
MIDI_ASSET = "maestro-midi"
AUDIO_DIR = "maestro-audio"
SPLITS_BY_NAME: dict[str, Split] = {"train": "train", "validation": "val", "test": "test"}


def load_maestro_rows(raw_root: Path) -> list[dict[str, str]]:
    with (raw_root / MIDI_ASSET / "maestro-v3.0.0.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def _piece_id(row: dict[str, str]) -> str:
    return Path(row["midi_filename"]).stem


def _midi_path(raw_root: Path, row: dict[str, str]) -> Path:
    return raw_root / MIDI_ASSET / "maestro-v3.0.0-midi" / "maestro-v3.0.0" / row["midi_filename"]


class MaestroMidiSource(SourceBase):
    """The performances' MIDI, rendered by our synthesizers; renders keep the performance's split."""

    name = "synth-maestro-midi"
    kind = "synthetic"

    def list_pieces(self) -> list[Piece]:
        pieces = [
            Piece(
                self.name,
                _piece_id(row),
                SPLITS_BY_NAME[row["split"]],
                MAESTRO_LICENSE,
                midi_path=_midi_path(self.raw_root, row),
                duration_s=float(row["duration"]),
                meta={"composer": row["canonical_composer"], "title": row["canonical_title"]},
            )
            for row in load_maestro_rows(self.raw_root)
        ]
        return sorted(pieces, key=lambda p: p.piece_id)

    def load_tracks(self, piece: Piece) -> list[Track]:
        return load_midi_tracks(piece.midi_path, program=0, is_drum=False)


class MaestroAudioSource(MaestroMidiSource):
    """The recordings, for the performances whose audio was fetched into `<raw_root>/maestro-audio/`."""

    name = "maestro"
    kind = "real"

    def list_pieces(self) -> list[Piece]:
        rows = {_piece_id(r): r for r in load_maestro_rows(self.raw_root)}
        out = []
        for piece in super().list_pieces():
            audio = self.raw_root / AUDIO_DIR / rows[piece.piece_id]["audio_filename"]
            if audio.is_file():
                out.append(
                    Piece(
                        self.name,
                        piece.piece_id,
                        piece.split,
                        piece.license,
                        audio,
                        piece.midi_path,
                        piece.duration_s,
                        piece.meta,
                    )
                )
        return out
