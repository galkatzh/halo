"""GuitarSet (CC BY 4.0): 360 solo-guitar excerpts by 6 players with per-string note annotations (JAMS).

There is no official split; this one is by player, so no player's playing is in two splits.
"""

from __future__ import annotations

import json
from pathlib import Path

import soundfile as sf

from mtx.data.sources.base import NoteEvent, Piece, SourceBase, Split, Track

GUITARSET_LICENSE = "CC-BY-4.0"
ASSET = "guitarset"
PLAYER_SPLITS: dict[str, Split] = {
    "00": "train",
    "01": "train",
    "02": "train",
    "03": "train",
    "04": "val",
    "05": "test",
}
GUITAR_PROGRAM = 25  # GM acoustic guitar (steel)


class GuitarSetSource(SourceBase):
    name = "guitarset"
    kind = "real"

    def list_pieces(self) -> list[Piece]:
        root = self.raw_root / ASSET
        pieces = []
        for jams in sorted((root / "annotation").glob("*.jams")):
            audio = root / "audio_mono-mic" / f"{jams.stem}_mic.wav"
            pieces.append(
                Piece(
                    self.name,
                    jams.stem,
                    PLAYER_SPLITS[jams.stem[:2]],
                    GUITARSET_LICENSE,
                    audio_path=audio,
                    duration_s=sf.info(str(audio)).duration,
                    meta={"player": jams.stem[:2], "annotation": str(jams)},
                )
            )
        return pieces

    def load_tracks(self, piece: Piece) -> list[Track]:
        """One track per string, from the six `note_midi` annotations; pitches are rounded to semitones."""
        doc = json.loads(Path(piece.meta["annotation"]).read_text())
        tracks = []
        for ann in doc["annotations"]:
            if ann["namespace"] != "note_midi":
                continue
            events = (
                NoteEvent(
                    float(d["time"]),
                    float(d["time"] + d["duration"]),
                    int(round(d["value"])),
                    0,
                    GUITAR_PROGRAM,
                    False,
                )
                for d in ann["data"]
                if d["duration"] > 0
            )
            notes = tuple(sorted(events, key=lambda nt: (nt.onset_s, nt.pitch)))
            string = ann["annotation_metadata"]["data_source"]
            tracks.append(Track(GUITAR_PROGRAM, False, notes, f"string-{string}"))
        return tracks
