"""GuitarSet (CC BY 4.0): 360 solo-guitar excerpts, 6 players each playing the same 30 lead sheets, comp and solo.

There is no official split, and every player plays every lead sheet. A lead sheet is one of 15 progressions (style
and number, `Rock1`) at one of two tempi and keys, which the transposition-invariant overlap check would match, so
progressions are held out whole. Test is `TEST_PLAYERS` on `TEST_PROGRESSIONS`; excerpts that cross the two (a test
player on another progression, another player on a test one) are dropped, so no test player or progression is heard
in train or val. Val is a few other excerpts (`VAL_PLAYER` on `VAL_PROGRESSIONS`); the rest is train.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import soundfile as sf

from mtx.data.sources.base import NoteEvent, Piece, SourceBase, Split, Track

GUITARSET_LICENSE = "CC-BY-4.0"
ASSET = "guitarset"
# 2 players x 5 progressions x 2 tempi x comp/solo = 40 test excerpts; this pair of sizes keeps the most for train.
TEST_PLAYERS = frozenset({"04", "05"})
TEST_PROGRESSIONS = frozenset({"BN1", "Funk2", "Jazz3", "Rock1", "SS2"})
VAL_PLAYER = "03"
VAL_PROGRESSIONS = frozenset({"BN2", "Jazz1", "Rock3"})
GUITAR_PROGRAM = 25  # GM acoustic guitar (steel)
_EXCERPT = re.compile(r"^(?P<player>\d\d)_(?P<progression>[A-Za-z]+\d)-\d+-[A-G][b#]?_(?:comp|solo)$")


def resolve_guitarset_split(stem: str) -> Split | None:
    """The split of excerpt `stem` (`05_Rock1-130-A_comp`), or None when it crosses the test hold-out."""
    m = _EXCERPT.match(stem)
    if m is None:
        raise ValueError(f"{stem!r} is not a GuitarSet excerpt name: <player>_<style><n>-<bpm>-<key>_<comp|solo>")
    in_test = (m["player"] in TEST_PLAYERS, m["progression"] in TEST_PROGRESSIONS)
    if all(in_test):
        return "test"
    if any(in_test):
        return None
    if m["player"] == VAL_PLAYER and m["progression"] in VAL_PROGRESSIONS:
        return "val"
    return "train"


class GuitarSetSource(SourceBase):
    name = "guitarset"
    kind = "real"

    def list_pieces(self) -> list[Piece]:
        root = self.raw_root / ASSET
        pieces = []
        for jams in sorted((root / "annotation").glob("*.jams")):
            split = resolve_guitarset_split(jams.stem)
            if split is None:
                continue
            audio = root / "audio_mono-mic" / f"{jams.stem}_mic.wav"
            pieces.append(
                Piece(
                    self.name,
                    jams.stem,
                    split,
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
