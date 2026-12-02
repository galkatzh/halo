"""Standard MIDI files -> note tracks in seconds (pretty_midi), one track per MIDI instrument."""

from __future__ import annotations

import warnings
from pathlib import Path

import pretty_midi

from mtx.data.sources.base import NoteEvent, Track


def load_midi_tracks(path: Path, program: int | None = None, is_drum: bool | None = None) -> list[Track]:
    """Every non-empty instrument of a MIDI file; `program`/`is_drum` override the file's own values."""
    with warnings.catch_warnings():
        # Meta events on tracks other than the first are common in the wild and harmless to note timing.
        warnings.filterwarnings(
            "ignore", message="Tempo, Key or Time signature change events found on non-zero tracks"
        )
        pm = pretty_midi.PrettyMIDI(str(path))
    tracks = []
    for inst in pm.instruments:
        if not inst.notes:
            continue
        # pretty_midi may hand back numpy integers; the render JSON needs plain ones.
        prog = int(inst.program if program is None else program)
        drum = bool(inst.is_drum if is_drum is None else is_drum)
        notes = tuple(
            NoteEvent(float(n.start), float(n.end), int(n.pitch), int(n.velocity), prog, drum)
            for n in sorted(inst.notes, key=lambda n: (n.start, n.pitch))
            if n.end > n.start
        )
        tracks.append(Track(prog, drum, notes, inst.name))
    return tracks
