"""Reference scores of GuitarSet excerpts: key, meter, tempo and beats as its JAMS annotations give them (the players
followed a click, so the beats are a strict grid), notes snapped to those beats by the baseline's quantizer; and their
chords, as the lead sheet the players read gives them."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from mtx.sheet.quantize import PerformedNote, quantize_to_beats
from mtx.sheet.score import Key, Meter, Score


def _annotation(doc: Mapping, namespace: str) -> list[dict]:
    found = [a for a in doc["annotations"] if a["namespace"] == namespace]
    if not found:
        raise ValueError(f"the JAMS document has no {namespace!r} annotation")
    return found[0]["data"]


def resolve_guitarset_notes(doc: Mapping, start_s: float, end_s: float) -> list[PerformedNote]:
    """Every string's notes starting in [start_s, end_s), times from `start_s`, pitches rounded to semitones."""
    return sorted(
        (d["time"] - start_s, d["time"] + d["duration"] - start_s, int(round(d["value"])))
        for a in doc["annotations"]
        if a["namespace"] == "note_midi"
        for d in a["data"]
        if d["duration"] > 0 and start_s <= d["time"] < end_s
    )


def build_guitarset_score(doc: Mapping, start_s: float, end_s: float) -> Score:
    """The reference score of the excerpt [start_s, end_s) of a parsed GuitarSet JAMS document."""
    tonic, mode = _annotation(doc, "key_mode")[0]["value"].split(":")
    beats = _annotation(doc, "beat_position")
    first = beats[0]["value"]
    meter = Meter(int(first["num_beats"]), int(first["beat_units"]))
    downbeat = next(i for i, b in enumerate(beats) if b["value"]["position"] == 1)
    times = np.array([b["time"] for b in beats]) - start_s
    tempo = int(round(_annotation(doc, "tempo")[0]["value"]))
    return quantize_to_beats(
        resolve_guitarset_notes(doc, start_s, end_s), times, meter, downbeat, Key(tonic, mode), tempo
    )


def resolve_guitarset_chords(doc: Mapping) -> list[tuple[float, float, str]]:
    """The excerpt's lead-sheet chords, `(time, duration, Harte label)`: the first chord annotation, the instructed one
    (the second is the chords as played, inferred from the notes)."""
    return [(d["time"], d["duration"], d["value"]) for d in _annotation(doc, "chord")]
