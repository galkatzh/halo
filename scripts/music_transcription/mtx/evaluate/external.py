"""Audio transcribers from outside this project (Basic Pitch, Transkun, YourMT3+, ...) scored like the model.

A transcriber writes one JSONL line per clip, `{"id", "notes": [[onset_s, offset_s, midi_pitch], ...]}`, with seconds
counted from the clip's start and drum notes left out. Its notes become an answer the way the build turns a clip's
notes into its target (`fmt.notes_from_seconds`), so a transcriber returning the reference notes scores 1.0.
"""

from __future__ import annotations

from pathlib import Path

from mtx import fmt
from mtx.evaluate.generation import Completer, Completions, SamplingParams, load_jsonl


def build_external_completer(path: Path) -> Completer:
    """A `Completer` answering each row with the transcriber's notes for its clip; refuses a clip it lacks."""
    notes = {r["id"]: r["notes"] for r in load_jsonl(path)}

    def complete(row: dict, params: SamplingParams) -> Completions:
        if params.n != 1:
            raise ValueError("an external transcriber gives one answer per clip")
        if row["id"] not in notes:
            raise KeyError(f"{path} has no notes for clip {row['id']}")
        events = [(onset_s, offset_s, int(pitch)) for onset_s, offset_s, pitch in notes[row["id"]]]
        answer = fmt.encode_notes(fmt.notes_from_seconds(events, 0.0, row["n_frames"]))
        return Completions([answer], ["stop"], 0)

    return complete
