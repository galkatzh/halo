"""Non-LLM baseline: a note at every onset-marked peak, held while its pitch keeps a peak in the frames that follow.

It reads the same prompt the model reads (`fmt.frames_from_prompt`), so its scores show what the peaks give with no
learning. With `merge_cue_runs`, a run of onset marks in consecutive frames of one pitch is one note, not one each.
"""

from __future__ import annotations

from mtx import fmt
from mtx.evaluate.generation import Completer, Completions, SamplingParams

# Octave, octave plus a fifth, two octaves: the strongest partials of a lower note, which also get onset cues.
OVERTONE_INTERVALS = (12, 19, 24)


def build_heuristic_answer(
    prompt: str, n_frames: int, *, min_level: int, drop_overtones: bool, merge_cue_runs: bool
) -> str:
    """The answer text for one prompt. With `drop_overtones`, a cue sitting an overtone interval above an at least
    as loud cue of the same frame is read as that lower note's partial and skipped."""
    frames = fmt.frames_from_prompt(prompt)
    present = {(t, p.pitch) for t, peaks in frames.items() for p in peaks}
    cue_cells = {(t, p.pitch) for t, peaks in frames.items() for p in peaks if p.onset}
    if merge_cue_runs:
        cue_cells = {(t, pitch) for t, pitch in cue_cells if (t - 1, pitch) not in cue_cells}
    notes = []
    for t, peaks in frames.items():
        cues = {p.pitch: p.level for p in peaks if (t, p.pitch) in cue_cells and p.level >= min_level}
        for pitch, level in cues.items():
            if drop_overtones and any(cues.get(pitch - i, 0) >= level for i in OVERTONE_INTERVALS):
                continue
            end = t + 1
            while end < n_frames and (end, pitch) in present and (end, pitch) not in cue_cells:
                end += 1
            notes.append(fmt.Note(t, pitch, end))
    return fmt.encode_notes(notes)


def build_heuristic_completer(*, min_level: int, drop_overtones: bool, merge_cue_runs: bool) -> Completer:
    """A `Completer` answering each row with the baseline; one deterministic answer, so it refuses `n` above 1."""

    def complete(row: dict, params: SamplingParams) -> Completions:
        if params.n != 1:
            raise ValueError("the heuristic baseline gives one answer per prompt")
        answer = build_heuristic_answer(
            row["prompt"][-1]["content"],
            row["n_frames"],
            min_level=min_level,
            drop_overtones=drop_overtones,
            merge_cue_runs=merge_cue_runs,
        )
        return Completions([answer], ["stop"], 0)

    return complete
