"""Passages: a stretch of a performed score cut into the 5 s windows the note model transcribes, the reference score
of that stretch, the windows' notes stitched back into one list, and the prompt that asks for the score.

"""

from __future__ import annotations

from collections.abc import Sequence

from mtx.fmt import FPS, Note, decode_notes, encode_notes
from mtx.sheet.score import Score, ScoreNote, build_score, quarter_onset
from mtx.sheet.tempo_map import resolve_quarter_at, resolve_time_s

WINDOW_S = 5.0  # what the note model was trained on
WINDOW_FRAMES = round(WINDOW_S * FPS)
PASSAGE_WINDOWS = 4
SHEET_PROMPT_TEMPLATE = """Write the sheet music of the passage below.

The input is the notes a transcription model heard in {seconds:g} s of music: one note per line as `onset pitch offset`, the frame where the note starts, its MIDI pitch, and the frame where it ends, at {fps} frames per second ({frame_ms} ms per frame), frame 0 being the start of the passage. The transcription makes mistakes: notes can be missing or extra and times are approximate. It was made in pieces of {window_frames} frames, so a note held across a multiple of {window_frames} may end there.

Answer with the score. First three lines: `key <tonic> <major or minor>` (e.g. `key Eb major`), `meter <beats>/<beat unit>` (e.g. `meter 6/8`) and `tempo <quarter notes per minute>`. Then one line per onset, in time order: the bar number (the first bar the passage starts in is bar 1), the onset's position in its bar in quarter notes, then every note starting there as `<pitch name><octave>:<length in quarter notes>`, lowest first, e.g. `3 3/2 F#4:1/2 A4:1/2`. Spell pitch names as the key does; C4 is middle C. Positions and lengths are whole numbers or fractions such as 1/2, 3/2 or 1/3. Write nothing else.

<notes>
{notes}
</notes>"""


def renumber_bars(score: Score) -> Score:
    """The score with its first bar holding a note numbered 1."""
    first = min((n.bar for n in score.notes), default=1)
    notes = [ScoreNote(n.bar - first + 1, n.pos, n.pitch, n.spelling, n.duration) for n in score.notes]
    return build_score(score.key, score.meter, score.tempo_qpm, notes)


def cut_passage_score(score: Score, quarter_times_s: tuple[float, ...], start_s: float, duration_s: float) -> Score:
    """The reference score of `[start_s, start_s + duration_s)` of a performance: the notes performed inside it,
    numbered from the first bar they start in, at the tempo the stretch is played (quarters per minute, rounded)."""
    end_s = start_s + duration_s
    kept = [
        n for n in score.notes if start_s <= resolve_time_s(quarter_times_s, quarter_onset(n, score.meter)) < end_s
    ]
    quarters = resolve_quarter_at(quarter_times_s, end_s) - resolve_quarter_at(quarter_times_s, start_s)
    return renumber_bars(build_score(score.key, score.meter, round(60.0 * quarters / duration_s), kept))


def stitch_window_notes(windows: Sequence[Sequence[Note]], window_frames: int = WINDOW_FRAMES) -> list[Note]:
    """The notes of consecutive windows, each in its own frames, as one list in the passage's frames."""
    return sorted(
        Note(n.onset + k * window_frames, n.pitch, n.offset + k * window_frames)
        for k, notes in enumerate(windows)
        for n in notes
    )


def build_sheet_prompt(notes: Sequence[Note], n_frames: int, window_frames: int = WINDOW_FRAMES) -> str:
    """The user message asking for the score of a passage of `n_frames` frames from its transcribed notes."""
    return SHEET_PROMPT_TEMPLATE.format(
        seconds=n_frames / FPS,
        fps=FPS,
        frame_ms=1000 // FPS,
        window_frames=window_frames,
        notes=encode_notes(notes),
    )


def notes_from_sheet_prompt(prompt: str) -> list[Note]:
    """The notes inside a prompt built by `build_sheet_prompt`."""
    start, end = prompt.index("<notes>\n") + len("<notes>\n"), prompt.rindex("\n</notes>")
    return decode_notes(prompt[start:end]).notes


def build_sheet_messages(
    notes: Sequence[Note], n_frames: int, target: str | None = None, window_frames: int = WINDOW_FRAMES
) -> list[dict[str, str]]:
    """Chat messages for one passage; with `target`, the assistant turn an SFT row trains on."""
    messages = [{"role": "user", "content": build_sheet_prompt(notes, n_frames, window_frames)}]
    if target is not None:
        messages.append({"role": "assistant", "content": target})
    return messages
