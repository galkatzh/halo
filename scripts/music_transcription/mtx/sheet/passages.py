"""Passages: the reference score of a performed stretch and the frames its beats are played at, and the one-call
sheet task over it. The prompt holds the Basic Pitch features of the whole passage; the answer is the notes heard, as
working, then the score.
"""

from __future__ import annotations

from collections.abc import Iterable

from mtx.fmt import FPS, NOTE_MODEL_VERSION, Note, build_prompt_fields, encode_notes
from mtx.sheet.score import Score, ScoreNote, build_score, quarter_onset
from mtx.sheet.tempo_map import resolve_quarter_at, resolve_time_s

PASSAGE_S = 20.0
PASSAGE_FRAMES = round(PASSAGE_S * FPS)
NOTES_OPEN, NOTES_CLOSE = "<notes>", "</notes>"
SHEET_PROMPT_TEMPLATE = """Write the sheet music of the passage below.

{input}

Answer in two parts. First the notes you hear, between `<notes>` and `</notes>`: one note per line as `onset pitch offset`, the frame where the note starts, its MIDI pitch, and the frame where it ends (offset > onset, at most {n_frames}), sorted by onset, then pitch, leaving out notes that started before frame 0; `{empty}` if none starts. Then the score. Its first three lines are `key <tonic> <major or minor>` (e.g. `key Eb major`), `meter <beats>/<beat unit>` (e.g. `meter 6/8`) and `tempo <quarter notes per minute>`. Then one line per onset, in time order: the bar number (the first bar the passage starts in is bar 1), the onset's position in its bar in quarter notes, then every note starting there as `<pitch name><octave>:<length in quarter notes>`, lowest first, e.g. `3 3/2 F#4:1/2 A4:1/2`. Spell pitch names as the key does; C4 is middle C. Positions and lengths are whole numbers or fractions such as 1/2, 3/2 or 1/3; `{empty}` after the three lines if no note starts. Write nothing else.

<frames>
{frames}
</frames>"""


def renumber_bars(score: Score) -> Score:
    """The score with its first bar holding a note numbered 1."""
    first = min((n.bar for n in score.notes), default=1)
    notes = [ScoreNote(n.bar - first + 1, n.pos, n.pitch, n.spelling, n.duration) for n in score.notes]
    return build_score(score.key, score.meter, score.tempo_qpm, notes)


def find_passage_notes(
    score: Score, quarter_times_s: tuple[float, ...], start_s: float, duration_s: float
) -> list[ScoreNote]:
    """The notes of `score` performed inside `[start_s, start_s + duration_s)`, in the score's own bars."""
    end_s = start_s + duration_s
    return [
        n for n in score.notes if start_s <= resolve_time_s(quarter_times_s, quarter_onset(n, score.meter)) < end_s
    ]


def cut_passage_score(score: Score, quarter_times_s: tuple[float, ...], start_s: float, duration_s: float) -> Score:
    """The reference score of `[start_s, start_s + duration_s)` of a performance: the notes performed inside it,
    numbered from the first bar they start in, at the tempo the stretch is played (quarters per minute, rounded)."""
    kept = find_passage_notes(score, quarter_times_s, start_s, duration_s)
    end_s = start_s + duration_s
    quarters = resolve_quarter_at(quarter_times_s, end_s) - resolve_quarter_at(quarter_times_s, start_s)
    return renumber_bars(build_score(score.key, score.meter, round(60.0 * quarters / duration_s), kept))


def build_bar_grid(
    score: Score, quarter_times_s: tuple[float, ...], start_s: float, duration_s: float = PASSAGE_S
) -> list[list[int]]:
    """Per bar of the passage's reference score, from its bar 1 to the last bar starting inside the passage, the
    frames its beats are played at, counted from the passage's start (negative before it); none without notes."""
    kept = find_passage_notes(score, quarter_times_s, start_s, duration_s)
    if not kept:
        return []
    meter = score.meter
    beats = meter.bar_quarters / meter.beat_quarters
    if beats.denominator != 1:
        raise ValueError(f"a {meter} bar is not a whole number of beats")
    n_frames = round(duration_s * FPS)
    bars, bar = [], min(n.bar for n in kept)
    while True:
        downbeat_q = (bar - 1) * meter.bar_quarters
        frames = [
            round((resolve_time_s(quarter_times_s, downbeat_q + j * meter.beat_quarters) - start_s) * FPS)
            for j in range(int(beats))
        ]
        if frames[0] >= n_frames:
            return bars
        bars.append(frames)
        bar += 1


def build_sheet_prompt(frames_text: str, n_frames: int = PASSAGE_FRAMES) -> str:
    """The user message asking for the notes and the score of a passage from its features."""
    return SHEET_PROMPT_TEMPLATE.format(frames=frames_text, **build_prompt_fields(n_frames, NOTE_MODEL_VERSION))


def encode_sheet_answer(notes: Iterable[Note], score_text: str) -> str:
    """The answer a passage trains toward: its notes in their block, then its score."""
    return f"{NOTES_OPEN}\n{encode_notes(notes)}\n{NOTES_CLOSE}\n{score_text}"


def split_sheet_answer(text: str) -> tuple[str, str]:
    """(notes text, score text) of an answer. One with no closed notes block is read as all score, and its notes
    as missing, so a model that skips the working is graded on its score alone."""
    if NOTES_CLOSE not in text:
        return "", text
    head, score_text = text.rsplit(NOTES_CLOSE, 1)
    return head.rsplit(NOTES_OPEN, 1)[-1], score_text


def build_sheet_messages(
    frames_text: str, n_frames: int = PASSAGE_FRAMES, target: str | None = None
) -> list[dict[str, str]]:
    """Chat messages for one passage; with `target`, the assistant turn an SFT row trains on."""
    messages = [{"role": "user", "content": build_sheet_prompt(frames_text, n_frames)}]
    if target is not None:
        messages.append({"role": "assistant", "content": target})
    return messages
