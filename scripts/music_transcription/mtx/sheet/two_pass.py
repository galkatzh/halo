"""The two-pass sheet task. Pass 1 is the note task on each 5 s window of a passage, cut from the passage's features;
pass 2 reads the windows' notes, joined, and writes the score after two working steps: the notes per pitch class (what
the key is read from), then the frames of each bar's beats (what bar positions are read from).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Literal

from mtx.fmt import (
    EMPTY_ANSWER,
    FPS,
    NOTE_MODEL_VERSION,
    Note,
    build_messages,
    decode_frames,
    decode_notes,
    encode_frames,
    encode_notes,
)
from mtx.sheet.passages import PASSAGE_FRAMES

WINDOW_FRAMES = 125  # the 5 s clips the note model was trained on
PASSAGE_WINDOWS = PASSAGE_FRAMES // WINDOW_FRAMES
WINDOW_ID = "{passage}#{k}"  # the id of a passage's window k in pass-1 rows
PITCH_CLASSES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
CLASSES_PREFIX, BAR_PREFIX, KEY_PREFIX = "classes", "bar", "key"
# What a second-pass prompt says its input is: the joined window notes of a passage, laid out as `NOTE_LAYOUTS` says.
NOTES_INPUT = "The input is the notes a transcription model heard in {seconds:g} s of music: {layout}, at {fps} frames per second ({frame_ms} ms per frame), frame 0 being the start of the passage. The transcription makes mistakes: notes can be missing or extra and times are approximate. It was made in pieces of {window_frames} frames, so a note held across a multiple of {window_frames} may end there."
NoteLayout = Literal["numbers", "names"]
NOTE_LAYOUTS: dict[NoteLayout, str] = {
    "numbers": "one note per line as `onset pitch offset`, the frame where the note starts, its MIDI pitch, and the frame where it ends",
    "names": "one line per onset, the frame where notes start, then each note starting there as `<pitch name><octave>:<end frame>`, lowest first, C4 being middle C",
}
ENGRAVE_PROMPT_TEMPLATE = """Write the sheet music of the passage below.

{notes_input}

Work in two steps, then write the score.
1. Count the input's notes of each pitch class: `classes` then `<class>:<count>` for {classes}.
2. Find the beat: one line per bar, from bar 1 (the bar the first note starts in) to the last bar that starts before frame {n_frames}: `bar <number>` then the frame each of its beats is played at, negative before frame 0. A beat is the meter's beat unit (a quarter note in 4/4, a half note in 2/2, an eighth note in 3/8), but a dotted quarter in 6/8, 9/8 and 12/8. E.g. `bar 2 64 83 102 121`.

Then the score. Its first three lines are `key <tonic> <major or minor>` (e.g. `key Eb major`), `meter <beats>/<beat unit>` (e.g. `meter 6/8`) and `tempo <quarter notes per minute>`. Then one line per onset, in time order: the bar number, the onset's position in its bar in quarter notes, then every note starting there as `<pitch name><octave>:<length in quarter notes>`, lowest first, e.g. `3 3/2 F#4:1/2 A4:1/2`. Spell pitch names as the key does; C4 is middle C. Positions and lengths are whole numbers or fractions such as 1/2, 3/2 or 1/3. Write nothing else.

<notes>
{notes}
</notes>"""


def split_window_frames(frames_text: str, n_windows: int = PASSAGE_WINDOWS) -> list[str]:
    """A passage's `<frames>` body cut into its windows', each numbered from 0."""
    windows: list[dict] = [{} for _ in range(n_windows)]
    for t, peaks in decode_frames(frames_text).items():
        windows[t // WINDOW_FRAMES][t % WINDOW_FRAMES] = peaks
    return [encode_frames(w) for w in windows]


def cut_window_notes(notes: Iterable[Note], k: int) -> list[Note]:
    """The reference notes of window `k` of a passage, in the window's frames: those starting inside it, ending at its
    end at the latest, as the note task's targets are cut."""
    start = k * WINDOW_FRAMES
    return [
        Note(n.onset - start, n.pitch, min(n.offset - start, WINDOW_FRAMES))
        for n in notes
        if start <= n.onset < start + WINDOW_FRAMES
    ]


def build_window_messages(frames_text: str) -> list[dict[str, str]]:
    """The note-task prompt of one window: the same text the note model was trained on."""
    return build_messages(frames_text, WINDOW_FRAMES, features_version=NOTE_MODEL_VERSION)


def stitch_window_notes(windows: Sequence[Iterable[Note]]) -> list[Note]:
    """The notes of a passage's consecutive windows, each in its own frames, as one list in the passage's frames."""
    return sorted(
        Note(n.onset + k * WINDOW_FRAMES, n.pitch, n.offset + k * WINDOW_FRAMES)
        for k, notes in enumerate(windows)
        for n in notes
    )


def encode_pitch_classes(notes: Iterable[Note]) -> str:
    """The first working step: how many notes of each pitch class `notes` hold."""
    counts = [0] * len(PITCH_CLASSES)
    for n in notes:
        counts[n.pitch % 12] += 1
    return " ".join([CLASSES_PREFIX] + [f"{name}:{c}" for name, c in zip(PITCH_CLASSES, counts, strict=True)])


def encode_bar_grid(bars: Sequence[Sequence[int]]) -> str:
    """The second working step: per bar, numbered from 1, the frames of its beats."""
    return "\n".join(f"{BAR_PREFIX} {i} " + " ".join(map(str, frames)) for i, frames in enumerate(bars, 1))


def encode_engrave_answer(notes: Iterable[Note], bars: Sequence[Sequence[int]], score_text: str) -> str:
    """The answer pass 2 trains toward: the pitch classes of the notes it read, the bar grid, then the score."""
    steps = [encode_pitch_classes(notes)] + ([encode_bar_grid(bars)] if bars else [])
    return "\n".join([*steps, score_text])


def split_engrave_answer(text: str) -> tuple[str, str]:
    """(working steps, score text) of a pass-2 answer: the score starts at its first `key` line. One with no such
    line is read as all score, so it is graded as the malformed score it is."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip().startswith(f"{KEY_PREFIX} "):
            return "\n".join(lines[:i]), "\n".join(lines[i:])
    return "", text


def encode_named_notes(notes: Iterable[Note]) -> str:
    """Notes in the `names` layout: one line per onset frame, then `<pitch name><octave>:<offset>` for each note
    starting there, lowest first; `none` when there are none."""
    by_onset: dict[int, list[str]] = {}
    for n in sorted(set(notes)):
        by_onset.setdefault(n.onset, []).append(f"{PITCH_CLASSES[n.pitch % 12]}{n.pitch // 12 - 1}:{n.offset}")
    return "\n".join(f"{t} " + " ".join(names) for t, names in by_onset.items()) or EMPTY_ANSWER


def encode_input_notes(notes: Iterable[Note], layout: NoteLayout) -> str:
    """A second-pass prompt's `<notes>` body in `layout`."""
    return encode_named_notes(notes) if layout == "names" else encode_notes(notes)


def describe_notes_input(n_frames: int, layout: NoteLayout = "numbers") -> str:
    """The paragraph of a second-pass prompt that describes its input notes."""
    return NOTES_INPUT.format(
        seconds=n_frames / FPS,
        layout=NOTE_LAYOUTS[layout],
        fps=FPS,
        frame_ms=1000 // FPS,
        window_frames=WINDOW_FRAMES,
    )


def resolve_passage_notes(passage_id: str, window_answers: Mapping[str, str]) -> list[Note]:
    """The notes pass 1 wrote for a passage's windows, joined; raises when it answered none of one window."""
    windows = []
    for k in range(PASSAGE_WINDOWS):
        window_id = WINDOW_ID.format(passage=passage_id, k=k)
        if window_id not in window_answers:
            raise KeyError(f"pass 1 has no answer for {window_id}")
        windows.append(decode_notes(window_answers[window_id], WINDOW_FRAMES).notes)
    return stitch_window_notes(windows)


def build_engrave_prompt(notes: Iterable[Note], n_frames: int = PASSAGE_FRAMES, layout: NoteLayout = "numbers") -> str:
    """The user message asking for the score of a passage of `n_frames` frames from its transcribed notes, written
    in `layout`."""
    return ENGRAVE_PROMPT_TEMPLATE.format(
        notes_input=describe_notes_input(n_frames, layout),
        n_frames=n_frames,
        classes=", ".join(PITCH_CLASSES),
        notes=encode_input_notes(notes, layout),
    )


def build_engrave_messages(
    notes: Iterable[Note],
    n_frames: int = PASSAGE_FRAMES,
    target: str | None = None,
    layout: NoteLayout = "numbers",
) -> list[dict[str, str]]:
    """Chat messages for pass 2 of one passage; with `target`, the assistant turn an SFT row trains on."""
    messages = [{"role": "user", "content": build_engrave_prompt(notes, n_frames, layout)}]
    if target is not None:
        messages.append({"role": "assistant", "content": target})
    return messages
