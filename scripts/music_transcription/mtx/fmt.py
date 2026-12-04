"""The prompt and answer text formats of music transcription: the one definition every stage uses.

The model reads per-frame peaks, as text, and answers with note events, as text. A features version names what the
peaks are (`INPUTS`): a spectrogram's, or an audio model's note activations; the line syntax is the same for both.
Both directions live here so the data builder, the reward and the eval parse exactly the same way.
Standard library only: this module runs inside the Halo image, which installs nothing extra.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

FORMAT_VERSION = "cqtpk-v2"  # the CQT front end of `mtx.data.features`
NOTE_MODEL_VERSION = "bpnote-v1"  # the note-model front end of `mtx.data.note_model`
FPS = 25  # frames per second: hop of 40 ms
MIDI_MIN, MIDI_MAX = 21, 108  # A0..C8, the piano range
LEVEL_MIN, LEVEL_MAX = 1, 9
# A peak is its pitch then one letter: its level (a = LEVEL_MIN), uppercase at an onset cue. The tokenizer splits
# digits and spaces into tokens of their own, so a letter for level and cue and no separator cost 3 tokens a peak.
LEVEL_LETTERS = "abcdefghi"
EMPTY_ANSWER = "none"
_FRAME_LINE = re.compile(r"^(\d+)\|((?:\d+[a-iA-I])+)$")
_PEAK = re.compile(r"(\d+)([a-iA-I])")
_NOTE_LINE = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s*$")
_THINK_END = "</think>"

# What the input paragraph of the prompt says, by features version.
INPUTS = {
    FORMAT_VERSION: "The input is a constant-Q spectrogram reduced to its strongest peaks: {fps} frames per second ({frame_ms} ms per frame), {n_frames} frames in total, numbered from 0. Each line is a frame number, `|`, then that frame's peaks written back to back. A peak is a MIDI pitch ({midi_min}-{midi_max}) followed by one letter for its loudness, from `a` (quiet) to `i` (loudest in the clip); an uppercase letter marks a sudden rise in energy at that pitch. For example, `12|48I60e64F` is frame 12 with pitch 48 at loudness i rising, 60 at e, and 64 at f rising. Frames with no peaks are left out. Peaks include overtones, reverb, effects and noise, not only the notes that were played.",
    NOTE_MODEL_VERSION: "The input is what a small audio transcription model (Basic Pitch) hears: {fps} frames per second ({frame_ms} ms per frame), {n_frames} frames in total, numbered from 0. Each line is a frame number, `|`, then the pitches the model hears in that frame, written back to back. A pitch is a MIDI number ({midi_min}-{midi_max}) followed by one letter for the model's confidence that it sounds, from `a` (low) to `i` (certain); an uppercase letter marks a likely note start at that pitch. For example, `12|48I60e64F` is frame 12 with pitch 48 at confidence i starting, 60 at e, and 64 at f starting. Frames with no pitches are left out. The model makes mistakes: it hears overtones, reverb and noise as notes, misses quiet notes, and marks starts that are not there.",
}
PROMPT_TEMPLATE = """Transcribe the music below into notes.

{input}

Answer with one note per line as `onset pitch offset`: the frame where the note starts, its MIDI pitch, and the frame where it ends (offset > onset, at most {n_frames}). Sort by onset, then pitch. Leave out notes that started before frame 0. Write nothing else. If no note starts in the clip, answer `{empty}`.

<frames>
{frames}
</frames>"""


@dataclass(frozen=True, slots=True)
class Peak:
    pitch: int  # MIDI number, MIDI_MIN..MIDI_MAX
    level: int  # LEVEL_MIN..LEVEL_MAX
    onset: bool  # sudden energy rise at this pitch in this frame


@dataclass(frozen=True, slots=True, order=True)
class Note:
    onset: int  # frame index, >= 0
    pitch: int  # MIDI number
    offset: int  # frame index, > onset


@dataclass(frozen=True, slots=True)
class ParsedNotes:
    notes: list[Note]
    n_lines: int  # non-blank answer lines
    n_bad_lines: int  # lines that did not parse or broke a rule
    ok: bool  # the answer is usable: at least one note, or exactly the empty answer


def _level_letter(p: Peak) -> str:
    letter = LEVEL_LETTERS[p.level - LEVEL_MIN]
    return letter.upper() if p.onset else letter


def _validate_peak(p: Peak) -> None:
    if not (MIDI_MIN <= p.pitch <= MIDI_MAX and LEVEL_MIN <= p.level <= LEVEL_MAX):
        raise ValueError(f"peak out of range: {p}")


def _validate_note(n: Note) -> None:
    if not (MIDI_MIN <= n.pitch <= MIDI_MAX and 0 <= n.onset < n.offset):
        raise ValueError(f"note out of range: {n}")


def build_prompt_fields(n_frames: int, features_version: str = FORMAT_VERSION) -> dict[str, str | int]:
    """The values a prompt template fills, its input paragraph (`input`) among them."""
    fields: dict[str, str | int] = {
        "fps": FPS,
        "frame_ms": 1000 // FPS,
        "n_frames": n_frames,
        "midi_min": MIDI_MIN,
        "midi_max": MIDI_MAX,
        "empty": EMPTY_ANSWER,
    }
    return fields | {"input": INPUTS[features_version].format(**fields)}


def build_prompt(frames_text: str, n_frames: int, features_version: str = FORMAT_VERSION) -> str:
    """The user message for one clip. The same text goes to the base model and the trained one."""
    return PROMPT_TEMPLATE.format(frames=frames_text, **build_prompt_fields(n_frames, features_version))


def build_messages(
    frames_text: str, n_frames: int, target: str | None = None, *, features_version: str = FORMAT_VERSION
) -> list[dict[str, str]]:
    """Chat messages for one clip; with `target`, the assistant turn an SFT row trains on."""
    messages = [{"role": "user", "content": build_prompt(frames_text, n_frames, features_version)}]
    if target is not None:
        messages.append({"role": "assistant", "content": target})
    return messages


def encode_frames(frames: Mapping[int, Iterable[Peak]]) -> str:
    """`{frame: peaks}` -> the `<frames>` body. Frames with no peaks are left out; peaks sorted by pitch."""
    lines = []
    for t in sorted(frames):
        peaks = sorted(frames[t], key=lambda p: p.pitch)
        if not peaks:
            continue
        for p in peaks:
            _validate_peak(p)
        cells = "".join(f"{p.pitch}{_level_letter(p)}" for p in peaks)
        lines.append(f"{t}|{cells}")
    return "\n".join(lines)


def decode_frames(text: str) -> dict[int, list[Peak]]:
    """Inverse of `encode_frames`. Raises ValueError on a malformed line: the input is ours, not the model's."""
    frames: dict[int, list[Peak]] = {}
    for line in text.strip().splitlines():
        m = _FRAME_LINE.match(line)
        if m is None:
            raise ValueError(f"malformed frame line: {line!r}")
        peaks = [
            Peak(int(p), LEVEL_LETTERS.index(letter.lower()) + LEVEL_MIN, letter.isupper())
            for p, letter in _PEAK.findall(m.group(2))
        ]
        for p in peaks:
            _validate_peak(p)
        frames[int(m.group(1))] = peaks
    return frames


def frames_from_prompt(prompt: str) -> dict[int, list[Peak]]:
    """The peaks inside a prompt built by `build_prompt`."""
    start, end = prompt.index("<frames>\n") + len("<frames>\n"), prompt.rindex("\n</frames>")
    return decode_frames(prompt[start:end])


def encode_notes(notes: Iterable[Note]) -> str:
    """Notes -> the answer text: sorted, exact duplicates dropped, `none` when empty."""
    unique = sorted(set(notes))
    for n in unique:
        _validate_note(n)
    if not unique:
        return EMPTY_ANSWER
    return "\n".join(f"{n.onset} {n.pitch} {n.offset}" for n in unique)


def decode_notes(text: str, n_frames: int | None = None) -> ParsedNotes:
    """Parse a model's answer leniently: skip blank lines, a reasoning block and code fences; count bad lines.

    A line is bad if it is not three integers, the pitch is outside MIDI_MIN..MIDI_MAX, offset <= onset, or
    (given `n_frames`) onset >= n_frames or offset > n_frames. Bad lines are dropped, never repaired.
    """
    if _THINK_END in text:
        text = text.rsplit(_THINK_END, 1)[1]
    lines = [ln for ln in text.strip().splitlines() if ln.strip() and not ln.strip().startswith("```")]
    if len(lines) == 1 and lines[0].strip().lower() == EMPTY_ANSWER:
        return ParsedNotes([], 1, 0, True)
    notes, bad = set(), 0
    for line in lines:
        m = _NOTE_LINE.match(line)
        if m is None:
            bad += 1
            continue
        onset, pitch, offset = map(int, m.groups())
        in_range = MIDI_MIN <= pitch <= MIDI_MAX and offset > onset
        if n_frames is not None:
            in_range = in_range and onset < n_frames and offset <= n_frames
        if not in_range:
            bad += 1
            continue
        notes.add(Note(onset, pitch, offset))
    return ParsedNotes(sorted(notes), len(lines), bad, bool(notes))


def notes_from_seconds(events: Iterable[tuple[float, float, int]], window_start_s: float, n_frames: int) -> list[Note]:
    """Absolute `(onset_s, offset_s, midi_pitch)` events -> the target notes of one window.

    Keeps notes whose onset falls inside the window and whose pitch is in range; offsets are clipped to the
    window and kept at least one frame after the onset. Notes that started before the window are left out.
    """
    out = set()
    for onset_s, offset_s, pitch in events:
        if not MIDI_MIN <= pitch <= MIDI_MAX:
            continue
        onset = round((onset_s - window_start_s) * FPS)
        if onset < 0 or onset >= n_frames:
            continue
        offset = min(n_frames, max(onset + 1, round((offset_s - window_start_s) * FPS)))
        out.add(Note(onset, int(pitch), offset))
    # Two events of one pitch that start in one frame are one note: keep the longer.
    longest: dict[tuple[int, int], Note] = {}
    for n in out:
        key = (n.onset, n.pitch)
        if key not in longest or n.offset > longest[key].offset:
            longest[key] = n
    return sorted(longest.values())
