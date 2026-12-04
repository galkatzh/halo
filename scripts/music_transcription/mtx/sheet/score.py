"""The score a model writes for a passage: key, meter, tempo and spelled notes placed in bars, as text.

Times are in quarter notes (a 6/8 bar holds 3), so a position or duration never depends on the meter's beat.
Pitch spelling follows the key, so the same MIDI pitch reads F# in D major and Gb in Db major.
Standard library only: the eval and the reward read it inside the serving image.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal, get_args

Mode = Literal["major", "minor"]
MODES: tuple[Mode, ...] = get_args(Mode)
LETTERS = "CDEFGAB"
LETTER_PCS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
ACCIDENTALS = {"bb": -2, "b": -1, "": 0, "#": 1, "##": 2}
_ACCIDENTAL_TEXT = {v: k for k, v in ACCIDENTALS.items()}
SHARP_ORDER = "FCGDAEB"  # the letters a key signature sharpens, in order; flats go the other way
MAX_FIFTHS = 7  # a key signature holds at most seven sharps or flats
# Scale degree (0 = tonic) each semitone above the tonic is written on: b2, b3/#3, #4, b6/#6, b7/#7 as the
# common chromatic degrees, so major and minor share it and the key signature fixes the accidentals.
SEMITONE_DEGREES = (0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6, 6)
METER_DENOMINATORS = (2, 4, 8)
TEMPO_RANGE = (20, 400)  # quarter notes per minute a score may state
EMPTY_SCORE_NOTES = "none"
_SPELLING = re.compile(r"^([A-G])(bb|b|##|#|)(\d)$")
_FRACTION = r"\d+(?:/\d+)?"
_KEY_LINE = re.compile(r"^key\s+([A-G](?:b|#)?)\s+(major|minor)$")
_METER_LINE = re.compile(r"^meter\s+(\d+)/(\d+)$")
_TEMPO_LINE = re.compile(r"^tempo\s+(\d+)$")
_ONSET_LINE = re.compile(rf"^(\d+)\s+({_FRACTION})\s+(.+)$")
_NOTE_TOKEN = re.compile(rf"^([A-G](?:bb|b|##|#)?\d):({_FRACTION})$")
_THINK_END = "</think>"


@dataclass(frozen=True, slots=True)
class Key:
    tonic: str  # letter plus at most one accidental: "C", "F#", "Bb"
    mode: Mode

    def __str__(self) -> str:
        return f"{self.tonic} {self.mode}"


@dataclass(frozen=True, slots=True)
class Meter:
    numerator: int
    denominator: int  # one of METER_DENOMINATORS

    @property
    def bar_quarters(self) -> Fraction:
        return Fraction(4 * self.numerator, self.denominator)

    @property
    def beat_quarters(self) -> Fraction:
        """One beat in quarters: a dotted quarter in compound meters (6/8, 9/8, 12/8)."""
        compound = self.denominator == 8 and self.numerator % 3 == 0 and self.numerator > 3
        return Fraction(3, 2) if compound else Fraction(4, self.denominator)

    def __str__(self) -> str:
        return f"{self.numerator}/{self.denominator}"


@dataclass(frozen=True, slots=True, order=True)
class ScoreNote:
    bar: int  # 1-based
    pos: Fraction  # onset in quarter notes from the start of the bar, 0 <= pos < bar length
    pitch: int  # MIDI number, consistent with `spelling`
    spelling: str  # letter, accidental, octave: "F#4", "Bb3", "C4" (middle C)
    duration: Fraction  # quarter notes, > 0; may run past the bar line


@dataclass(frozen=True, slots=True)
class Score:
    key: Key
    meter: Meter
    tempo_qpm: int  # quarter notes per minute
    notes: tuple[ScoreNote, ...]  # sorted


@dataclass(frozen=True, slots=True)
class ParsedScore:
    score: Score | None  # None when a header line is missing
    n_lines: int  # non-blank answer lines
    n_bad_lines: int  # lines that did not parse or broke a rule; dropped, never repaired
    ok: bool  # the answer is usable: every header and at least one note, or the empty answer


def spelling_to_midi(spelling: str) -> int:
    """`"F#4"` -> 66, with C4 = 60; raises ValueError on a malformed name."""
    m = _SPELLING.match(spelling)
    if m is None:
        raise ValueError(f"malformed pitch spelling {spelling!r}")
    letter, accidental, octave = m.groups()
    return 12 * (int(octave) + 1) + LETTER_PCS[letter] + ACCIDENTALS[accidental]


def key_fifths(key: Key) -> int:
    """Sharps (positive) or flats (negative) of the key's signature: D major 2, F minor -4."""
    letter, alter = key.tonic[0], ACCIDENTALS[key.tonic[1:]]
    fifths = SHARP_ORDER.index(letter) - 1 + 7 * alter
    return fifths - 3 if key.mode == "minor" else fifths


def key_from_fifths(fifths: int, mode: Mode) -> Key:
    """The key whose signature holds `fifths` sharps (negative: flats): (2, major) -> D major, (-4, minor) -> F minor."""
    if abs(fifths) > MAX_FIFTHS:
        raise ValueError(f"a key signature holds at most {MAX_FIFTHS} sharps or flats, not {fifths}")
    step = fifths + (3 if mode == "minor" else 0) + 1  # place of the tonic on the line of fifths from F
    return Key(SHARP_ORDER[step % 7] + _ACCIDENTAL_TEXT[step // 7], mode)


def tonic_pc(key: Key) -> int:
    return (LETTER_PCS[key.tonic[0]] + ACCIDENTALS[key.tonic[1:]]) % 12


def spell_pitch(pitch: int, key: Key) -> str:
    """The name of MIDI `pitch` in `key`, written on the scale degree `SEMITONE_DEGREES` gives its distance above the
    tonic: D major's 66 is F#4, Db major's is Gb4, A minor's 68 is G#4."""
    degree = SEMITONE_DEGREES[(pitch - tonic_pc(key)) % 12]
    letter = LETTERS[(LETTERS.index(key.tonic[0]) + degree) % 7]
    alter = (pitch - LETTER_PCS[letter] + 6) % 12 - 6
    octave = (pitch - LETTER_PCS[letter] - alter) // 12 - 1
    return f"{letter}{_ACCIDENTAL_TEXT[alter]}{octave}"


def quarter_onset(note: ScoreNote, meter: Meter) -> Fraction:
    """The note's onset in quarter notes from the start of bar 1."""
    return (note.bar - 1) * meter.bar_quarters + note.pos


def place_note(onset_q: Fraction, duration: Fraction, pitch: int, key: Key, meter: Meter) -> ScoreNote:
    """A note starting `onset_q` quarters after the start of bar 1, put in its bar and spelled in `key`."""
    bar, pos = divmod(onset_q, meter.bar_quarters)
    return ScoreNote(int(bar) + 1, pos, pitch, spell_pitch(pitch, key), duration)


def _format_fraction(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def encode_score(score: Score) -> str:
    """A score -> the answer text: three header lines, then one line per onset holding its notes by pitch."""
    lines = [f"key {score.key}", f"meter {score.meter}", f"tempo {score.tempo_qpm}"]
    by_onset: dict[tuple[int, Fraction], list[ScoreNote]] = {}
    for n in sorted(set(score.notes)):
        _validate_note(n, score.meter)
        by_onset.setdefault((n.bar, n.pos), []).append(n)
    for (bar, pos), notes in sorted(by_onset.items()):
        cells = " ".join(f"{n.spelling}:{_format_fraction(n.duration)}" for n in sorted(notes, key=lambda n: n.pitch))
        lines.append(f"{bar} {_format_fraction(pos)} {cells}")
    if len(lines) == 3:
        lines.append(EMPTY_SCORE_NOTES)
    return "\n".join(lines)


def _validate_note(n: ScoreNote, meter: Meter) -> None:
    if n.bar < 1 or not 0 <= n.pos < meter.bar_quarters or n.duration <= 0 or spelling_to_midi(n.spelling) != n.pitch:
        raise ValueError(f"note out of range for {meter}: {n}")


def _parse_header(line: str) -> Key | Meter | int | None:
    if m := _KEY_LINE.match(line):
        key = Key(m.group(1), m.group(2))
        return key if abs(key_fifths(key)) <= MAX_FIFTHS else None
    if m := _METER_LINE.match(line):
        num, den = int(m.group(1)), int(m.group(2))
        return Meter(num, den) if num >= 1 and den in METER_DENOMINATORS else None
    if m := _TEMPO_LINE.match(line):
        qpm = int(m.group(1))
        return qpm if TEMPO_RANGE[0] <= qpm <= TEMPO_RANGE[1] else None
    return None


def _parse_onset_line(line: str, meter: Meter | None) -> list[ScoreNote] | None:
    m = _ONSET_LINE.match(line)
    if m is None:
        return None
    bar, pos = int(m.group(1)), Fraction(m.group(2))
    if bar < 1 or (meter is not None and pos >= meter.bar_quarters):
        return None
    notes = []
    for token in m.group(3).split():
        t = _NOTE_TOKEN.match(token)
        if t is None:
            return None
        duration = Fraction(t.group(2))
        if duration <= 0:
            return None
        notes.append(ScoreNote(bar, pos, spelling_to_midi(t.group(1)), t.group(1), duration))
    return notes


def decode_score(text: str) -> ParsedScore:
    """Parse a model's answer leniently: skip blank lines, a reasoning block and code fences; count bad lines.

    A header line repeated with another value is bad; an onset line is bad as a whole if any of its notes is.
    """
    if _THINK_END in text:
        text = text.rsplit(_THINK_END, 1)[1]
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip() and not ln.strip().startswith("```")]
    headers: dict[type, Key | Meter | int] = {}
    onset_lines: list[str] = []
    bad = 0
    empty = False
    for line in lines:
        header = _parse_header(line)
        if header is not None:
            if type(header) in headers and headers[type(header)] != header:
                bad += 1
            else:
                headers.setdefault(type(header), header)
        elif line.lower() == EMPTY_SCORE_NOTES:
            empty = True
        elif line.split(maxsplit=1)[0] in ("key", "meter", "tempo"):
            bad += 1
        else:
            onset_lines.append(line)
    meter = headers.get(Meter)
    notes: set[ScoreNote] = set()
    for line in onset_lines:
        parsed = _parse_onset_line(line, meter)
        if parsed is None:
            bad += 1
        else:
            notes.update(parsed)
    if not {Key, Meter, int} <= set(headers):
        return ParsedScore(None, len(lines), bad, False)
    score = Score(headers[Key], headers[Meter], headers[int], tuple(sorted(notes)))
    return ParsedScore(score, len(lines), bad, bool(notes) or (empty and not onset_lines))


def build_score(key: Key, meter: Meter, tempo_qpm: int, notes: Iterable[ScoreNote]) -> Score:
    """A score with its notes sorted and exact duplicates dropped; raises ValueError on a note out of range."""
    unique = sorted(set(notes))
    for n in unique:
        _validate_note(n, meter)
    return Score(key, meter, tempo_qpm, tuple(unique))
