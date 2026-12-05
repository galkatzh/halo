"""The chord task: from the notes the note model wrote for a passage to its key and chords, as a lead sheet gives
them. Chords are Harte labels (`Eb:maj`, `G:7`, `N` for none) over frame spans. `score_chords` grades an answer as
MIREX chord estimation does (duration-weighted recall of root, major/minor and sevenths, mir_eval's rules) in the
standard library, as the eval images run it; `build_template_chords` is the classic baseline on the same notes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from mtx.fmt import FPS, Note
from mtx.sheet.metrics import score_key
from mtx.sheet.passages import PASSAGE_FRAMES
from mtx.sheet.quantize import estimate_key
from mtx.sheet.score import Key, spell_pitch
from mtx.sheet.tempo_map import resolve_time_s
from mtx.sheet.two_pass import KEY_PREFIX, NoteLayout, describe_notes_input, encode_input_notes

if TYPE_CHECKING:
    from mtx.sheet.compose import HarmonySpan  # the composer pulls in data-building code the eval images lack

NO_CHORD = "N"
# Harte quality -> its tones in semitones above the root. A chord this table does not hold is out of the task's range.
QUALITY_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7),
    "min": (0, 3, 7),
    "dim": (0, 3, 6),
    "aug": (0, 4, 8),
    "7": (0, 4, 7, 10),
    "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10),
    "hdim7": (0, 3, 6, 10),
    "dim7": (0, 3, 6, 9),
}
_BY_INTERVALS = {frozenset(v): k for k, v in QUALITY_INTERVALS.items()}
SEVENTHS_GAMUT = ("maj", "min", "maj7", "7", "min7")  # the qualities mir_eval's sevenths rule grades
CHORD_REWARD_WEIGHTS = {"chord_majmin": 0.4, "chord_sevenths": 0.3, "chord_root": 0.2, "key_score": 0.1}
TEMPLATE_QUALITIES = ("maj", "min", "7", "dim")  # what the baseline matches: the generator's chords
TEMPLATE_SWITCH_PENALTY = 4.0  # baseline's cost of a chord change, in frames of perfect match; tuned on val
TEMPLATE_BASS_BONUS = 0.15  # baseline's extra match for a chord whose root is the lowest note sounding; tuned on val
_ROOT_PCS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_LABEL = re.compile(r"^([A-G])([#b]*):([A-Za-z0-9]+)$")
_SEGMENT_LINE = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\S+)\s*$")
_KEY_LINE = re.compile(r"^key\s+([A-G](?:b|#)?)\s+(major|minor)$")
_THINK_END = "</think>"
CHORD_PROMPT_TEMPLATE = """Write the chords of the passage below, as a lead sheet gives them.

{notes_input}

Answer with the key, then the chords. The first line is `key <tonic> <major or minor>` (e.g. `key Eb major`). Then one line per chord, in time order, as `<start frame> <end frame> <chord>`, from frame 0 to frame {n_frames}, each chord starting where the one before it ends. A chord is its root, a colon and its quality: {qualities}; e.g. `Bb:maj`, `F#:min`, `G:7`. Write `{no_chord}` where no chord sounds. Spell roots as the key does. Write nothing else.

<notes>
{notes}
</notes>"""

Segment = tuple[int, int, str]  # start frame, end frame, label


@dataclass(frozen=True, slots=True)
class ParsedChords:
    key: Key | None
    segments: list[Segment]
    n_lines: int
    n_bad_lines: int  # lines that are neither the key nor a chord span inside the passage
    ok: bool  # a key and at least one chord span


def name_chord(tones: Sequence[int], key: Key) -> str:
    """The Harte label of pitch classes `tones` (root first), the root spelled as `key` spells it."""
    root = tones[0]
    quality = _BY_INTERVALS.get(frozenset((t - root) % 12 for t in tones))
    if quality is None:
        raise ValueError(f"no Harte quality holds the tones {tones}")
    return f"{spell_pitch(60 + root, key).rstrip('0123456789')}:{quality}"


def build_chord_segments(
    harmony: Iterable[HarmonySpan], key: Key, quarter_times_s: tuple[float, ...], start_s: float
) -> list[Segment]:
    """The chord spans of a performed passage starting at `start_s`, in its frames; a chord held across spans of the
    progression is one span."""
    segments: list[Segment] = []
    for span in harmony:
        start = max(round((resolve_time_s(quarter_times_s, span.start_q) - start_s) * FPS), 0)
        end = min(round((resolve_time_s(quarter_times_s, span.end_q) - start_s) * FPS), PASSAGE_FRAMES)
        if start >= end:
            continue
        label = name_chord(span.tones, key)
        if segments and segments[-1][2] == label and segments[-1][1] == start:
            segments[-1] = (segments[-1][0], end, label)
        else:
            segments.append((start, end, label))
    return segments


def build_annotated_segments(spans: Iterable[tuple[float, float, str]], start_s: float) -> list[Segment]:
    """Chord spans annotated in seconds of a recording, `(time, duration, label)`, as the passage from `start_s`'s."""
    out: list[Segment] = []
    for time, duration, label in spans:
        start = max(round((time - start_s) * FPS), 0)
        end = min(round((time + duration - start_s) * FPS), PASSAGE_FRAMES)
        if start < end:
            out.append((start, end, label))
    return out


def encode_chord_answer(key: Key, segments: Iterable[Segment]) -> str:
    return "\n".join([f"{KEY_PREFIX} {key}"] + [f"{a} {b} {label}" for a, b, label in segments])


def _parse_label(label: str) -> tuple[int, frozenset[int]] | None:
    """(root pitch class, tones above it) of a Harte label this task writes; (-1, {}) for no chord."""
    if label == NO_CHORD:
        return -1, frozenset()
    m = _LABEL.match(label)
    if m is None or m.group(3) not in QUALITY_INTERVALS:
        return None
    letter, accidentals, quality = m.groups()
    root = (_ROOT_PCS[letter] + accidentals.count("#") - accidentals.count("b")) % 12
    return root, frozenset(QUALITY_INTERVALS[quality])


def decode_chord_answer(text: str, n_frames: int = PASSAGE_FRAMES) -> ParsedChords:
    """Parse an answer leniently: a key line, then chord spans; bad lines are counted and dropped. Spans are sorted,
    and one overlapping the next is cut where the next starts."""
    if _THINK_END in text:
        text = text.rsplit(_THINK_END, 1)[1]
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip() and not ln.strip().startswith("```")]
    key, segments, bad = None, [], 0
    for line in lines:
        if (m := _KEY_LINE.match(line)) and key is None:
            key = Key(m.group(1), m.group(2))
            continue
        m = _SEGMENT_LINE.match(line)
        if m is None or _parse_label(m.group(3)) is None:
            bad += 1
            continue
        start, end = int(m.group(1)), int(m.group(2))
        if not 0 <= start < end <= n_frames:
            bad += 1
            continue
        segments.append((start, end, m.group(3)))
    segments.sort()
    cut = [
        (a, min(b, segments[i + 1][0]) if i + 1 < len(segments) else b, lab) for i, (a, b, lab) in enumerate(segments)
    ]
    cut = [s for s in cut if s[0] < s[1]]
    return ParsedChords(key, cut, len(lines), bad, key is not None and bool(cut))


def _label_at(segments: Sequence[Segment], n_frames: int) -> list[str]:
    labels = [NO_CHORD] * n_frames
    for a, b, label in segments:
        labels[a:b] = [label] * (b - a)
    return labels


def _compare(ref: str, est: str, rule: str) -> float | None:
    """mir_eval's comparison of one reference and one estimated label under `rule`; None when the reference is out
    of the rule's gamut (it does not count). An estimate this task cannot parse is wrong."""
    r = _parse_label(ref)
    if r is None:
        return None
    e = _parse_label(est) or (-2, frozenset())
    if rule == "root":
        return float(r[0] == e[0])
    if rule == "majmin":
        triads = (frozenset(QUALITY_INTERVALS["maj"]), frozenset(QUALITY_INTERVALS["min"]))
        ref_triad = frozenset(t for t in r[1] if t < 8)
        if r[0] >= 0 and ref_triad not in triads:
            return None
        return float(r[0] == e[0] and ref_triad == frozenset(t for t in e[1] if t < 8))
    gamut = {frozenset(QUALITY_INTERVALS[q]) for q in SEVENTHS_GAMUT}
    if r[0] >= 0 and r[1] not in gamut:
        return None
    return float(r[0] == e[0] and r[1] == e[1])


def score_chords(ref: Sequence[Segment], est: Sequence[Segment], n_frames: int = PASSAGE_FRAMES) -> dict[str, float]:
    """Duration-weighted chord recall of `est` against `ref` over the passage, by root, major/minor and sevenths
    (frames no span covers hold no chord); a rule no reference frame falls under scores 0, as mir_eval's does."""
    ref_labels, est_labels = _label_at(ref, n_frames), _label_at(est, n_frames)
    out = {}
    for rule in ("root", "majmin", "sevenths"):
        scores = [_compare(r, e, rule) for r, e in zip(ref_labels, est_labels, strict=True)]
        counted = [s for s in scores if s is not None]
        out[f"chord_{rule}"] = sum(counted) / len(counted) if counted else 0.0
    return out


def score_chord_answer(ref_key: Key, ref: Sequence[Segment], answer_text: str) -> dict[str, float]:
    """An answer's grades: its chords against `ref`, its key against `ref_key` (MIREX), and whether it parsed."""
    parsed = decode_chord_answer(answer_text)
    return score_chords(ref, parsed.segments) | {
        "key_score": score_key(ref_key, parsed.key) if parsed.key else 0.0,
        "parse_ok": float(parsed.ok),
        "n_chords": float(len(parsed.segments)),
        "n_lines": parsed.n_lines,
        "n_bad_lines": parsed.n_bad_lines,
    }


def chord_reward(scores: dict[str, float]) -> float:
    return sum(w * scores[k] for k, w in CHORD_REWARD_WEIGHTS.items())


def build_template_chords(
    notes: Sequence[Note],
    n_frames: int = PASSAGE_FRAMES,
    switch_penalty: float = TEMPLATE_SWITCH_PENALTY,
    bass_bonus: float = TEMPLATE_BASS_BONUS,
) -> tuple[Key, list[Segment]]:
    """The classic baseline: the notes' key by profile correlation, and their chords by matching each frame's pitch
    classes (and lowest note) to chord templates, smoothed by a Viterbi path that pays for every change."""
    key = estimate_key([(n.onset / FPS, n.offset / FPS, n.pitch) for n in notes])
    chroma = np.zeros((n_frames, 12))
    bass = np.full(n_frames, -1)
    lowest = np.full(n_frames, 1000)
    for n in notes:
        span = slice(n.onset, min(n.offset, n_frames))
        chroma[span, n.pitch % 12] += 1.0
        lower = lowest[span] > n.pitch
        lowest[span] = np.where(lower, n.pitch, lowest[span])
        bass[span] = np.where(lower, n.pitch % 12, bass[span])
    labels, templates, roots = [NO_CHORD], [np.zeros(12)], [-1]
    for quality in TEMPLATE_QUALITIES:
        for root in range(12):
            t = np.zeros(12)
            t[[(root + i) % 12 for i in QUALITY_INTERVALS[quality]]] = 1.0
            labels.append(name_chord([(root + i) % 12 for i in QUALITY_INTERVALS[quality]], key))
            templates.append(t / np.linalg.norm(t))
            roots.append(root)
    norms = np.linalg.norm(chroma, axis=1, keepdims=True)
    sim = np.where(norms > 0, chroma / np.maximum(norms, 1e-9), 0.0) @ np.array(templates).T
    # A silent frame is evidence of nothing, so the path holds the chord through it: a lead sheet's chord lasts until
    # the next one, while a strum decays. Only a passage that is silent throughout reads as no chord.
    sim[:, 0] = 0.0 if norms.any() else 1.0
    sim[:, 1:] += bass_bonus * (bass[:, None] == np.array(roots[1:])[None, :])
    # Viterbi: best total match, minus `switch_penalty` (scaled to a frame's match) per change.
    score, back = sim[0].copy(), np.zeros((n_frames, len(labels)), dtype=int)
    for t in range(1, n_frames):
        stay, best = score, int(np.argmax(score))
        switch = score[best] - switch_penalty
        # A tie (silence gives every chord the same score) switches, so a change falls on the next chord's notes.
        back[t] = np.where(stay > switch, np.arange(len(labels)), best)
        score = np.maximum(stay, switch) + sim[t]
    path = [int(np.argmax(score))]
    for t in range(n_frames - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    path.reverse()
    segments: list[Segment] = []
    for t, i in enumerate(path):
        if segments and segments[-1][2] == labels[i]:
            segments[-1] = (segments[-1][0], t + 1, labels[i])
        else:
            segments.append((t, t + 1, labels[i]))
    return key, segments


def build_chord_prompt(notes: Iterable[Note], n_frames: int = PASSAGE_FRAMES, layout: NoteLayout = "numbers") -> str:
    """The user message asking for the key and chords of a passage of `n_frames` frames from its transcribed notes,
    written in `layout`."""
    return CHORD_PROMPT_TEMPLATE.format(
        notes_input=describe_notes_input(n_frames, layout),
        n_frames=n_frames,
        qualities=", ".join(f"`{q}`" for q in QUALITY_INTERVALS),
        no_chord=NO_CHORD,
        notes=encode_input_notes(notes, layout),
    )


def build_chord_messages(
    notes: Iterable[Note],
    n_frames: int = PASSAGE_FRAMES,
    target: str | None = None,
    layout: NoteLayout = "numbers",
) -> list[dict[str, str]]:
    """Chat messages for the chords of one passage; with `target`, the assistant turn an SFT row trains on."""
    messages = [{"role": "user", "content": build_chord_prompt(notes, n_frames, layout)}]
    if target is not None:
        messages.append({"role": "assistant", "content": target})
    return messages
