"""Real scores as composed pieces: the four-part Bach chorales of music21's corpus.

A chorale keeps its notes, meter, pickup and fermatas (as phrase ends); its key comes from its signature and the
final bass note, and its tempo and instruments are drawn from its id. Chorales with a key or meter change, a modal
ending or notes off the twelfth-of-a-quarter grid are left out.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

from music21 import converter, corpus, expressions, key, meter, stream

from mtx.data.seeding import build_rng, resolve_seed
from mtx.fmt import MIDI_MAX, MIDI_MIN
from mtx.sheet.compose import GRID, ComposedPiece, Part, resolve_part_collisions
from mtx.sheet.score import MAX_FIFTHS, METER_DENOMINATORS, Meter, key_from_fifths, place_note

logger = logging.getLogger(__name__)

BACH_CHORALES_LICENSE = (
    "Compositions public domain (J. S. Bach). Encodings from the music21 corpus, distributed with music21 (BSD-3-Clause)"
    " by permission of their encoders (MusicXML after Margaret Greentree's jsbchorales.net)."
)
CHORALE_VOICES = ("soprano", "alto", "tenor", "bass")
# GM programs of the four voices, one ensemble drawn per chorale.
CHORALE_ENSEMBLES: tuple[tuple[int, int, int, int], ...] = (
    (19, 19, 19, 19),  # church organ
    (0, 0, 0, 0),  # piano
    (52, 52, 52, 52),  # choir
    (40, 40, 41, 42),  # string quartet
    (73, 68, 71, 70),  # flute, oboe, clarinet, bassoon
    (56, 60, 57, 58),  # trumpet, horn, trombone, tuba
)
# Quarter-note tempo range by the meter's denominator: a half-note beat moves twice as many quarters.
CHORALE_TEMPO_QPM = {2: (80, 120), 4: (56, 96), 8: (40, 66)}
FORMAT_PREFERENCE = (".mxl", ".xml", ".krn")
TUNE_INTERVALS = 12  # opening melodic intervals that identify a chorale tune


class UnusableScoreError(ValueError):
    """A score the loader cannot turn into one key, one meter and grid-aligned notes."""


@dataclass(frozen=True, slots=True)
class CorpusPiece:
    piece_id: str  # "bach-bwv66.6"
    group: str  # chorales harmonizing one tune share it, so a split keeps them together
    license: str
    piece: ComposedPiece


def _on_grid(x: Fraction) -> bool:
    return (x / GRID).denominator == 1


def _resolve_key(sharps: int, final_bass_pc: int) -> key.Key:
    """The key a chorale ends in: the signature's major or minor tonic, or a minor key in Dorian notation (one flat
    short, as Bach often wrote minor). A major key one sharp short is not read: it cannot be told from a half cadence."""
    major_pc = (7 * sharps) % 12
    readings = {
        major_pc: ("major", sharps),
        (major_pc + 9) % 12: ("minor", sharps),
        (major_pc + 2) % 12: ("minor", sharps - 1),
    }
    if final_bass_pc not in readings:
        raise UnusableScoreError("modal ending: the final bass note is no tonic of the signature")
    mode, fifths = readings[final_bass_pc]
    if abs(fifths) > MAX_FIFTHS:
        raise UnusableScoreError(f"a key of {fifths} fifths")
    return key_from_fifths(fifths, mode)


def _single(values: set, what: str):
    if len(values) != 1:
        raise UnusableScoreError(f"{len(values)} {what}")
    return next(iter(values))


def _tune_group(soprano: list[int]) -> str:
    """A transposition-free id of a melody's opening: its first intervals, repeated notes merged."""
    pitches = [p for i, p in enumerate(soprano) if i == 0 or p != soprano[i - 1]]
    intervals = tuple(b - a for a, b in pairwise(pitches))[:TUNE_INTERVALS]
    return f"tune-{resolve_seed('chorale-tune', intervals):016x}"


def load_bach_chorale(path: Path) -> CorpusPiece:
    """One chorale of the corpus as a piece; raises UnusableScoreError when it cannot be labelled exactly."""
    score = converter.parse(path)
    piece_id = f"bach-{path.stem}"
    parts = list(score.parts)
    if len(parts) != len(CHORALE_VOICES):
        raise UnusableScoreError(f"{len(parts)} parts")
    ratio = _single({ts.ratioString for ts in score.recurse().getElementsByClass(meter.TimeSignature)}, "meters")
    num, den = (int(x) for x in ratio.split("/"))
    if den not in METER_DENOMINATORS:
        raise UnusableScoreError(f"meter {ratio}")
    m = Meter(num, den)
    sharps = _single({ks.sharps for ks in score.recurse().getElementsByClass(key.KeySignature)}, "key signatures")
    first = parts[0].getElementsByClass(stream.Measure)[0]
    pickup_pad = Fraction(first.paddingLeft).limit_denominator(48)
    voices: list[list[tuple[Fraction, Fraction, int]]] = []
    phrase_ends: set[Fraction] = set()
    for index, part in enumerate(parts):
        events = []
        for n in part.stripTies().flatten().notes:
            onset = Fraction(n.offset).limit_denominator(48) + pickup_pad
            length = Fraction(n.quarterLength).limit_denominator(48)
            if length == 0:
                continue  # a grace note has no place in the bar
            if not (_on_grid(onset) and _on_grid(length)):
                raise UnusableScoreError("a note off the grid")
            events.extend((onset, length, p.midi) for p in n.pitches)
            if index == 0 and any(isinstance(e, expressions.Fermata) for e in n.expressions):
                phrase_ends.add(onset + length)
        if not events or any(not MIDI_MIN <= p <= MIDI_MAX for _, _, p in events):
            raise UnusableScoreError("an empty voice or a pitch off the piano")
        voices.append(sorted(events))
    k = _resolve_key(sharps, voices[-1][-1][2] % 12)
    rng = build_rng("bach-chorale", piece_id)
    lo, hi = CHORALE_TEMPO_QPM[den]
    ensemble = CHORALE_ENSEMBLES[int(rng.integers(len(CHORALE_ENSEMBLES)))]
    piece_parts = [
        Part(name, program, tuple(sorted({place_note(onset, length, p, k, m) for onset, length, p in events})))
        for name, program, events in zip(CHORALE_VOICES, ensemble, voices, strict=True)
    ]
    end = max(onset + length for events in voices for onset, length, _ in events)
    piece = ComposedPiece(
        k,
        m,
        int(rng.integers(lo, hi + 1)),
        resolve_part_collisions(piece_parts, m),
        tuple(sorted(phrase_ends | {end})),
    )
    return CorpusPiece(piece_id, _tune_group([p for _, _, p in voices[0]]), BACH_CHORALES_LICENSE, piece)


def find_bach_chorale_paths() -> list[Path]:
    """One file per chorale of music21's Bach corpus, preferring MusicXML, sorted by name."""
    by_stem: dict[str, Path] = {}
    for path in sorted(Path(p) for p in corpus.getComposer("bach")):
        if path.suffix not in FORMAT_PREFERENCE or not path.stem.startswith("bwv"):
            continue
        held = by_stem.get(path.stem)
        if held is None or FORMAT_PREFERENCE.index(path.suffix) < FORMAT_PREFERENCE.index(held.suffix):
            by_stem[path.stem] = path
    return [by_stem[s] for s in sorted(by_stem)]


def load_bach_chorales() -> list[CorpusPiece]:
    """Every chorale that labels exactly; logs how many were left out and why."""
    pieces, skipped = [], Counter()
    for path in find_bach_chorale_paths():
        try:
            pieces.append(load_bach_chorale(path))
        except UnusableScoreError as e:
            skipped[str(e).split(":")[0]] += 1
    logger.info("bach chorales: %d usable, %d left out %s", len(pieces), sum(skipped.values()), dict(skipped))
    return pieces
