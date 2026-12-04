"""Bach chorales from music21's corpus: pickups, keys from signature and final bass, fermatas, refusals."""

from fractions import Fraction

import pytest

pytest.importorskip("music21")

from mtx.sheet.corpora import UnusableScoreError, find_bach_chorale_paths, load_bach_chorale  # noqa: E402
from mtx.sheet.score import Key, Meter, decode_score, encode_score  # noqa: E402


@pytest.fixture(scope="module")
def paths():
    return {p.stem: p for p in find_bach_chorale_paths()}


def test_a_pickup_sits_late_in_bar_one_and_fermatas_end_phrases(paths):
    chorale = load_bach_chorale(paths["bwv66.6"])
    piece = chorale.piece
    assert (piece.key, piece.meter) == (Key("F#", "minor"), Meter(4, 4))
    soprano = piece.parts[0]
    assert soprano.name == "soprano"
    first = soprano.notes[0]
    assert (first.bar, first.pos, first.spelling) == (1, Fraction(3), "C#5")
    assert piece.phrase_ends_q[0] == 7 and piece.phrase_ends_q[-1] == piece.end_q
    parsed = decode_score(encode_score(piece.score))
    assert parsed.ok and parsed.score == piece.score


def test_a_minor_key_in_dorian_notation_reads_as_minor(paths):
    # Written with two flats, ending on C: C minor one flat short.
    assert load_bach_chorale(paths["bwv102.7"]).piece.key == Key("C", "minor")


@pytest.mark.parametrize("stem", ["bwv121.6", "bwv127.5"])
def test_an_ending_off_the_signature_tonics_is_refused(paths, stem):
    # bwv121.6 ends on a Phrygian cadence; bwv127.5 ends on C under one flat, which a half cadence in F also does.
    with pytest.raises(UnusableScoreError, match="modal ending"):
        load_bach_chorale(paths[stem])


def test_chorales_of_one_tune_share_a_group(paths):
    # BWV 84.5 and 93.7 both harmonize "Wer nur den lieben Gott laesst walten"; BWV 66.6 is another tune.
    wer_nur = [load_bach_chorale(paths[stem]) for stem in ("bwv84.5", "bwv93.7")]
    assert wer_nur[0].group == wer_nur[1].group
    assert load_bach_chorale(paths["bwv66.6"]).group != wer_nur[0].group
