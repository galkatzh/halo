"""The overlap check: low-content windows of unrelated pieces pass, re-rendered or re-cut passages are caught."""

import numpy as np
import pytest
from mtx.data import overlap
from mtx.data.audio import SAMPLE_RATE, encode_flac, quantize_pcm16
from mtx.data.effects import apply_chain, sample_chain
from mtx.data.rooms import RoomBank
from mtx.data.sources.base import NoteEvent, Track
from mtx.data.sources.procedural import build_procedural_tracks
from mtx.data.synth.mixdown import PREROLL_S, render_window

WINDOW_S = 5.0
ROOMS = RoomBank.from_irs([np.array([1.0, 0.0, 0.4, 0.0, 0.1])], [{"id": "test-ir", "license": "CC0-1.0"}])


def _note(onset_s: float, pitch: int) -> dict:
    return {
        "onset_s": onset_s,
        "offset_s": onset_s + 0.4,
        "pitch": pitch,
        "velocity": 80,
        "program": 0,
        "is_drum": False,
    }


def _row(source: str, piece_id: str, split: str, notes: list[dict], audio: bytes) -> dict:
    return {
        "clip_id": f"{source}:{piece_id}:0:0",
        "source": source,
        "piece_id": piece_id,
        "split": split,
        "audio_flac": audio,
        "notes": notes,
    }


def _render_row(
    piece_id: str, split: str, start_s: float, renderer: str, tier: str, seed: int, transpose: int = 0
) -> dict:
    """A clip of a procedural piece rendered by one numpy instrument family through an effects chain of `tier`."""
    tracks = [
        Track(
            t.program,
            t.is_drum,
            tuple(NoteEvent(n.onset_s, n.offset_s, n.pitch + transpose, 90, 0, False) for n in t.notes),
        )
        for t in build_procedural_tracks(piece_id)
        if not t.is_drum
    ]
    rng = np.random.default_rng(seed)
    audio, _ = render_window(tracks, start_s, WINDOW_S, SAMPLE_RATE, rng, {renderer: 1.0}, {"drumkit": 1.0}, None)
    lead = int(PREROLL_S * SAMPLE_RATE)
    audio = apply_chain(audio, SAMPLE_RATE, sample_chain(tier, rng, ROOMS), ROOMS, lead)
    pcm = quantize_pcm16(audio[lead : lead + int(WINDOW_S * SAMPLE_RATE)])
    notes = [
        _note(n.onset_s - start_s, n.pitch)
        for t in tracks
        for n in t.notes
        if n.onset_s < start_s + WINDOW_S and n.offset_s > start_s
    ]
    return _row("synth-procedural", piece_id, split, notes, encode_flac(pcm))


def _gating_pairs(report: dict) -> dict:
    return {k: v["pairs"] for k, v in report["kinds"].items() if v["gating"] and v["pairs"]}


def test_one_octave_dyad_in_unrelated_pieces_does_not_gate():
    # dev-v1's false positive: a Beethoven and a Rachmaninoff window whose only in-window onsets are one octave dyad.
    beethoven = [_note(-1.2, 34), _note(-0.5, 58), _note(3.49, 47), _note(3.49, 59)]
    rachmaninoff = [_note(-0.96, 38), _note(2.23, 26), _note(2.25, 38)]
    prints = [
        overlap.build_fingerprint(_row("synth-maestro-midi", "beethoven", "train", beethoven, b"a")),
        overlap.build_fingerprint(_row("maestro", "rachmaninoff", "val", rachmaninoff, b"b")),
    ]
    assert prints[0].notes == prints[1].notes and not prints[0].has_content
    report = overlap.build_report(prints, threshold=0.5)
    assert report["clean"]
    assert report["kinds"]["notes-low-content"] == {
        **report["kinds"]["notes-low-content"],
        "gating": False,
        "pairs": {"train/val": 1},
    }
    assert report["too_short_to_fingerprint"] == {"train": 1, "val": 1}


@pytest.mark.parametrize("transpose", [0, 3])
def test_a_rerendered_passage_is_caught(transpose):
    train = _render_row("proc-00000002", "train", 1.0, "fm", "heavy", seed=1, transpose=transpose)
    test = _render_row("proc-00000002", "test", 1.0, "plucked", "light", seed=2)
    assert train["audio_flac"] != test["audio_flac"]
    prints = [overlap.build_fingerprint(r) for r in (train, test)]
    assert prints[0].has_content
    report = overlap.build_report(prints, threshold=0.5)
    assert not report["clean"]
    assert _gating_pairs(report) == {"notes": {"test/train": 1}, "note-ngrams": {"test/train": 1}}


def test_a_passage_cut_elsewhere_is_caught_by_ngrams():
    train = _render_row("proc-00000002", "train", 1.0, "additive", "clean", seed=1)
    val = _render_row("proc-00000002", "val", 1.8, "wavetable", "light", seed=2)
    report = overlap.build_report([overlap.build_fingerprint(r) for r in (train, val)], threshold=0.5)
    assert not report["clean"]
    assert _gating_pairs(report) == {"note-ngrams": {"train/val": 1}}


def test_unrelated_pieces_and_pairs_within_a_split_pass():
    rows = [
        _render_row("proc-00000002", "train", 1.0, "fm", "clean", seed=1),
        _render_row("proc-00000002", "train", 1.0, "plucked", "clean", seed=2),
        _render_row("proc-00000007", "test", 1.0, "fm", "clean", seed=1),
        _render_row("proc-00000008", "val", 1.0, "fm", "clean", seed=1),
    ]
    report = overlap.build_report([overlap.build_fingerprint(r) for r in rows], threshold=0.5)
    assert report["clean"] and not _gating_pairs(report)


def test_the_same_audio_in_two_splits_is_caught():
    notes = [_note(0.1 * i, 60 + i % 5) for i in range(3)]
    rows = [_row("guitarset", "a", "train", notes, b"same"), _row("guitarset", "b", "test", notes[:1], b"same")]
    report = overlap.build_report([overlap.build_fingerprint(r) for r in rows], threshold=0.5)
    assert _gating_pairs(report) == {"audio": {"test/train": 1}}
