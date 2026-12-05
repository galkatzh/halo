"""Whole recordings as eval windows: only performances no excluded build holds, every 5 s window from the start with
a clip's target notes, and the whole reference notes for stitching."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf
from mtx.data import note_model
from mtx.data.recordings import build_recording, find_unheard_pieces, load_built_pieces
from mtx.data.sources.base import NoteEvent, Piece, Track
from mtx.fmt import Note, decode_notes, encode_notes, notes_from_seconds


class _SilentSession:
    """Stands in for the ONNX model: hears nothing, so the prompts carry no peaks."""

    def run(self, outputs: list[str], feeds: dict) -> list[np.ndarray]:
        (batch,) = feeds.values()
        return [np.zeros((batch.shape[0], note_model.WINDOW_FRAMES, 88), dtype=np.float32)] * 2


class _Recordings:
    name, kind = "maestro", "real"

    def __init__(self, pieces: list[Piece], notes: list[NoteEvent]) -> None:
        self.pieces, self.notes = pieces, notes

    def list_pieces(self) -> list[Piece]:
        return self.pieces

    def load_tracks(self, piece: Piece) -> list[Track]:
        return [Track(0, False, tuple(self.notes))]


def _event(onset_s: float, offset_s: float, pitch: int) -> NoteEvent:
    return NoteEvent(onset_s, offset_s, pitch, 80, 0, False)


def test_unheard_pieces_are_those_whose_recording_no_excluded_build_holds(tmp_path: Path):
    pieces = [Piece("maestro", pid, split, "CC") for pid, split in (("b", "test"), ("a", "test"), ("c", "train"))]
    source = _Recordings(pieces, [])
    built = [{"source": "maestro", "piece_id": "a"}, {"source": "synth-maestro-midi", "piece_id": "b"}]
    (tmp_path / "old" / "test").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(built), tmp_path / "old" / "test" / "part-00000.parquet")
    # A render of b's MIDI was built, its recording was not.
    assert load_built_pieces([tmp_path / "old"], "maestro") == {"a"}
    assert [p.piece_id for p in find_unheard_pieces(source, "test", set())] == ["a", "b"]
    assert [p.piece_id for p in find_unheard_pieces(source, "test", {"a"})] == ["b"]
    with pytest.raises(ValueError, match="no test piece outside the excluded builds"):
        find_unheard_pieces(source, "test", {"a", "b"})
    with pytest.raises(FileNotFoundError, match="holds no clip table"):
        load_built_pieces([tmp_path / "never-built"], "maestro")


def test_a_recording_is_every_window_from_its_start(tmp_path: Path):
    audio = tmp_path / "take.wav"
    sf.write(audio, 0.1 * np.random.default_rng(0).standard_normal((12 * 44_100, 2)), 44_100)
    piece = Piece("maestro", "take", "test", "CC", audio_path=audio, duration_s=12.0)
    notes = [_event(1.0, 2.0, 60), _event(4.6, 6.0, 64), _event(10.0, 11.0, 67)]  # the second crosses 5 s
    record, rows = build_recording(piece, _Recordings([piece], notes), 0, _SilentSession())
    assert [(r["id"], r["piece_id"], r["window"]) for r in rows] == [
        ("take#0", "take", 0),
        ("take#1", "take", 1),
        ("take#2", "take", 2),
    ]
    events = [(n.onset_s, n.offset_s, n.pitch) for n in notes]
    # Each window's target is a clip's: notes starting in it, held ones cut at its end.
    assert [r["target"] for r in rows] == [encode_notes(notes_from_seconds(events, 5.0 * k, 125)) for k in range(3)]
    assert decode_notes(rows[0]["target"]).notes == [Note(25, 60, 50), Note(115, 64, 125)]
    assert "Basic Pitch" in rows[0]["prompt"][0]["content"] and rows[0]["n_frames"] == 125
    # The whole reference keeps the held note whole.
    assert (record["n_windows"], record["n_frames"]) == (3, 375)
    assert decode_notes(record["notes"]).notes == [Note(25, 60, 50), Note(115, 64, 150), Note(250, 67, 275)]
    assert build_recording(piece, _Recordings([piece], notes), 0, _SilentSession())[1] == rows  # deterministic
