"""Audio for an outside transcriber: an eval set's clips as WAVs in the set's order with their pitched reference
notes, a split's clips or a seeded sample of them, and whole recordings pointed at as their sources list them."""

import json
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf
from mtx.data import export_audio
from mtx.data.audio import encode_flac
from mtx.data.sources.base import Piece


def _note(onset_s: float, offset_s: float, pitch: int, is_drum: bool = False) -> dict:
    return {"onset_s": onset_s, "offset_s": offset_s, "pitch": pitch, "is_drum": is_drum}


def _write_build(build_dir: Path) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(0)
    pcm = {f"c{i}": rng.integers(-20000, 20000, 1600, dtype=np.int16) for i in range(3)}
    rows = [
        {"clip_id": "c0", "n_frames": 2, "audio_flac": encode_flac(pcm["c0"]), "notes": [_note(0.1, 0.5, 60)]},
        {
            "clip_id": "c1",
            "n_frames": 2,
            "audio_flac": encode_flac(pcm["c1"]),
            "notes": [_note(0.0, 0.2, 36, True), _note(0.3, 0.4, 62)],
        },
        {"clip_id": "c2", "n_frames": 2, "audio_flac": encode_flac(pcm["c2"]), "notes": []},
    ]
    for split, part in (("test", rows[:2]), ("val", rows[2:])):
        (build_dir / split).mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(part), build_dir / split / "part-00000.parquet")
    (build_dir / "eval_sets.json").write_text(json.dumps({"fresh": ["c2", "c1", "c0"], "broken": ["c0", "gone"]}))
    return pcm


def _piece(source: str, piece_id: str, root: Path) -> Piece:
    return Piece(source, piece_id, "test", "CC-BY-4.0", audio_path=root / f"{piece_id}.wav")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def test_clips_come_out_in_the_set_order_with_their_samples_and_pitched_notes(tmp_path: Path):
    pcm = _write_build(tmp_path / "build")
    out = tmp_path / "out"
    assert export_audio.export_clips(tmp_path / "build", "fresh", out) == 3
    index = _read_jsonl(out / export_audio.INDEX_FILE)
    assert [item["id"] for item in index] == ["c2", "c1", "c0"]
    assert {item["n_frames"] for item in index} == {2}
    for item in index:
        samples, sr = sf.read(item["wav"], dtype="int16")
        assert sr == 16000 and np.array_equal(samples, pcm[item["id"]])
    reference = _read_jsonl(out / export_audio.REFERENCE_FILE)
    assert reference == [
        {"id": "c2", "notes": []},
        {"id": "c1", "notes": [[0.3, 0.4, 62]]},
        {"id": "c0", "notes": [[0.1, 0.5, 60]]},
    ]
    with pytest.raises(KeyError, match="1 clips of broken are not in"):
        export_audio.export_clips(tmp_path / "build", "broken", tmp_path / "out-broken")


def test_a_split_comes_out_in_shard_order_and_a_sample_in_the_order_drawn(tmp_path: Path):
    pcm = _write_build(tmp_path / "build")
    assert export_audio.export_split(tmp_path / "build", "test", tmp_path / "all") == 2
    index = _read_jsonl(tmp_path / "all" / export_audio.INDEX_FILE)
    assert [item["id"] for item in index] == ["c0", "c1"]
    samples, _ = sf.read(index[1]["wav"], dtype="int16")
    assert np.array_equal(samples, pcm["c1"])
    assert _read_jsonl(tmp_path / "all" / export_audio.REFERENCE_FILE)[1] == {"id": "c1", "notes": [[0.3, 0.4, 62]]}
    drawn = random.Random(0).sample(["c0", "c1"], 2)
    assert drawn == ["c1", "c0"]  # a draw that reorders the split, so the order kept is the draw's
    assert export_audio.export_split(tmp_path / "build", "test", tmp_path / "drawn", sample=2, seed=0) == 2
    assert [item["id"] for item in _read_jsonl(tmp_path / "drawn" / export_audio.INDEX_FILE)] == drawn
    with pytest.raises(ValueError, match="has no train clips"):
        export_audio.export_split(tmp_path / "build", "train", tmp_path / "none")


def test_recordings_point_at_their_source_audio_in_the_recordings_order(tmp_path: Path, monkeypatch):
    listed = {
        "maestro": [_piece("maestro", "m1", tmp_path), _piece("maestro", "m2", tmp_path)],
        "guitarset": [_piece("guitarset", "g1", tmp_path)],
    }

    class _Source:
        def __init__(self, name: str) -> None:
            self.name = name

        def list_pieces(self) -> list[Piece]:
            return listed[self.name]

    monkeypatch.setattr(export_audio, "build_source", lambda name, raw_root, clips: _Source(name))
    recordings = tmp_path / "recordings"
    recordings.mkdir()
    records = [{"source": "maestro", "piece_id": "m2"}, {"source": "guitarset", "piece_id": "g1"}]
    (recordings / "pieces.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    assert export_audio.export_recordings(recordings, tmp_path / "raw", tmp_path / "out") == 2
    index = _read_jsonl(tmp_path / "out" / export_audio.INDEX_FILE)
    assert index == [{"id": "m2", "wav": str(tmp_path / "m2.wav")}, {"id": "g1", "wav": str(tmp_path / "g1.wav")}]
    (recordings / "pieces.jsonl").write_text(json.dumps({"source": "maestro", "piece_id": "m9"}) + "\n")
    with pytest.raises(KeyError, match="maestro no longer lists m9"):
        export_audio.export_recordings(recordings, tmp_path / "raw", tmp_path / "out")
