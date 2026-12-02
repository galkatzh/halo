"""The slim copy keeps every column but the audio, the layout and the reports, and refuses to half-write."""

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from mtx.data import slim
from mtx.data.clips import CLIP_SCHEMA
from mtx.fmt import FORMAT_VERSION


def _row(split: str, i: int) -> dict:
    return {
        "clip_id": f"src:p{i}:0:0",
        "source": "src",
        "kind": "synthetic",
        "piece_id": f"p{i}",
        "split": split,
        "license": "CC0-1.0",
        "window_start_s": 1.5,
        "duration_s": 5.0,
        "sample_rate": 16000,
        "audio_flac": b"x" * 1000,
        "notes": [{"onset_s": 0.1, "offset_s": 0.5, "pitch": 60 + i, "velocity": 90, "program": 0, "is_drum": False}],
        "render": json.dumps({"seed": i}),
        "features_version": FORMAT_VERSION,
        "n_frames": 125,
        "prompt": f"prompt {i}",
        "target": f"2 {60 + i} 12",
        "prompt_tokens": 10,
        "target_tokens": 5,
    }


@pytest.fixture
def build_dir(tmp_path: Path) -> Path:
    d = tmp_path / "b-v1"
    for split, n in (("train", 5), ("test", 2)):
        (d / split).mkdir(parents=True)
        rows = [_row(split, i) for i in range(n)]
        pq.write_table(
            pa.Table.from_pylist(rows, schema=CLIP_SCHEMA), d / split / "part-00000.parquet", row_group_size=2
        )
    (d / "eval_sets.json").write_text(json.dumps({"eval-mini": ["src:p0:0:0"]}))
    (d / "overlap.json").write_text(json.dumps({"clean": True}))
    (d / "meta").mkdir()
    (d / "meta" / "shard-00000.json").write_text("{}")
    return d


def test_slim_copy_drops_only_the_audio(build_dir, tmp_path):
    out = tmp_path / "slim"
    assert slim.save_slim_build(build_dir, out) == 7
    for split in ("train", "test"):
        full = pq.read_table(build_dir / split / "part-00000.parquet")
        thin = pq.read_table(out / split / "part-00000.parquet")
        assert thin.column_names == [c for c in full.column_names if c != "audio_flac"]
        assert thin.equals(full.drop_columns(["audio_flac"]))
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "eval_sets.json",
        "meta/shard-00000.json",
        "overlap.json",
        "test/part-00000.parquet",
        "train/part-00000.parquet",
    ]
    assert not out.with_name("slim.partial").exists()


def test_slim_refuses_existing_output_unfinished_builds_and_slim_input(build_dir, tmp_path):
    out = tmp_path / "slim"
    slim.save_slim_build(build_dir, out)
    with pytest.raises(FileExistsError):
        slim.save_slim_build(build_dir, out)
    with pytest.raises(ValueError, match="already slim"):
        slim.save_slim_build(out, tmp_path / "slimmer")
    (build_dir / "eval_sets.json").unlink()
    with pytest.raises(FileNotFoundError, match="finalize"):
        slim.save_slim_build(build_dir, tmp_path / "other")


def test_upload_command_names_the_volume_and_build(monkeypatch):
    monkeypatch.delenv(slim.VOLUME_ENV, raising=False)
    assert slim.resolve_upload_command(Path("/d/b v1-slim"), "b-v1") == (
        "modal volume put mtx-runs '/d/b v1-slim' /clips/b-v1"
    )
    monkeypatch.setenv(slim.VOLUME_ENV, "other-vol")
    assert slim.resolve_upload_command(Path("/d/x"), "x").startswith("modal volume put other-vol ")
