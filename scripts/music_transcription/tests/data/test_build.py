"""Build planning, sizing and output: workers are sized by the mix's largest SoundFont, room banks stay on disk,
shards split by piece, and a shard's rows do not depend on the pool."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from mtx.data import build
from mtx.data.clips import is_excluded_window, resolve_piece_slot
from mtx.data.mix import load_mix
from mtx.data.rooms import RoomBank, load_room_bank, save_room_bank

GB = 2**30


def _write_soundfont(raw_root: Path, name: str, size: int) -> None:
    directory = raw_root / name
    directory.mkdir(parents=True)
    (directory / "SOURCE.json").write_text(json.dumps({"license": "MIT"}))
    with (directory / "font.sf2").open("wb") as f:
        f.truncate(size)  # sparse: only the size matters


def _write_mix(path: Path, soundfonts: list[str], pitched: dict[str, float], clips: int = 30) -> Path:
    mix = {
        "name": "t",
        "seed": 0,
        "soundfonts": soundfonts,
        "renderers": {"pitched": pitched, "drums": {"drumkit": 1}},
        "sources": {"synth-procedural": {"clips": {"train": clips}, "effects": {"clean": 1, "light": 1, "heavy": 1}}},
    }
    path.write_text(json.dumps(mix))
    return path


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    raw = tmp_path / "raw"
    _write_soundfont(raw, "soundfont-small", GB // 10)
    _write_soundfont(raw, "soundfont-mid", GB // 4)
    _write_soundfont(raw, "soundfont-huge", 2 * GB)  # on disk but not in the mix
    return tmp_path


def _paths(data_root: Path, mix: Path) -> build.BuildPaths:
    return build.BuildPaths(data_root, mix, "unused", data_root / "rooms")


def test_worker_peak_adds_only_the_largest_soundfont_the_mix_lists(data_root, tmp_path):
    mix = _write_mix(tmp_path / "mix.json", ["soundfont-small", "soundfont-mid"], {"fluidsynth": 1, "fm": 1})
    assert build.resolve_worker_peak_gb(_paths(data_root, mix)) == pytest.approx(build.WORKER_BASE_GB + 0.25)


def test_worker_peak_of_a_mix_without_fluidsynth_is_the_base(data_root, tmp_path):
    mix = _write_mix(tmp_path / "mix.json", [], {"fm": 1})
    assert build.resolve_worker_peak_gb(_paths(data_root, mix)) == build.WORKER_BASE_GB


def test_room_bank_loads_as_a_memory_map(tmp_path):
    irs = [np.array([1.0, 0.5], dtype=np.float32), np.array([1.0, 0.2, 0.1], dtype=np.float32)]
    save_room_bank(RoomBank.from_irs(irs, [{"id": "a"}, {"id": "b"}]), tmp_path / "bank")
    bank = load_room_bank(tmp_path / "bank")
    assert isinstance(bank.samples, np.memmap) and not bank.samples.flags.writeable
    np.testing.assert_array_equal(bank.get_ir(1), irs[1])


@pytest.mark.parametrize("num_shards", [1, 3])
def test_shards_split_by_piece_and_cover_every_clip(tmp_path, num_shards):
    mix = load_mix(_write_mix(tmp_path / "mix.json", [], {"fm": 1}))
    pieces = build.build_piece_lists(mix, build.build_sources(mix, tmp_path / "raw"))
    n_pieces = len(pieces[("synth-procedural", "train")])
    indices, shards_of_piece = [], defaultdict(set)
    for shard in range(num_shards):
        for task in build.plan_tasks(mix, pieces, shard, num_shards):
            for job in task:
                indices.append(job.index)
                shards_of_piece[resolve_piece_slot(job.index, 30, n_pieces)[0]].add(shard)
    assert sorted(indices) == list(range(30))
    assert all(len(shards) == 1 for shards in shards_of_piece.values())


def test_a_shard_is_the_same_for_any_worker_count(tmp_path, tokenizer_source):
    mix = _write_mix(tmp_path / "mix.json", [], {"fm": 1, "plucked": 1}, clips=8)
    tables = []
    for workers in (1, 2):
        root = tmp_path / f"root-{workers}"
        irs = [np.array([1.0, 0.0, 0.5, 0.25], dtype=np.float32)]
        save_room_bank(RoomBank.from_irs(irs, [{"id": "ir", "license": "CC0-1.0"}]), root / "rooms")
        summary = build.run_shard(build.BuildPaths(root, mix, tokenizer_source, root / "rooms"), 0, 1, workers)
        assert summary["workers"] == workers and summary["clips"] == 8
        tables.append(pq.read_table(root / "clips" / "t" / "train" / "part-00000.parquet"))
    assert tables[0].equals(tables[1])
    assert len(set(tables[0]["audio_flac"].to_pylist())) == 8


def _write_procedural_mix(path: Path, clips: int, exclude: list[str] | None = None) -> Path:
    mix = {
        "name": path.stem,
        "seed": 0,
        "renderers": {"pitched": {"fm": 1}, "drums": {"drumkit": 1}},
        "sources": {"synth-procedural": {"clips": {"train": clips}}},
    }
    path.write_text(json.dumps(mix | ({"exclude": exclude} if exclude else {})))
    return path


def test_a_mix_that_excludes_a_build_skips_every_window_of_it(tmp_path, tokenizer_source):
    def run(mix: Path) -> list[dict]:
        build.run_shard(build.BuildPaths(tmp_path, mix, tokenizer_source, tmp_path / "rooms"), 0, 1, 1)
        return pq.read_table(tmp_path / "clips" / mix.stem / "train" / "part-00000.parquet").to_pylist()

    first = run(_write_procedural_mix(tmp_path / "first.json", 4))
    fresh = run(_write_procedural_mix(tmp_path / "fresh.json", 8, exclude=["first"]))
    # A procedural piece per clip, one window each: the fresh build keeps the four pieces the first did not use.
    assert len(first) == 4 and len(fresh) == 4
    assert not {r["piece_id"] for r in first} & {r["piece_id"] for r in fresh}
    with pytest.raises(FileNotFoundError, match="holds no clip table"):
        run(_write_procedural_mix(tmp_path / "late.json", 8, exclude=["never-built"]))


def test_built_windows_are_in_the_pieces_time(tmp_path):
    rows = [
        {
            "piece_id": "p",
            "window_start_s": 12.0,
            "duration_s": 5.0,
            "render": json.dumps({"augment": {"stretch": 1.25}}),
        },
        {"piece_id": "p", "window_start_s": 30.0, "duration_s": 5.0, "render": ""},
    ]
    (tmp_path / "b" / "test").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "b" / "test" / "part-00000.parquet")
    # A stretched render's 5 s cover 4 s of the piece, from 12 / 1.25.
    assert build.load_built_windows([tmp_path / "b"]) == {"p": [(9.6, 13.6), (30.0, 35.0)]}
    excluded = build.load_built_windows([tmp_path / "b"])
    assert not is_excluded_window(excluded, "p", 13.6, 18.6)  # touching is not overlapping
    assert is_excluded_window(excluded, "p", 13.5, 18.5) and is_excluded_window(excluded, "p", 25.5, 30.5)
    assert not is_excluded_window(excluded, "q", 10.0, 15.0)
