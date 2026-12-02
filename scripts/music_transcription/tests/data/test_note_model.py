"""The note-model front end: the package's windowing and frame times, the activation -> peak rules, a real tone through
the real model, and a refeatured build that keeps every clip and passes the converter's checks."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from mtx.data import note_model, refeature
from mtx.data.audio import SAMPLE_RATE, encode_flac, quantize_pcm16
from mtx.data.clips import CLIP_SCHEMA
from mtx.data.features import build_frames_text, resolve_n_frames
from mtx.data.note_model import (
    MODEL_FILE,
    NOTE_MODEL,
    WINDOW_SAMPLES,
    build_activations,
    build_note_frames_text,
    build_note_peaks,
    load_note_model,
    pool_to_frames,
    resolve_model_frame_times,
)
from mtx.fmt import FORMAT_VERSION, NOTE_MODEL_VERSION, Peak, build_prompt, encode_notes, frames_from_prompt
from mtx.train.convert import validate_clip

N_FRAMES = resolve_n_frames(5.0)
A4 = 69


class _IndexingSession:
    """Stands in for the ONNX model: output frame f of window w carries w * 1000 + f, so unwrapping is visible."""

    def __init__(self) -> None:
        self.batches: list[np.ndarray] = []

    def run(self, outputs: list[str], feeds: dict) -> list[np.ndarray]:
        (batch,) = feeds.values()
        self.batches.append(batch)
        index = np.arange(batch.shape[0])[:, None, None] * 1000 + np.arange(note_model.WINDOW_FRAMES)[None, :, None]
        return [np.broadcast_to(index, (batch.shape[0], note_model.WINDOW_FRAMES, 88)).astype(np.float32)] * 2


def _tone(onset_frame: float, seconds: float = 5.0) -> np.ndarray:
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    lag = t - onset_frame / 25
    return np.where(lag >= 0, 0.5 * np.sin(2 * np.pi * 440.0 * lag) * np.exp(-1.5 * lag), 0.0).astype(np.float32)


@pytest.fixture(scope="module")
def session(raw_root: Path):
    path = raw_root / "basic-pitch" / MODEL_FILE
    if not path.is_file():
        pytest.skip(f"{path} is missing; fetch it with `python -m mtx.data.download basic-pitch`")
    return load_note_model(path)


def test_windows_and_unwrapping_follow_the_package():
    fake = _IndexingSession()
    note, onset = build_activations(np.zeros(5 * SAMPLE_RATE, dtype=np.float32), SAMPLE_RATE, fake)
    (batch,) = fake.batches
    # 5 s at 22,050 Hz plus the half-overlap of leading zeros, in windows hopping by the window less the overlap.
    assert batch.shape == (4, WINDOW_SAMPLES, 1)
    assert len(note) == len(onset) == 430  # floor(110,250 samples * 86 fps / 22,050 Hz)
    kept = note_model.WINDOW_FRAMES - note_model.OVERLAP_FRAMES
    assert note[0, 0] == 15 and note[kept - 1, 0] == 15 + kept - 1  # half the overlap dropped at each edge
    assert note[kept, 0] == 1000 + 15 and note[429, 0] == 3000 + 15 + 429 - 3 * kept


def test_frame_times_match_the_package():
    # basic_pitch.note_creation.model_frames_to_time(600) at these frames, from basic-pitch 0.4.0.
    expected = {
        0: 0.0,
        1: 0.011609977324263039,
        171: 1.9853061224489796,
        172: 1.986590022675737,
        344: 3.973180045351474,
        430: 4.971638095238095,
    }
    times = resolve_model_frame_times(600)
    assert {i: times[i] for i in expected} == pytest.approx(expected, abs=1e-12)


def test_pooling_takes_the_max_of_the_model_frames_nearest_each_frame():
    act = np.zeros((430, 88), dtype=np.float32)
    act[171, 3], act[172, 3], act[86, 5] = 0.4, 0.9, 0.7  # 1.985 s and 1.987 s -> frame 50; 0.998 s -> frame 25
    pooled = pool_to_frames(act, N_FRAMES)
    assert pooled.shape == (N_FRAMES, 88)
    assert pooled[50, 3] == pytest.approx(0.9) and pooled[25, 5] == pytest.approx(0.7)
    assert np.count_nonzero(pooled) == 2


def test_peaks_keep_the_strongest_pitches_above_the_floor_with_levels_and_cues():
    note, onset = np.zeros((2, 88), dtype=np.float32), np.zeros((2, 88), dtype=np.float32)
    note[0, [10, 20, 30, 40]] = [1.0, 0.2, 0.19, 0.6]
    onset[0, [10, 40]] = [0.5, 0.49]
    frames = build_note_peaks(note, onset, replace(NOTE_MODEL, top_k=2))
    assert frames == {0: [Peak(31, 9, True), Peak(61, 5, False)]}  # (0.6 - 0.2) / 0.8 * 9 = 4.5 -> 5
    assert build_note_peaks(note, onset, NOTE_MODEL)[0][0] == Peak(31, 9, True)
    assert Peak(41, 1, False) in build_note_peaks(note, onset, NOTE_MODEL)[0]  # exactly at the floor: level 1


def test_a_tone_is_heard_at_its_pitch_from_its_onset_frame(session):
    frames = frames_from_prompt(
        build_prompt(build_note_frames_text(_tone(50.0), SAMPLE_RATE, N_FRAMES, session), N_FRAMES, NOTE_MODEL_VERSION)
    )
    cued = sorted(t for t, peaks in frames.items() for p in peaks if p.pitch == A4 and p.onset)
    assert cued and abs(cued[0] - 50) <= 1
    assert all(t >= 49 for t, peaks in frames.items() for p in peaks if p.pitch == A4)
    assert max(frames[55], key=lambda p: p.level).pitch == A4


def _clip(split: str, i: int, audio: np.ndarray) -> dict:
    pcm = quantize_pcm16(audio)
    from_frames = build_prompt(build_frames_text(audio, N_FRAMES), N_FRAMES)
    target = encode_notes([])
    return {
        "clip_id": f"src:p{i}:0:0",
        "source": "src",
        "kind": "synthetic",
        "piece_id": f"p{i}",
        "split": split,
        "license": "CC0-1.0",
        "window_start_s": 0.0,
        "duration_s": 5.0,
        "sample_rate": SAMPLE_RATE,
        "audio_flac": encode_flac(pcm, SAMPLE_RATE),
        "notes": [],
        "render": "",
        "features_version": FORMAT_VERSION,
        "n_frames": N_FRAMES,
        "prompt": from_frames,
        "target": target,
        "prompt_tokens": 0,
        "target_tokens": 1,
    }


@pytest.mark.usefixtures("session")
def test_refeatured_build_keeps_the_clips_and_passes_the_converter(
    raw_root: Path, tokenizer_source: str, tmp_path: Path
):
    build = tmp_path / "b-v1"
    clips = {
        "train": [_clip("train", i, _tone(10.0 + 20 * i)) for i in range(3)],
        "test": [_clip("test", 9, _tone(30.0))],
    }
    for split, rows in clips.items():
        (build / split).mkdir(parents=True)
        pq.write_table(
            pa.Table.from_pylist(rows, schema=CLIP_SCHEMA), build / split / "part-00000.parquet", row_group_size=2
        )
    (build / "eval_sets.json").write_text(json.dumps({"eval-mini": ["src:p9:0:0"]}))
    (build / "metadata.json").write_text(
        json.dumps({"build": "b-v1", "format_version": FORMAT_VERSION, "features": {}})
    )
    out = tmp_path / "b-v1-bpnote"
    model = raw_root / "basic-pitch" / MODEL_FILE
    metadata = refeature.save_refeatured_build(build, out, model, tokenizer_source, NOTE_MODEL, workers=1)
    assert metadata["format_version"] == NOTE_MODEL_VERSION
    assert metadata["refeatured_from"]["format_version"] == FORMAT_VERSION
    assert json.loads((out / "eval_sets.json").read_text()) == {"eval-mini": ["src:p9:0:0"]}
    for split, rows in clips.items():
        new = pq.read_table(out / split / "part-00000.parquet").to_pylist()
        assert [r["clip_id"] for r in new] == [r["clip_id"] for r in rows]
        for old, row in zip(rows, new, strict=True):
            assert row["audio_flac"] == old["audio_flac"] and row["target"] == old["target"]
            assert row["features_version"] == NOTE_MODEL_VERSION and row["prompt_tokens"] > 0
            validate_clip(row)
    with pytest.raises(FileExistsError):
        refeature.save_refeatured_build(build, out, model, tokenizer_source, NOTE_MODEL, workers=1)
