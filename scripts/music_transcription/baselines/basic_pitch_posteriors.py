"""Basic Pitch's note and onset posteriors (ICASSP 2022 model, from the `basic-pitch` package's `run_inference`) on the
40 ms grid of the targets, for `baselines/ridge_reader.py`: per frame the max of the model frames nearest it, note
then onset, 176 values. Reads an index of `mtx.data.export_audio` and runs in the environment of
`baselines/run_basic_pitch.py`, from the repo root:

    PYTHONPATH=scripts/music_transcription python scripts/music_transcription/baselines/basic_pitch_posteriors.py \\
        <index.jsonl> <out.npz>
"""

import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from baselines.frame_features import pool_max, save_frames
from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import Model, run_inference
from basic_pitch.note_creation import model_frames_to_time


def main() -> None:
    index_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    index = [json.loads(line) for line in index_path.open()]
    model = Model(ICASSP_2022_MODEL_PATH)
    start = time.perf_counter()
    frames = []
    for item in index:
        posteriors = run_inference(item["wav"], model)
        times = model_frames_to_time(len(posteriors["note"]))
        pooled = [pool_max(posteriors[k], times, item["n_frames"]) for k in ("note", "onset")]
        frames.append(np.concatenate(pooled, axis=1))
    model_file = f"{ICASSP_2022_MODEL_PATH.parent.name}/{ICASSP_2022_MODEL_PATH.name}"
    source = f"basic-pitch {version('basic-pitch')} {model_file}: note and onset posteriors"
    save_frames(out, [item["id"] for item in index], np.stack(frames), source)
    print(f"{len(index)} clips -> {out} in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
