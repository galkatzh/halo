"""Basic Pitch (ICASSP 2022 model, default thresholds) as an outside transcriber: the audio of an index from
`mtx.data.export_audio` transcribed into the external-notes JSONL, `{"id", "notes": [[onset_s, offset_s, pitch],
...], "seconds"}` per line. Resumes an output it finds. It needs the `basic-pitch` package (0.4.0), which the Halo
images do not hold, so it runs in an environment of its own:

    pip install basic-pitch==0.4.0
    python scripts/music_transcription/baselines/run_basic_pitch.py <index.jsonl> <notes.jsonl>
"""

import json
import sys
import time
from pathlib import Path

from basic_pitch import ICASSP_2022_MODEL_PATH
from basic_pitch.inference import Model, predict


def main() -> None:
    index_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    index = [json.loads(line) for line in index_path.open()]
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    model = Model(ICASSP_2022_MODEL_PATH)
    with out.open("a") as f:
        for item in index:
            if item["id"] in done:
                continue
            start = time.perf_counter()
            _, _, events = predict(item["wav"], model)
            notes = [[float(on), float(off), int(pitch)] for on, off, pitch, *_ in events]
            f.write(json.dumps({"id": item["id"], "notes": notes, "seconds": time.perf_counter() - start}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
