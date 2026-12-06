"""Transkun V2 as an outside transcriber: the checkpoint transkun 2.0.1 ships (MIT licence), the piano transformer of
Yan and Duan (ISMIR 2024), trained on MAESTRO v3.0.0's train split. The audio of an index from `mtx.data.export_audio`,
resampled to the model's 44.1 kHz, becomes the external-notes JSONL, `{"id", "notes": [[onset_s, offset_s, pitch],
...], "seconds"}` per line. Resumes an output it finds. The Halo images do not hold the package, so it runs in an
environment of its own:

    pip install transkun==2.0.1 soundfile
    python scripts/music_transcription/baselines/run_transkun.py <index.jsonl> <notes.jsonl>
"""

import json
import sys
import time
from importlib.resources import files
from pathlib import Path

import moduleconf
import numpy as np
import soundfile as sf
import soxr
import torch


def load_model() -> torch.nn.Module:
    """The bundled checkpoint, loaded the way the package's `transkun` command loads it."""
    pretrained = files("transkun") / "pretrained"
    conf = moduleconf.parseFromFile(str(pretrained / "2.0.conf"))
    model = conf["Model"].module.TransKun(conf=conf["Model"].config)
    checkpoint = torch.load(str(pretrained / "2.0.pt"), map_location="cpu")
    model.load_state_dict(checkpoint.get("best_state_dict", checkpoint.get("state_dict")), strict=False)
    return model.eval()


def main() -> None:
    index_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    index = [json.loads(line) for line in index_path.open()]
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()
    model = load_model()
    torch.set_grad_enabled(False)
    with out.open("a") as f:
        for item in index:
            if item["id"] in done:
                continue
            start = time.perf_counter()
            audio, sr = sf.read(item["wav"], dtype="float32", always_2d=True)
            audio = soxr.resample(audio, sr, model.fs).astype(np.float32)
            events = model.transcribe(torch.from_numpy(audio), discardSecondHalf=False)
            # A pedal comes back as an event of negative pitch (minus its MIDI controller number).
            notes = [[float(e.start), float(e.end), int(e.pitch)] for e in events if e.pitch > 0]
            f.write(json.dumps({"id": item["id"], "notes": notes, "seconds": time.perf_counter() - start}) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
