"""Hidden states of frozen general audio encoders on the 40 ms grid of the targets, for `baselines/ridge_reader.py`:
MERT-v1-95M and Whisper-small's encoder at pinned Hub commits, layers 6 and 12, each grid frame the mean of the
encoder frames within 20 ms of it. Whisper reads the clip alone, its position table cut to the clip's length, instead
of padded to 30 s. Reads an index of `mtx.data.export_audio`; needs torch and transformers 4.45, and MERT runs the
model code of its Hub repo. From the repo root, writing `<out dir>/<encoder>-l<layer>.npz`:

    OMP_NUM_THREADS=4 PYTHONPATH=scripts/music_transcription python \\
        scripts/music_transcription/baselines/encoder_frames.py <mert|whisper> <index.jsonl> <out dir>
"""

import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch
from baselines.frame_features import pool_mean, save_frames
from mtx.fmt import FPS
from transformers import AutoFeatureExtractor, AutoModel, WhisperFeatureExtractor, WhisperModel

LAYERS = (6, 12)
BATCH_CLIPS = 8


@dataclass(frozen=True, slots=True)
class Encoder:
    repo: str
    revision: str
    sample_rate: int
    hop_s: float  # seconds per encoder frame


ENCODERS = {
    "mert": Encoder("m-a-p/MERT-v1-95M", "12af15fef9d0ac838c3f475bfbbf26d2060dd4f5", 24000, 320 / 24000),
    "whisper": Encoder("openai/whisper-small", "973afd24965f72e36ca33b3055d56a652f456b4d", 16000, 0.02),
}

HiddenStates = Callable[[list[np.ndarray]], Sequence[torch.Tensor]]


def build_mert(encoder: Encoder) -> HiddenStates:
    """Hidden states of a batch of equal-length waves, normalized as MERT's feature extractor does."""
    extractor = AutoFeatureExtractor.from_pretrained(encoder.repo, revision=encoder.revision)
    model = AutoModel.from_pretrained(encoder.repo, revision=encoder.revision, trust_remote_code=True).eval()

    def hidden_states(waves: list[np.ndarray]) -> Sequence[torch.Tensor]:
        inputs = extractor(waves, sampling_rate=encoder.sample_rate, return_tensors="pt")
        return model(inputs["input_values"], output_hidden_states=True).hidden_states

    return hidden_states


def build_whisper(encoder: Encoder, clip_samples: int) -> HiddenStates:
    """Hidden states of a batch of waves padded or cut to `clip_samples`, the encoder's position table cut to match:
    the first rows of the trained table, as a 30 s input would use them."""
    extractor = WhisperFeatureExtractor.from_pretrained(encoder.repo, revision=encoder.revision)
    model = WhisperModel.from_pretrained(encoder.repo, revision=encoder.revision).encoder.eval()
    positions = round(clip_samples / encoder.sample_rate / encoder.hop_s)
    table = model.embed_positions.weight[:positions].clone()
    model.embed_positions = torch.nn.Embedding(positions, table.shape[1])
    model.embed_positions.weight.data.copy_(table)
    model.config.max_source_positions = positions

    def hidden_states(waves: list[np.ndarray]) -> Sequence[torch.Tensor]:
        inputs = extractor(waves, sampling_rate=encoder.sample_rate, return_tensors="pt", max_length=clip_samples)
        return model(inputs.input_features, output_hidden_states=True).hidden_states

    return hidden_states


def read_wave(path: str, sample_rate: int) -> np.ndarray:
    """Mono float32 samples at `sample_rate`."""
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(1)
    return soxr.resample(audio, sr, sample_rate) if sr != sample_rate else audio


def main() -> None:
    name, index_path, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    encoder = ENCODERS[name]
    index = [json.loads(line) for line in index_path.open()]
    n_frames = index[0]["n_frames"]
    if any(item["n_frames"] != n_frames for item in index):
        raise ValueError(f"{index_path} mixes clip lengths; the frames of one file share n_frames")
    torch.set_grad_enabled(False)
    if name == "mert":
        hidden_states = build_mert(encoder)
    else:
        hidden_states = build_whisper(encoder, n_frames * encoder.sample_rate // FPS)
    frames: dict[int, np.ndarray] = {}
    start = time.perf_counter()
    for first in range(0, len(index), BATCH_CLIPS):
        batch = index[first : first + BATCH_CLIPS]
        states = hidden_states([read_wave(item["wav"], encoder.sample_rate) for item in batch])
        for layer in LAYERS:
            hidden = states[layer].float().numpy()
            layer_frames = frames.setdefault(layer, np.empty((len(index), n_frames, hidden.shape[2]), np.float16))
            for i in range(len(batch)):
                layer_frames[first + i] = pool_mean(hidden[i], encoder.hop_s, n_frames)
        if first % 400 == 0:
            print(f"{name}: {first + len(batch)}/{len(index)} clips, {time.perf_counter() - start:.0f} s", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    ids = [item["id"] for item in index]
    for layer, layer_frames in frames.items():
        source = f"{encoder.repo}@{encoder.revision} hidden_states[{layer}]"
        save_frames(out / f"{name}-l{layer}.npz", ids, layer_frames, source)
    seconds = time.perf_counter() - start
    print(f"{name}: {len(index)} clips -> {out} in {seconds:.0f} s ({seconds / len(index):.3f} s per clip)")


if __name__ == "__main__":
    main()
