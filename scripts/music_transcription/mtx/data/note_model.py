"""The note-model front end: Basic Pitch's note and onset activations (Bittner et al., ICASSP 2022) per 40 ms frame,
written with `fmt.encode_frames` in the peak syntax of the CQT front end, as features version `bpnote-v1`.

The model is the ONNX file the basic-pitch 0.4.0 package ships (download asset `basic-pitch`). Windowing, output
unwrapping and frame times follow the package's `run_inference` and `model_frames_to_time`, so the activations match.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort

from mtx.fmt import FPS, LEVEL_MAX, LEVEL_MIN, MIDI_MIN, NOTE_MODEL_VERSION, Peak, encode_frames

MODEL_FILE = "nmp.onnx"
MODEL_SAMPLE_RATE = 22050
MODEL_HOP = 256
MODEL_FPS = MODEL_SAMPLE_RATE // MODEL_HOP  # 86, as the package rounds it
WINDOW_FRAMES = 2 * MODEL_FPS  # the model's 2 s windows, in its frames
WINDOW_SAMPLES = 2 * MODEL_SAMPLE_RATE - MODEL_HOP
OVERLAP_FRAMES = 30  # windows overlap this many frames; half of it is dropped at each window's edges
_INPUT = "serving_default_input_2:0"
_NOTE_OUTPUT, _ONSET_OUTPUT = "StatefulPartitionedCall:1", "StatefulPartitionedCall:2"
# The package's per-window time correction, its "magic number" included.
_WINDOW_OFFSET_S = MODEL_HOP / MODEL_SAMPLE_RATE * (WINDOW_FRAMES - WINDOW_SAMPLES / MODEL_HOP) + 0.0018


@dataclass(frozen=True, slots=True)
class NoteModelConfig:
    """How activations become peaks; stored in the build metadata."""

    top_k: int = 8
    note_floor: float = 0.2  # a pitch whose note activation is below this is left out of its frame
    onset_threshold: float = 0.5  # an onset activation at or above this marks the peak's onset cue

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            **asdict(self),
            "fps": FPS,
            "features_version": NOTE_MODEL_VERSION,
            "model": f"basic-pitch {MODEL_FILE}",
        }


NOTE_MODEL = NoteModelConfig()


def load_note_model(path: Path) -> ort.InferenceSession:
    """The ONNX session, on one CPU thread: data jobs run one session per worker process."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def build_activations(
    audio: np.ndarray, sample_rate: int, session: ort.InferenceSession
) -> tuple[np.ndarray, np.ndarray]:
    """(note, onset) activations, each `[model frames, 88]`, of mono float audio, as the package computes them."""
    x = librosa.resample(audio, orig_sr=sample_rate, target_sr=MODEL_SAMPLE_RATE, res_type="soxr_hq")
    overlap = OVERLAP_FRAMES * MODEL_HOP
    padded = np.concatenate([np.zeros(overlap // 2, dtype=np.float32), x.astype(np.float32)])
    starts = range(0, len(padded), WINDOW_SAMPLES - overlap)
    windows = np.stack(
        [np.pad(padded[i : i + WINDOW_SAMPLES], (0, max(0, i + WINDOW_SAMPLES - len(padded)))) for i in starts]
    )
    note, onset = session.run([_NOTE_OUTPUT, _ONSET_OUTPUT], {_INPUT: windows[..., None]})
    keep = OVERLAP_FRAMES // 2
    n_frames = math.floor(len(x) * MODEL_FPS / MODEL_SAMPLE_RATE)
    return tuple(a[:, keep:-keep].reshape(-1, a.shape[-1])[:n_frames] for a in (note, onset))


def resolve_model_frame_times(n: int) -> np.ndarray:
    """Seconds of the model's output frames 0..n-1."""
    i = np.arange(n)
    return i * MODEL_HOP / MODEL_SAMPLE_RATE - _WINDOW_OFFSET_S * np.floor(i / WINDOW_FRAMES)


def pool_to_frames(activations: np.ndarray, n_frames: int) -> np.ndarray:
    """Max of the model frames nearest each 40 ms frame (frame k centred on k / FPS s), `[n_frames, 88]`."""
    k = np.round(resolve_model_frame_times(len(activations)) * FPS).astype(int)
    inside = (k >= 0) & (k < n_frames)
    out = np.zeros((n_frames, activations.shape[1]), dtype=np.float32)
    np.maximum.at(out, k[inside], activations[inside])
    return out


def build_note_peaks(note: np.ndarray, onset: np.ndarray, cfg: NoteModelConfig = NOTE_MODEL) -> dict[int, list[Peak]]:
    """Per frame, the `top_k` pitches of highest note activation at or above the floor; the level spreads the
    activations from the floor to 1 over the nine letters, and the onset activation sets the cue."""
    frames: dict[int, list[Peak]] = {}
    for t in range(len(note)):
        bins = np.flatnonzero(note[t] >= cfg.note_floor)
        if len(bins) > cfg.top_k:
            bins = np.sort(bins[np.argsort(-note[t, bins], kind="stable")[: cfg.top_k]])
        if not len(bins):
            continue
        levels = np.ceil((note[t, bins] - cfg.note_floor) / (1.0 - cfg.note_floor) * LEVEL_MAX)
        frames[t] = [
            Peak(
                int(b) + MIDI_MIN, int(np.clip(level, LEVEL_MIN, LEVEL_MAX)), bool(onset[t, b] >= cfg.onset_threshold)
            )
            for b, level in zip(bins, levels, strict=True)
        ]
    return frames


def build_note_frames_text(
    audio: np.ndarray,
    sample_rate: int,
    n_frames: int,
    session: ort.InferenceSession,
    cfg: NoteModelConfig = NOTE_MODEL,
) -> str:
    """Mono float audio -> the `<frames>` body of a `bpnote-v1` prompt."""
    note, onset = build_activations(audio, sample_rate, session)
    return encode_frames(build_note_peaks(pool_to_frames(note, n_frames), pool_to_frames(onset, n_frames), cfg))
