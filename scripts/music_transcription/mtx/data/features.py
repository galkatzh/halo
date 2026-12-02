"""The audio -> text front end: CQT peaks per 40 ms frame, written with `fmt.encode_frames`.

Peaks and levels come from a selective constant-Q transform (3 bins per semitone, max-pooled to 88 semitones);
the onset cue comes from a second, short-window transform (1 bin per semitone) whose rises land near the onset
frame even for bass notes, where the long windows of the selective transform smear energy several frames early.
Centred on the pitch frames (`onset_shift_hops=0`, as train-v1 was built), a rise registers on the frame after an
onset that falls past a frame's centre; centring the onset frames half a hop later puts it on the nearest frame.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass

import librosa
import numpy as np

from mtx.data.audio import SAMPLE_RATE
from mtx.fmt import FPS, LEVEL_MAX, LEVEL_MIN, MIDI_MAX, MIDI_MIN, Peak, encode_frames

N_PITCHES = MIDI_MAX - MIDI_MIN + 1
_A0_HZ = 27.5
_AMIN = 1e-10


@dataclass(frozen=True, slots=True)
class FeatureConfig:
    """DSP parameters of one features version; stored in the build metadata."""

    sample_rate: int = SAMPLE_RATE
    bins_per_semitone: int = 3
    pitch_filter_scale: float = 1.0
    onset_filter_scale: float = 0.5
    onset_gamma_hz: float = 10.0
    top_k: int = 8
    floor_db: float = -40.0
    onset_rise_db: float = 6.0
    onset_lookback: int = 1
    onset_shift_hops: float = 0.0  # onset frame t is centred this many hops after pitch frame t

    @property
    def hop(self) -> int:
        return self.sample_rate // FPS

    @property
    def level_step_db(self) -> float:
        return -self.floor_db / LEVEL_MAX

    def as_dict(self) -> dict[str, float | int]:
        return {**asdict(self), "hop": self.hop, "fps": FPS}


FEATURES = FeatureConfig()


def _to_db(magnitude: np.ndarray, floor_db: float) -> np.ndarray:
    ref = max(float(magnitude.max()), _AMIN)
    return np.maximum(20.0 * np.log10(np.maximum(magnitude, _AMIN) / ref), floor_db)


def build_spectrograms(
    audio: np.ndarray, n_frames: int, cfg: FeatureConfig = FEATURES
) -> tuple[np.ndarray, np.ndarray]:
    """(pitch_db, onset_db), each `[n_frames, 88]` in dB relative to the clip maximum, floored at `cfg.floor_db`.

    Frame t is centred on sample t * hop, so it lines up with `fmt.notes_from_seconds`'s rounding of onsets.
    """
    k = cfg.bins_per_semitone
    shift = int(round(cfg.onset_shift_hops * cfg.hop))
    with warnings.catch_warnings():
        # librosa warns that the lowest CQT filters are longer than a short clip; zero padding is the intent.
        warnings.filterwarnings("ignore", message=".*n_fft.*too large.*")
        pitch = librosa.cqt(
            audio,
            sr=cfg.sample_rate,
            hop_length=cfg.hop,
            fmin=_A0_HZ * 2.0 ** (-(k // 2) / (12 * k)),  # centre each semitone's k bins on its pitch
            n_bins=N_PITCHES * k,
            bins_per_octave=12 * k,
            filter_scale=cfg.pitch_filter_scale,
        )
        onset = librosa.vqt(
            np.pad(audio[shift:], (0, shift)),
            sr=cfg.sample_rate,
            hop_length=cfg.hop,
            fmin=_A0_HZ,
            n_bins=N_PITCHES,
            bins_per_octave=12,
            filter_scale=cfg.onset_filter_scale,
            gamma=cfg.onset_gamma_hz,
        )
    pitch_mag = np.abs(pitch).reshape(N_PITCHES, k, -1).max(axis=1)
    pitch_db = _to_db(pitch_mag, cfg.floor_db).T[:n_frames]
    onset_db = _to_db(np.abs(onset), cfg.floor_db).T[:n_frames]
    if len(pitch_db) < n_frames:
        raise ValueError(f"audio of {len(audio)} samples gives {len(pitch_db)} frames, fewer than {n_frames}")
    return pitch_db, onset_db


def build_peaks(pitch_db: np.ndarray, onset_db: np.ndarray, cfg: FeatureConfig = FEATURES) -> dict[int, list[Peak]]:
    """Per frame, the `top_k` strongest local maxima over pitch above the floor, with level and onset cue."""
    left = np.pad(pitch_db, ((0, 0), (1, 0)), constant_values=-np.inf)[:, :-1]
    right = np.pad(pitch_db, ((0, 0), (0, 1)), constant_values=-np.inf)[:, 1:]
    is_peak = (pitch_db > cfg.floor_db) & (pitch_db >= left) & (pitch_db > right)
    lb, n = cfg.onset_lookback, len(onset_db)
    previous = np.full_like(onset_db, np.inf)  # the first frames have no history, so they never carry a cue
    if n > lb:
        previous[lb:] = np.stack([onset_db[lb - d : n - d] for d in range(1, lb + 1)]).max(axis=0)
    rises = onset_db - previous >= cfg.onset_rise_db
    levels = np.clip(np.ceil((pitch_db - cfg.floor_db) / cfg.level_step_db), LEVEL_MIN, LEVEL_MAX).astype(int)
    frames: dict[int, list[Peak]] = {}
    for t in np.flatnonzero(is_peak.any(axis=1)):
        bins = np.flatnonzero(is_peak[t])
        if len(bins) > cfg.top_k:
            # Strongest first; a stable sort keeps the lower pitch on ties.
            bins = np.sort(bins[np.argsort(-pitch_db[t, bins], kind="stable")[: cfg.top_k]])
        frames[int(t)] = [Peak(int(b) + MIDI_MIN, int(levels[t, b]), bool(rises[t, b])) for b in bins]
    return frames


def build_frames_text(audio: np.ndarray, n_frames: int, cfg: FeatureConfig = FEATURES) -> str:
    """Mono audio at `cfg.sample_rate` -> the `<frames>` body of the prompt."""
    return encode_frames(build_peaks(*build_spectrograms(audio, n_frames, cfg), cfg))


def resolve_n_frames(duration_s: float) -> int:
    """Frames in a window of `duration_s` seconds."""
    return int(math.floor(duration_s * FPS + 1e-9))
