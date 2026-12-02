"""Audio I/O of the clip table: mono 16 kHz windows, resampling, 16-bit quantization and FLAC bytes."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

SAMPLE_RATE = 16000
# Context read around a window of a long recording so the resampler has no edge transient inside the window.
_RESAMPLE_MARGIN_S = 0.1


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Mono float audio from `sr_in` to `sr_out` (soxr, high quality)."""
    if sr_in == sr_out:
        return audio.astype(np.float32, copy=False)
    return soxr.resample(audio.astype(np.float32, copy=False), sr_in, sr_out, quality="HQ").astype(np.float32)


def load_audio_window(path: Path, start_s: float, duration_s: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """`duration_s` of a file from `start_s`, downmixed to mono and resampled; zero-padded past the file's end."""
    info = sf.info(str(path))
    lead = min(start_s, _RESAMPLE_MARGIN_S)
    first = int(round((start_s - lead) * info.samplerate))
    count = int(round((duration_s + lead + _RESAMPLE_MARGIN_S) * info.samplerate))
    data, sr = sf.read(str(path), start=first, frames=count, dtype="float32", always_2d=True)
    mono = resample(data.mean(axis=1), sr, sample_rate)
    skip = int(round(lead * sample_rate))
    n = int(round(duration_s * sample_rate))
    out = np.zeros(n, dtype=np.float32)
    seg = mono[skip : skip + n]
    out[: len(seg)] = seg
    return out


def quantize_pcm16(audio: np.ndarray) -> np.ndarray:
    """Float audio -> int16 samples, clipping at full scale: exactly what the FLAC column stores."""
    return np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)


def encode_flac(pcm16: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Lossless FLAC bytes of int16 mono samples."""
    buf = io.BytesIO()
    sf.write(buf, pcm16, sample_rate, format="FLAC", subtype="PCM_16")
    return buf.getvalue()


def decode_flac(data: bytes) -> tuple[np.ndarray, int]:
    """FLAC bytes -> (float32 mono samples in [-1, 1), sample rate)."""
    audio, sr = sf.read(io.BytesIO(data), dtype="float32")
    return audio, sr


def pcm16_to_float(pcm16: np.ndarray) -> np.ndarray:
    """int16 samples -> float32, scaled as soundfile decodes them."""
    return pcm16.astype(np.float32) / 32768.0
