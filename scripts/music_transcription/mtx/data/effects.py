"""The randomized effects chain: EQ, filters, drive, dynamics, modulation, delay, rooms, codecs, noise, clipping.

`EFFECTS` holds every probability and parameter range per tier, in chain order. `sample_chain` draws a chain from
a clip's generator and returns it as JSON-ready records; `apply_chain` replays a record exactly, so the `render`
column alone reproduces a clip's audio from its dry render.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Literal, get_args

import numpy as np
import pedalboard as pb
from scipy.signal import fftconvolve

from mtx.data.rooms import RoomBank
from mtx.data.seeding import build_rng

Tier = Literal["clean", "light", "heavy"]
TIERS: tuple[Tier, ...] = get_args(Tier)

# A parameter range: ("uniform", lo, hi), ("log", lo, hi) for log-uniform, or ("choice", (options...)).
Range = tuple
# effect -> tier -> (probability, {param: range}). Chain order is the dict order. "clean" applies nothing.
EFFECTS: dict[str, dict[str, tuple[float, dict[str, Range]]]] = {
    "eq": {
        "light": (
            0.5,
            {
                "low_db": ("uniform", -8, 8),
                "low_hz": ("log", 80, 400),
                "high_db": ("uniform", -8, 8),
                "high_hz": ("log", 2000, 6000),
                "peak_db": ("uniform", -8, 8),
                "peak_hz": ("log", 200, 5000),
                "peak_q": ("log", 0.5, 4),
            },
        ),
        "heavy": (
            0.8,
            {
                "low_db": ("uniform", -15, 15),
                "low_hz": ("log", 80, 400),
                "high_db": ("uniform", -15, 12),
                "high_hz": ("log", 2000, 6000),
                "peak_db": ("uniform", -12, 12),
                "peak_hz": ("log", 200, 5000),
                "peak_q": ("log", 0.5, 6),
            },
        ),
    },
    "filter": {
        "light": (0.15, {"lowpass_hz": ("log", 3500, 7500), "highpass_hz": ("log", 30, 200)}),
        "heavy": (0.35, {"lowpass_hz": ("log", 1800, 7500), "highpass_hz": ("log", 30, 450)}),
    },
    "distortion": {
        "light": (0.05, {"drive_db": ("uniform", 4, 14)}),
        "heavy": (0.25, {"drive_db": ("uniform", 8, 30)}),
    },
    "bitcrush": {
        "heavy": (0.08, {"bit_depth": ("uniform", 6, 11)}),
    },
    "compressor": {
        "light": (
            0.3,
            {
                "threshold_db": ("uniform", -24, -8),
                "ratio": ("log", 1.5, 4),
                "attack_ms": ("log", 2, 30),
                "release_ms": ("log", 50, 400),
            },
        ),
        "heavy": (
            0.5,
            {
                "threshold_db": ("uniform", -36, -12),
                "ratio": ("log", 2, 20),
                "attack_ms": ("log", 0.5, 30),
                "release_ms": ("log", 30, 400),
            },
        ),
    },
    "chorus": {
        "light": (
            0.08,
            {
                "rate_hz": ("log", 0.2, 2),
                "depth": ("uniform", 0.05, 0.3),
                "centre_delay_ms": ("uniform", 4, 12),
                "feedback": ("uniform", 0, 0.2),
                "mix": ("uniform", 0.15, 0.4),
            },
        ),
        "heavy": (
            0.25,
            {
                "rate_hz": ("log", 0.2, 4),
                "depth": ("uniform", 0.1, 0.5),
                "centre_delay_ms": ("uniform", 3, 15),
                "feedback": ("uniform", 0, 0.4),
                "mix": ("uniform", 0.2, 0.6),
            },
        ),
    },
    "phaser": {
        "light": (
            0.05,
            {
                "rate_hz": ("log", 0.1, 1.5),
                "depth": ("uniform", 0.2, 0.6),
                "centre_frequency_hz": ("log", 300, 2000),
                "feedback": ("uniform", 0, 0.4),
                "mix": ("uniform", 0.2, 0.5),
            },
        ),
        "heavy": (
            0.2,
            {
                "rate_hz": ("log", 0.1, 3),
                "depth": ("uniform", 0.2, 0.9),
                "centre_frequency_hz": ("log", 200, 3000),
                "feedback": ("uniform", 0, 0.7),
                "mix": ("uniform", 0.2, 0.7),
            },
        ),
    },
    "delay": {
        "light": (
            0.05,
            {"delay_seconds": ("uniform", 0.08, 0.5), "feedback": ("uniform", 0, 0.25), "mix": ("uniform", 0.05, 0.2)},
        ),
        "heavy": (
            0.2,
            {"delay_seconds": ("uniform", 0.06, 0.7), "feedback": ("uniform", 0, 0.45), "mix": ("uniform", 0.1, 0.35)},
        ),
    },
    "room": {
        "light": (0.4, {"wet": ("uniform", 0.15, 0.6)}),
        "heavy": (0.6, {"wet": ("uniform", 0.3, 0.95)}),
    },
    "reverb": {
        "light": (
            0.15,
            {
                "room_size": ("uniform", 0.1, 0.7),
                "damping": ("uniform", 0.3, 0.9),
                "wet_level": ("uniform", 0.05, 0.3),
                "dry_level": ("uniform", 0.6, 1.0),
            },
        ),
        "heavy": (
            0.3,
            {
                "room_size": ("uniform", 0.2, 0.95),
                "damping": ("uniform", 0.1, 0.9),
                "wet_level": ("uniform", 0.1, 0.5),
                "dry_level": ("uniform", 0.4, 1.0),
            },
        ),
    },
    "codec": {
        "light": (0.1, {"kind": ("choice", ("mp3",)), "vbr_quality": ("uniform", 2, 6)}),
        "heavy": (0.35, {"kind": ("choice", ("mp3", "mp3", "mp3", "gsm")), "vbr_quality": ("uniform", 4, 9.5)}),
    },
    "noise": {
        "light": (0.3, {"color": ("choice", ("white", "pink", "brown")), "snr_db": ("uniform", 30, 50)}),
        "heavy": (0.7, {"color": ("choice", ("white", "pink", "brown")), "snr_db": ("uniform", 6, 30)}),
    },
    "hum": {
        "light": (
            0.05,
            {
                "base_hz": ("choice", (50.0, 60.0)),
                "harmonics": ("choice", (1, 3, 5, 8)),
                "snr_db": ("uniform", 25, 45),
            },
        ),
        "heavy": (
            0.2,
            {
                "base_hz": ("choice", (50.0, 60.0)),
                "harmonics": ("choice", (1, 3, 5, 8)),
                "snr_db": ("uniform", 12, 30),
            },
        ),
    },
    "clip": {
        "heavy": (0.15, {"drive_db": ("uniform", 2, 12)}),
    },
}
# Peak level the finished clip is normalized to, in dBFS.
OUTPUT_PEAK_DB = (-6.0, -0.5)


def _draw(rng: np.random.Generator, spec: Range) -> float | str | int:
    kind = spec[0]
    if kind == "uniform":
        return round(float(rng.uniform(spec[1], spec[2])), 4)
    if kind == "log":
        return round(float(np.exp(rng.uniform(np.log(spec[1]), np.log(spec[2])))), 4)
    if kind == "choice":
        options = spec[1]
        return options[int(rng.integers(len(options)))]
    raise ValueError(f"unknown range kind {kind!r}")


def sample_chain(tier: Tier, rng: np.random.Generator, rooms: RoomBank | None) -> list[dict]:
    """A random chain for `tier`: one `{"name", "params"}` record per effect that fired, in chain order."""
    chain = []
    for name, tiers in EFFECTS.items():
        if tier not in tiers:
            continue
        probability, ranges = tiers[tier]
        if rng.random() >= probability:
            continue
        params = {k: _draw(rng, spec) for k, spec in ranges.items()}
        if name == "room":
            if rooms is None:
                raise ValueError(f"tier {tier!r} draws room impulse responses but no room bank was loaded (--rooms)")
            index = int(rng.integers(len(rooms)))
            params.update(ir=index, ir_id=rooms.meta[index]["id"], ir_license=rooms.meta[index]["license"])
        params["seed"] = int(rng.integers(2**31))
        chain.append({"name": name, "params": params})
    chain.append({"name": "normalize", "params": {"peak_db": _draw(rng, ("uniform", *OUTPUT_PEAK_DB))}})
    return chain


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2))) + 1e-12


def _colored_noise(n: int, color: str, rng: np.random.Generator) -> np.ndarray:
    white = rng.standard_normal(n)
    if color == "white":
        return white
    exponent = {"pink": 0.5, "brown": 1.0}[color]
    spec = np.fft.rfft(white)
    freqs = np.maximum(np.fft.rfftfreq(n), 1.0 / n)
    return np.fft.irfft(spec / freqs**exponent, n)


# Effects that are one pedalboard plugin (or a fixed chain of them), built from their parameters.
_PLUGINS: dict[str, Callable[[Mapping], pb.Plugin]] = {
    "eq": lambda p: pb.Pedalboard(
        [
            pb.LowShelfFilter(cutoff_frequency_hz=p["low_hz"], gain_db=p["low_db"]),
            pb.HighShelfFilter(cutoff_frequency_hz=p["high_hz"], gain_db=p["high_db"]),
            pb.PeakFilter(cutoff_frequency_hz=p["peak_hz"], gain_db=p["peak_db"], q=p["peak_q"]),
        ]
    ),
    "filter": lambda p: pb.Pedalboard([pb.HighpassFilter(p["highpass_hz"]), pb.LowpassFilter(p["lowpass_hz"])]),
    "distortion": lambda p: pb.Distortion(drive_db=p["drive_db"]),
    "bitcrush": lambda p: pb.Bitcrush(bit_depth=p["bit_depth"]),
    "compressor": lambda p: pb.Compressor(p["threshold_db"], p["ratio"], p["attack_ms"], p["release_ms"]),
    "chorus": lambda p: pb.Chorus(p["rate_hz"], p["depth"], p["centre_delay_ms"], p["feedback"], p["mix"]),
    "phaser": lambda p: pb.Phaser(p["rate_hz"], p["depth"], p["centre_frequency_hz"], p["feedback"], p["mix"]),
    "delay": lambda p: pb.Delay(p["delay_seconds"], p["feedback"], p["mix"]),
    "reverb": lambda p: pb.Reverb(
        room_size=p["room_size"], damping=p["damping"], wet_level=p["wet_level"], dry_level=p["dry_level"], width=1.0
    ),
}


def _apply_effect(name: str, p: Mapping, x: np.ndarray, sr: int, rooms: RoomBank | None, lead: int) -> np.ndarray:
    if name in _PLUGINS:
        return _PLUGINS[name](p)(x.astype(np.float32), sr)
    rng = build_rng("effect", name, p.get("seed", 0))
    if name == "room":
        if rooms is None or rooms.meta[p["ir"]]["id"] != p["ir_id"]:
            raise ValueError(f"room impulse response {p['ir_id']!r} is not at index {p['ir']} of the loaded bank")
        wet = fftconvolve(x, rooms.get_ir(p["ir"]))[: len(x)]
        return (1 - p["wet"]) * x + p["wet"] * wet * (_rms(x) / _rms(wet))
    if name == "codec":
        # The encoders clip at full scale, so they see the signal at a fixed peak and the level is restored after.
        peak = float(np.abs(x).max()) + 1e-12
        plugin = pb.MP3Compressor(p["vbr_quality"]) if p["kind"] == "mp3" else pb.GSMFullRateCompressor()
        return plugin((x * (0.9 / peak)).astype(np.float32), sr) * (peak / 0.9)
    if name == "noise":
        noise = _colored_noise(len(x), p["color"], rng)
        return x + noise * (_rms(x) / _rms(noise)) * 10 ** (-p["snr_db"] / 20)
    if name == "hum":
        t = np.arange(len(x)) / sr
        k = np.arange(1, p["harmonics"] + 1)[:, None]
        hum = (np.sin(2 * np.pi * p["base_hz"] * k * t + rng.uniform(0, 2 * np.pi, (len(k), 1))) / k).sum(axis=0)
        return x + hum * (_rms(x) / _rms(hum)) * 10 ** (-p["snr_db"] / 20)
    if name == "clip":
        peak = float(np.abs(x).max()) + 1e-12
        return np.clip(x / peak * 10 ** (p["drive_db"] / 20), -1.0, 1.0)
    if name == "normalize":
        return x * (10 ** (p["peak_db"] / 20) / (float(np.abs(x[lead:]).max()) + 1e-12))
    raise ValueError(f"unknown effect {name!r}")


def apply_chain(audio: np.ndarray, sr: int, chain: list[dict], rooms: RoomBank | None, lead: int = 0) -> np.ndarray:
    """Run a chain from `sample_chain` (or a stored `render` record) over mono audio; deterministic.

    `normalize` sets the peak of the audio after its first `lead` samples: the pre-roll the caller crops, whose level
    must not decide the window's.
    """
    x = audio.astype(np.float64)
    for effect in chain:
        y = _apply_effect(effect["name"], effect["params"], x, sr, rooms, lead)
        x = np.asarray(y, dtype=np.float64).reshape(-1)
    return x.astype(np.float32)
