"""A numpy drum kit for General MIDI percussion keys: unlabelled distractors under the pitched tracks."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.signal import butter, sosfilt

_KICKS = frozenset({35, 36})
_SNARES = frozenset({37, 38, 39, 40})
_HATS = frozenset({42, 44, 46})
_TOMS = (41, 43, 45, 47, 48, 50)
_CYMBALS = frozenset({49, 51, 52, 53, 55, 57, 59})


@dataclass(frozen=True)
class DrumKit:
    kick_hz: float
    kick_decay_s: float
    snare_hz: float
    snare_decay_s: float
    snare_noise: float
    hat_decay_s: float
    cymbal_decay_s: float
    tom_low_hz: float
    tom_decay_s: float

    @classmethod
    def sample(cls, rng: np.random.Generator) -> DrumKit:
        return cls(
            kick_hz=float(rng.uniform(40, 70)),
            kick_decay_s=float(rng.uniform(0.15, 0.6)),
            snare_hz=float(rng.uniform(150, 260)),
            snare_decay_s=float(rng.uniform(0.1, 0.35)),
            snare_noise=float(rng.uniform(0.4, 0.9)),
            hat_decay_s=float(rng.uniform(0.03, 0.4)),
            cymbal_decay_s=float(rng.uniform(0.8, 3.0)),
            tom_low_hz=float(rng.uniform(70, 110)),
            tom_decay_s=float(rng.uniform(0.2, 0.6)),
        )

    def describe(self) -> dict:
        return {"family": "drumkit", **asdict(self)}

    def render_hit(self, key: int, velocity: int, sr: int, rng: np.random.Generator) -> np.ndarray:
        """One hit of GM percussion key `key`; keys outside the kit's groups render as a short filtered click."""
        if key in _KICKS:
            return self._swept_sine(self.kick_hz, 3.0, self.kick_decay_s, sr) * (velocity / 127)
        if key in _SNARES:
            noise = self._noise(rng, self.snare_decay_s, sr, 1000.0, 7000.0)
            tone = self._swept_sine(self.snare_hz, 1.5, self.snare_decay_s * 0.6, sr)
            tone = np.pad(tone, (0, len(noise) - len(tone)))
            return ((1 - self.snare_noise) * tone + self.snare_noise * noise) * (velocity / 127)
        if key in _HATS:
            decay = self.hat_decay_s * (3.0 if key == 46 else 1.0)
            return self._noise(rng, decay, sr, 6000.0, 7800.0) * (velocity / 127)
        if key in _CYMBALS:
            return self._noise(rng, self.cymbal_decay_s, sr, 3000.0, 7800.0) * (velocity / 127)
        if key in _TOMS:
            hz = self.tom_low_hz * 2 ** (_TOMS.index(key) / 4)
            return self._swept_sine(hz, 1.6, self.tom_decay_s, sr) * (velocity / 127)
        center = 400.0 + 6000.0 * ((key * 37) % 61) / 61
        return self._noise(rng, 0.08, sr, center * 0.7, min(center * 1.3, 7800.0)) * (velocity / 127)

    @staticmethod
    def _swept_sine(hz: float, sweep: float, decay_s: float, sr: int) -> np.ndarray:
        t = np.arange(int(decay_s * sr)) / sr
        freq = hz * (1 + (sweep - 1) * np.exp(-t / 0.02))
        return np.sin(2 * np.pi * np.cumsum(freq) / sr) * np.exp(-6.9 * t / decay_s)

    @staticmethod
    def _noise(rng: np.random.Generator, decay_s: float, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
        n = int(decay_s * sr)
        sos = butter(2, [low_hz, high_hz], btype="bandpass", fs=sr, output="sos")
        return sosfilt(sos, rng.standard_normal(n)) * np.exp(-6.9 * np.arange(n) / (decay_s * sr))
