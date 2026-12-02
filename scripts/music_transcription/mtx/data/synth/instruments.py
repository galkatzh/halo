"""Numpy instrument families: additive, subtractive, FM, plucked string (Karplus-Strong) and wavetable.

Each family is a frozen dataclass of timbre parameters drawn per track by `sample(rng)`; `render_note` returns one
note's audio from its onset, release tail included. Every family keeps the labelled pitch as the lowest partial,
and band-limits below `NYQUIST_GUARD * sr`, so a render never adds a sub-octave or an aliased tone.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import ClassVar

import numpy as np
from scipy.signal import lfilter

from mtx.data.audio import resample

NYQUIST_GUARD = 0.45
TABLE_SIZE = 4096
MAX_NOTE_S = 6.0  # longest rendered note, release included
FM_OVERSAMPLE = 4
PLUCK_MIN_PERIOD = 32  # samples per period below which a string renders oversampled: the loop low-pass eats f0
_T60 = 6.908  # ln(1000): an amplitude falls by 60 dB over one "T60" time


def midi_to_hz(pitch: float) -> float:
    return 440.0 * 2.0 ** ((pitch - 69.0) / 12.0)


def build_adsr(
    n: int, sr: int, attack_s: float, decay_s: float, sustain: float, release_s: float, gate_s: float
) -> np.ndarray:
    """Linear attack, exponential decay (60 dB per `decay_s`) to `sustain`, exponential release after the gate."""
    t = np.arange(n) / sr
    attack_s = max(attack_s, 1e-3)

    def held(x: np.ndarray) -> np.ndarray:
        decayed = sustain + (1.0 - sustain) * np.exp(-_T60 * np.maximum(x - attack_s, 0.0) / max(decay_s, 1e-3))
        return np.where(x < attack_s, x / attack_s, decayed)

    env = held(t)
    after = t >= gate_s
    gate_level = float(held(np.array([gate_s]))[0])
    env[after] = gate_level * np.exp(-_T60 * (t[after] - gate_s) / max(release_s, 1e-3))
    return env


def build_harmonic_table(amps: np.ndarray, phases: np.ndarray | None = None) -> np.ndarray:
    """One cycle of a waveform whose harmonic k+1 has amplitude `amps[k]`."""
    spec = np.zeros(TABLE_SIZE // 2 + 1, dtype=complex)
    n = min(len(amps), TABLE_SIZE // 2 - 1)
    ph = np.zeros(n) if phases is None else phases[:n]
    spec[1 : n + 1] = amps[:n] * np.exp(1j * (ph - np.pi / 2))
    return np.fft.irfft(spec, n=TABLE_SIZE) * (TABLE_SIZE / 2)


def oscillate(table: np.ndarray, freq_hz: np.ndarray | float, n: int, sr: int, phase0: float = 0.0) -> np.ndarray:
    """Read a single-cycle `table` at `freq_hz` (scalar or per sample) with linear interpolation."""
    phase = (phase0 + np.cumsum(np.broadcast_to(np.asarray(freq_hz, dtype=float), (n,))) / sr) % 1.0
    pos = phase * TABLE_SIZE
    i0 = pos.astype(np.int64) % TABLE_SIZE
    frac = pos - np.floor(pos)
    return table[i0] * (1.0 - frac) + table[(i0 + 1) % TABLE_SIZE] * frac


def resolve_n_harmonics(f0: float, sr: int, headroom: float = 1.0) -> int:
    return max(1, int(NYQUIST_GUARD * sr / (f0 * headroom)))


def _note_length(sr: int, *limits_s: float) -> int:
    return max(1, int(min(MAX_NOTE_S, *limits_s) * sr))


def _vibrato(n: int, sr: int, rate_hz: float, depth_cents: float, rng: np.random.Generator) -> np.ndarray:
    if depth_cents <= 0:
        return np.ones(n)
    t = np.arange(n) / sr
    return 2.0 ** (depth_cents / 1200.0 * np.sin(2 * np.pi * rate_hz * t + rng.uniform(0, 2 * np.pi)))


class InstrumentBase(ABC):
    """A timbre family: parameters drawn per track, notes rendered one at a time."""

    family: ClassVar[str]

    @classmethod
    @abstractmethod
    def sample(cls, rng: np.random.Generator) -> InstrumentBase:
        """Random timbre parameters of this family."""

    @abstractmethod
    def render_note(self, pitch: int, velocity: int, gate_s: float, sr: int, rng: np.random.Generator) -> np.ndarray:
        """Audio of one note from its onset; `gate_s` is the held duration, the release tail follows it."""

    def describe(self) -> dict:
        return {"family": self.family, **asdict(self)}


@dataclass(frozen=True)
class AdditiveTone(InstrumentBase):
    """Sum of partials with a random spectrum, stiff-string inharmonicity and per-partial decay (piano/bell-like)."""

    family: ClassVar[str] = "additive"
    spectrum_db: tuple[float, ...]
    inharmonicity: float  # B at middle C; grows with pitch
    decay_s: float  # T60 of the first partial at middle C
    partial_decay_exp: float  # partial k decays k**exp times faster
    attack_s: float
    sustain: float  # 0: struck, decays while held
    release_s: float
    brightness_per_velocity_db: float

    @classmethod
    def sample(cls, rng: np.random.Generator) -> AdditiveTone:
        n = int(rng.integers(6, 33))
        k = np.arange(1, n + 1)
        tilt = rng.uniform(-14, -2) * np.log2(k)
        odd_even = np.where(k % 2 == 0, rng.uniform(-12, 0), 0.0)
        spectrum = tilt + odd_even + rng.normal(0, rng.uniform(0, 8), n)
        spectrum[0] = max(spectrum[0], float(spectrum.max()) - 6.0)  # the labelled partial stays prominent
        struck = rng.random() < 0.7
        return cls(
            spectrum_db=tuple(np.round(spectrum - spectrum.max(), 2).tolist()),
            inharmonicity=float(10 ** rng.uniform(-5.5, -3.0)) if rng.random() < 0.8 else 0.0,
            decay_s=float(rng.uniform(0.8, 10.0)),
            partial_decay_exp=float(rng.uniform(0.2, 1.2)),
            attack_s=float(rng.uniform(0.001, 0.01) if struck else rng.uniform(0.005, 0.15)),
            sustain=0.0 if struck else float(rng.uniform(0.3, 0.9)),
            release_s=float(rng.uniform(0.05, 0.6)),
            brightness_per_velocity_db=float(rng.uniform(0, 10)),
        )

    def render_note(self, pitch: int, velocity: int, gate_s: float, sr: int, rng: np.random.Generator) -> np.ndarray:
        f0 = midi_to_hz(pitch)
        b = min(self.inharmonicity * 2.0 ** ((pitch - 60) / 12.0), 0.01)
        k = np.arange(1, len(self.spectrum_db) + 1)
        freqs = f0 * k * np.sqrt(1 + b * k**2) / np.sqrt(1 + b)
        keep = freqs < NYQUIST_GUARD * sr
        k, freqs = k[keep], freqs[keep]
        tilt = self.brightness_per_velocity_db * (velocity - 64) / 64 * np.log2(k)
        amps = 10 ** ((np.array(self.spectrum_db)[keep] + tilt) / 20)
        amps /= np.sqrt(np.sum(amps**2))
        t60 = self.decay_s * 2.0 ** (-(pitch - 60) / 24.0)
        held = self.sustain > 0
        n = _note_length(sr, gate_s + self.release_s, MAX_NOTE_S if held else t60)
        t = np.arange(n) / sr
        # A struck note decays from every partial; a held one keeps its first partial and lets the upper ones fade.
        rates = (k**self.partial_decay_exp - float(held)) * _T60 / t60
        out = np.zeros(n)
        for a, f, rate in zip(amps, freqs, rates, strict=True):
            out += a * np.exp(-rate * t) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        sustain = self.sustain if held else 1.0
        return out * build_adsr(n, sr, self.attack_s, t60, sustain, self.release_s, gate_s)


@dataclass(frozen=True)
class SubtractiveTone(InstrumentBase):
    """Band-limited oscillators through a resonant low-pass with its own envelope."""

    family: ClassVar[str] = "subtractive"
    waveform: str  # saw, square, pulse, triangle
    pulse_width: float
    detune_cents: float  # second oscillator
    osc2_mix: float
    noise_mix: float
    cutoff_harmonic: float  # resting cutoff as a multiple of f0
    env_octaves: float  # filter envelope depth
    filter_decay_s: float
    resonance_q: float
    attack_s: float
    decay_s: float
    sustain: float
    release_s: float
    vibrato_cents: float
    vibrato_hz: float

    @classmethod
    def sample(cls, rng: np.random.Generator) -> SubtractiveTone:
        return cls(
            waveform=str(rng.choice(["saw", "square", "pulse", "triangle"])),
            pulse_width=float(rng.uniform(0.1, 0.5)),
            detune_cents=float(rng.uniform(-20, 20)),
            osc2_mix=float(rng.uniform(0, 0.6)),
            noise_mix=float(rng.uniform(0, 0.05)),
            cutoff_harmonic=float(2 ** rng.uniform(0.5, 4.5)),
            env_octaves=float(rng.uniform(0, 4)),
            filter_decay_s=float(rng.uniform(0.05, 1.5)),
            resonance_q=float(rng.uniform(0.5, 5)),
            attack_s=float(rng.uniform(0.002, 0.2)),
            decay_s=float(rng.uniform(0.1, 2.0)),
            sustain=float(rng.uniform(0.2, 1.0)),
            release_s=float(rng.uniform(0.03, 0.8)),
            vibrato_cents=float(rng.uniform(0, 20)) if rng.random() < 0.3 else 0.0,
            vibrato_hz=float(rng.uniform(4, 7)),
        )

    def _amps(self, n: int) -> np.ndarray:
        k = np.arange(1, n + 1)
        if self.waveform == "saw":
            return 1.0 / k
        if self.waveform == "square":
            return np.where(k % 2 == 1, 1.0 / k, 0.0)
        if self.waveform == "pulse":
            return np.sin(np.pi * k * self.pulse_width) / k
        return np.where(k % 2 == 1, (-1.0) ** ((k - 1) // 2) / k**2, 0.0)

    def render_note(self, pitch: int, velocity: int, gate_s: float, sr: int, rng: np.random.Generator) -> np.ndarray:
        f0 = midi_to_hz(pitch)
        n = _note_length(sr, gate_s + self.release_s)
        vib = _vibrato(n, sr, self.vibrato_hz, self.vibrato_cents, rng)
        headroom = 2.0 ** ((abs(self.detune_cents) + self.vibrato_cents) / 1200.0)
        table = build_harmonic_table(self._amps(resolve_n_harmonics(f0, sr, headroom)))
        x = oscillate(table, f0 * vib, n, sr, rng.uniform())
        x += self.osc2_mix * oscillate(table, f0 * vib * 2 ** (self.detune_cents / 1200), n, sr, rng.uniform())
        x += self.noise_mix * rng.standard_normal(n)
        t = np.arange(n) / sr
        brightness = 2.0 ** ((velocity - 64) / 64)
        fenv = np.exp(-_T60 * t / self.filter_decay_s)
        cutoff = np.clip(
            f0 * self.cutoff_harmonic * brightness * 2.0 ** (self.env_octaves * fenv), 30.0, NYQUIST_GUARD * sr
        )
        y = _resonant_lowpass(x, cutoff, self.resonance_q, sr)
        return y * build_adsr(n, sr, self.attack_s, self.decay_s, self.sustain, self.release_s, gate_s)


def _resonant_lowpass(x: np.ndarray, cutoff_hz: np.ndarray, q: float, sr: int, block: int = 128) -> np.ndarray:
    """RBJ biquad low-pass whose cutoff follows `cutoff_hz`, updated once per block with the filter state kept."""
    y = np.empty_like(x)
    zi = np.zeros(2)
    for start in range(0, len(x), block):
        w0 = 2 * np.pi * float(cutoff_hz[start]) / sr
        alpha = np.sin(w0) / (2 * q)
        cos = np.cos(w0)
        b = np.array([(1 - cos) / 2, 1 - cos, (1 - cos) / 2])
        a = np.array([1 + alpha, -2 * cos, 1 - alpha])
        y[start : start + block], zi = lfilter(b / a[0], a / a[0], x[start : start + block], zi=zi)
    return y


# Modulator frequency ratios. Integers keep every sideband on a harmonic of f0. A single modulator may also take an
# inharmonic ratio >= 2, whose sidebands |1 - k * ratio| never fall under f0; two of them can (1 + 3.5 - 2 * 2.5).
_FM_RATIOS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 14.0)
_FM_RATIO_WEIGHTS = (6, 5, 3, 3, 2, 1, 1, 1, 1)
_FM_INHARMONIC_RATIOS = (2.5, 3.5, 4.2)
_FM_INHARMONIC_P = 0.2


@dataclass(frozen=True)
class FmTone(InstrumentBase):
    """Two to four sine operators; operator 0 is the carrier at f0."""

    family: ClassVar[str] = "fm"
    algorithm: str  # stack: 3 -> 2 -> 1 -> 0; parallel: every modulator -> 0
    ratios: tuple[float, ...]  # per modulator 1..n-1
    indices: tuple[float, ...]  # peak modulation index per modulator
    index_decay_s: tuple[float, ...]
    attack_s: float
    decay_s: float
    sustain: float
    release_s: float

    @classmethod
    def sample(cls, rng: np.random.Generator) -> FmTone:
        n_mod = int(rng.integers(1, 4))
        p = np.array(_FM_RATIO_WEIGHTS) / sum(_FM_RATIO_WEIGHTS)
        ratios = rng.choice(_FM_RATIOS, size=n_mod, p=p)
        if n_mod == 1 and rng.random() < _FM_INHARMONIC_P:
            ratios = rng.choice(_FM_INHARMONIC_RATIOS, size=1)
        return cls(
            algorithm=str(rng.choice(["stack", "parallel"])),
            ratios=tuple(float(r) for r in ratios),
            indices=tuple(float(i) for i in rng.uniform(0.2, 4.0, size=n_mod)),
            index_decay_s=tuple(float(d) for d in rng.uniform(0.05, 3.0, size=n_mod)),
            attack_s=float(rng.uniform(0.001, 0.1)),
            decay_s=float(rng.uniform(0.2, 4.0)),
            sustain=float(rng.uniform(0.0, 0.9)),
            release_s=float(rng.uniform(0.05, 0.8)),
        )

    def render_note(self, pitch: int, velocity: int, gate_s: float, sr: int, rng: np.random.Generator) -> np.ndarray:
        f0 = midi_to_hz(pitch)
        n = _note_length(sr, gate_s + self.release_s)
        osr = sr * FM_OVERSAMPLE
        t = np.arange(n * FM_OVERSAMPLE) / osr
        indices = self._capped_indices(f0, velocity, osr)
        mod = np.zeros(len(t))
        parallel = np.zeros(len(t))
        for ratio, index, decay in zip(self.ratios[::-1], indices[::-1], self.index_decay_s[::-1], strict=True):
            env = index * (0.3 + 0.7 * np.exp(-_T60 * t / decay))
            phase_in = mod if self.algorithm == "stack" else 0.0
            mod = env * np.sin(2 * np.pi * f0 * ratio * t + phase_in + rng.uniform(0, 2 * np.pi))
            parallel += mod
        carrier_in = mod if self.algorithm == "stack" else parallel
        y = resample(np.sin(2 * np.pi * f0 * t + carrier_in + rng.uniform(0, 2 * np.pi)), osr, sr)[:n]
        return y * build_adsr(len(y), sr, self.attack_s, self.decay_s, self.sustain, self.release_s, gate_s)

    def _capped_indices(self, f0: float, velocity: int, sr: int) -> list[float]:
        """Velocity-scaled indices, shrunk until the widest sideband (Carson) stays under the guard."""
        indices = [i * (0.5 + velocity / 127) for i in self.indices]
        top = f0 * max(self.ratios)
        for _ in range(40):
            # Peak frequency deviation each operator imposes on the next one down the chain.
            if self.algorithm == "parallel":
                deviation = sum(i * f0 * r for i, r in zip(indices, self.ratios, strict=True))
            else:
                deviation = 0.0
                for i, r in zip(indices[::-1], self.ratios[::-1], strict=True):
                    deviation = i * (f0 * r + deviation)
            if f0 + deviation + top <= NYQUIST_GUARD * sr:
                break
            indices = [i * 0.8 for i in indices]
        return indices


@dataclass(frozen=True)
class PluckedString(InstrumentBase):
    """Karplus-Strong string: a noise burst in a tuned feedback loop with a fractional-delay low-pass."""

    family: ClassVar[str] = "plucked"
    decay_s: float  # T60 at middle C
    brightness: float  # 0..1, excitation low-pass
    pick_position: float  # 0..0.5 of the string length
    release_s: float

    @classmethod
    def sample(cls, rng: np.random.Generator) -> PluckedString:
        return cls(
            decay_s=float(rng.uniform(0.8, 8.0)),
            brightness=float(rng.uniform(0.2, 1.0)),
            pick_position=float(rng.uniform(0.1, 0.45)),
            release_s=float(rng.uniform(0.03, 0.4)),
        )

    def render_note(self, pitch: int, velocity: int, gate_s: float, sr: int, rng: np.random.Generator) -> np.ndarray:
        f0 = midi_to_hz(pitch)
        oversample = int(np.clip(np.ceil(PLUCK_MIN_PERIOD * f0 / sr), 1, 8))
        osr = sr * oversample
        period = osr / f0
        # Loop delay at DC: N samples + 0.5 (two-tap average) + frac (linear interpolation) = the period.
        delay = max(1, int(period - 0.5))
        frac = float(np.clip(period - 0.5 - delay, 0.0, 1.0))
        t60 = self.decay_s * 2.0 ** (-(pitch - 60) / 24.0)
        gain = 10.0 ** (-3.0 / (t60 * f0))
        taps = gain * np.array([0.5 * (1 - frac), 0.5, 0.5 * frac])
        n = _note_length(sr, gate_s + self.release_s, t60)
        burst = rng.uniform(-1, 1, delay)
        smooth = 0.05 + 0.9 * (1 - self.brightness * (0.5 + velocity / 254))
        burst = lfilter([1 - smooth], [1, -smooth], burst)
        burst -= np.roll(burst, max(1, int(round(self.pick_position * delay))))
        x = np.zeros(n * oversample)
        x[: min(delay, len(x))] = burst[: min(delay, len(x))]
        y = resample(_feedback_comb(x, delay, taps), osr, sr)[:n]
        return y * build_adsr(len(y), sr, 0.0005, MAX_NOTE_S, 1.0, self.release_s, gate_s)


def _feedback_comb(x: np.ndarray, delay: int, taps: np.ndarray) -> np.ndarray:
    """y[i] = x[i] + taps . (y[i-delay], y[i-delay-1], y[i-delay-2])."""
    if delay < 64:
        a = np.zeros(delay + 3)
        a[0] = 1.0
        a[delay:] = -taps
        return lfilter([1.0], a, x)
    # A long loop is faster block by block: no sample of a block depends on another sample of the same block.
    pad = delay + 2
    buf = np.zeros(len(x) + pad)
    for s in range(0, len(x), delay):
        e = min(s + delay, len(x))
        lag = [buf[pad + s - delay - j : pad + e - delay - j] for j in range(3)]
        buf[pad + s : pad + e] = x[s:e] + taps[0] * lag[0] + taps[1] * lag[1] + taps[2] * lag[2]
    return buf[pad:]


_ORGAN_RATIOS = (1, 2, 3, 4, 5, 6, 8)  # drawbars from 8' up; no 16' or 5 1/3', which sound below the key


@dataclass(frozen=True)
class WavetableTone(InstrumentBase):
    """Supersaw (detuned band-limited saws), drawbar organ, or a crossfade between two random wavetables."""

    family: ClassVar[str] = "wavetable"
    kind: str  # supersaw, organ, morph
    voices: int
    detune_cents: float
    harmonics_a_db: tuple[float, ...]
    harmonics_b_db: tuple[float, ...]
    morph_s: float
    vibrato_cents: float
    vibrato_hz: float
    attack_s: float
    decay_s: float
    sustain: float
    release_s: float

    @classmethod
    def sample(cls, rng: np.random.Generator) -> WavetableTone:
        kind = str(rng.choice(["supersaw", "organ", "morph"]))

        def spectrum(n: int) -> tuple[float, ...]:
            db = rng.uniform(-12, -2) * np.log2(np.arange(1, n + 1)) + rng.normal(0, 6, n)
            db[0] = 0.0
            return tuple(np.round(db, 2).tolist())

        organ = kind == "organ"
        return cls(
            kind=kind,
            voices=int(rng.integers(3, 8)) if kind == "supersaw" else 1,
            detune_cents=float(rng.uniform(5, 25)),
            harmonics_a_db=tuple(rng.choice([-60, -24, -18, -12, -6, 0], size=7).astype(float).tolist())
            if organ
            else spectrum(int(rng.integers(8, 40))),
            harmonics_b_db=spectrum(int(rng.integers(8, 40))),
            morph_s=float(rng.uniform(0.1, 2.0)),
            vibrato_cents=float(rng.uniform(0, 25)) if rng.random() < 0.4 else 0.0,
            vibrato_hz=float(rng.uniform(4, 7)),
            attack_s=float(rng.uniform(0.002, 0.02) if organ else rng.uniform(0.002, 0.3)),
            decay_s=float(rng.uniform(0.2, 3.0)),
            sustain=float(rng.uniform(0.85, 1.0) if organ else rng.uniform(0.3, 1.0)),
            release_s=float(rng.uniform(0.02, 0.1) if organ else rng.uniform(0.05, 1.0)),
        )

    def render_note(self, pitch: int, velocity: int, gate_s: float, sr: int, rng: np.random.Generator) -> np.ndarray:
        f0 = midi_to_hz(pitch)
        n = _note_length(sr, gate_s + self.release_s)
        vib = _vibrato(n, sr, self.vibrato_hz, self.vibrato_cents, rng)
        headroom = 2.0 ** ((self.detune_cents + self.vibrato_cents) / 1200.0)
        n_harm = resolve_n_harmonics(f0, sr, headroom)
        if self.kind == "supersaw":
            table = build_harmonic_table(1.0 / np.arange(1, n_harm + 1))
            spread = np.linspace(-1, 1, self.voices) * self.detune_cents if self.voices > 1 else np.zeros(1)
            y = sum(oscillate(table, f0 * vib * 2 ** (c / 1200), n, sr, rng.uniform()) for c in spread) / self.voices
        elif self.kind == "organ":
            amps = np.zeros(n_harm)
            for ratio, db in zip(_ORGAN_RATIOS, self.harmonics_a_db, strict=True):
                if ratio <= n_harm:
                    amps[ratio - 1] = 10 ** (db / 20)
            amps[0] = max(amps[0], 0.25)
            y = oscillate(build_harmonic_table(amps), f0 * vib, n, sr, rng.uniform())
        else:
            phase = rng.uniform()
            tables = [
                build_harmonic_table(10 ** (np.array(h[:n_harm]) / 20))
                for h in (self.harmonics_a_db, self.harmonics_b_db)
            ]
            w = np.clip(np.arange(n) / (self.morph_s * sr), 0.0, 1.0)
            y = (1 - w) * oscillate(tables[0], f0 * vib, n, sr, phase) + w * oscillate(
                tables[1], f0 * vib, n, sr, phase
            )
        return y * build_adsr(n, sr, self.attack_s, self.decay_s, self.sustain, self.release_s, gate_s)


INSTRUMENTS: dict[str, type[InstrumentBase]] = {cls.family: cls for cls in InstrumentBase.__subclasses__()}
