"""Render a window of note tracks to mono audio: a renderer drawn per track, balanced gains, unlabelled drums."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from scipy.signal import butter, sosfilt

from mtx.data.sources.base import NoteEvent, Track
from mtx.data.synth.drums import DrumKit
from mtx.data.synth.fluid import FluidRenderer
from mtx.data.synth.instruments import INSTRUMENTS, MAX_NOTE_S, InstrumentBase

FLUIDSYNTH = "fluidsynth"
DRUMKIT = "drumkit"
PREROLL_S = 2.0  # rendered before the window so notes sounding into it carry their real tails
_NOTE_FADE_S = 0.02
_TRACK_RMS = 0.1
PITCHED_GAIN_DB = (-10.0, 0.0)
DRUM_GAIN_DB = (-18.0, -4.0)


def _velocity_gain(velocity: int) -> float:
    return (velocity / 127.0) ** 1.5


def _place(out: np.ndarray, audio: np.ndarray, offset: int) -> None:
    """Add `audio` into `out` starting at sample `offset`, which may be negative."""
    src = max(0, -offset)
    dst = max(0, offset)
    m = min(len(audio) - src, len(out) - dst)
    if m > 0:
        out[dst : dst + m] += audio[src : src + m]


def _fade_tail(audio: np.ndarray, sr: int) -> np.ndarray:
    m = min(len(audio), int(_NOTE_FADE_S * sr))
    audio[len(audio) - m :] *= np.linspace(1.0, 0.0, m)
    return audio


def render_instrument_track(
    instrument: InstrumentBase | DrumKit,
    notes: Sequence[NoteEvent],
    start_s: float,
    n: int,
    sr: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """`n` samples from `start_s` of `notes` played by a numpy instrument or drum kit."""
    out = np.zeros(n)
    for nt in notes:
        if isinstance(instrument, DrumKit):
            audio = instrument.render_hit(nt.pitch, nt.velocity, sr, rng)
        else:
            gate = max(nt.offset_s - nt.onset_s, 0.02)
            audio = instrument.render_note(nt.pitch, nt.velocity, gate, sr, rng) * _velocity_gain(nt.velocity)
        _place(out, _fade_tail(audio, sr), int(round((nt.onset_s - start_s) * sr)))
    return out


def _choose(weights: Mapping[str, float], rng: np.random.Generator) -> str:
    names = sorted(k for k, w in weights.items() if w > 0)
    p = np.array([weights[k] for k in names], dtype=float)
    return names[int(rng.choice(len(names), p=p / p.sum()))]


def _without_fluid(weights: Mapping[str, float]) -> dict[str, float]:
    rest = {k: w for k, w in weights.items() if k != FLUIDSYNTH and w > 0}
    return rest or dict.fromkeys(INSTRUMENTS, 1.0)


def render_window(
    tracks: Sequence[Track],
    start_s: float,
    duration_s: float,
    sr: int,
    rng: np.random.Generator,
    pitched_weights: Mapping[str, float],
    drum_weights: Mapping[str, float],
    fluid: FluidRenderer | None,
) -> tuple[np.ndarray, list[dict]]:
    """Mono audio of `[start_s - PREROLL_S, start_s + duration_s)` and one record per track for the `render` JSON.

    Each track draws its renderer from the weights: `fluidsynth` (a random listed SoundFont defining the track's program),
    a numpy family from `INSTRUMENTS`, or for drums `drumkit`. Tracks are balanced by RMS over the whole buffer (over
    the window alone, a track that mostly plays in the pre-roll would get a huge gain), then given a random gain. Notes
    that end before the buffer are left out, since a track of release tails alone would be balanced up to full level.
    The caller applies effects to the whole buffer and crops the pre-roll afterwards.
    """
    t0 = start_s - PREROLL_S
    end = start_s + duration_s
    n = int(round((end - t0) * sr))
    mix = np.zeros(n)
    records = []
    for index, track in enumerate(tracks):
        notes = [nt for nt in track.notes if nt.onset_s < end and min(nt.offset_s, nt.onset_s + MAX_NOTE_S) > t0]
        if not notes:
            continue
        renderer = _choose(drum_weights if track.is_drum else pitched_weights, rng)
        record: dict = {"track": index, "name": track.name, "is_drum": track.is_drum, "program": track.program}
        if renderer == FLUIDSYNTH:
            if fluid is None:
                raise ValueError("the mix asks for fluidsynth renders but lists no SoundFonts")
            soundfonts = fluid.find_soundfonts_with(track.program, track.is_drum)
            if not soundfonts:
                # No listed SoundFont defines this preset (an odd drum kit, say): the numpy fallback is recorded.
                renderer = DRUMKIT if track.is_drum else _choose(_without_fluid(pitched_weights), rng)
        if renderer == FLUIDSYNTH:
            soundfont = soundfonts[int(rng.integers(len(soundfonts)))]
            audio = fluid.render_track(soundfont, track.program, track.is_drum, notes, t0, n, sr)
            record["params"] = {
                "family": FLUIDSYNTH,
                "soundfont": soundfont,
                "license": fluid.soundfonts[soundfont].license,
            }
        else:
            instrument = DrumKit.sample(rng) if renderer == DRUMKIT else INSTRUMENTS[renderer].sample(rng)
            audio = render_instrument_track(instrument, notes, t0, n, sr, rng)
            record["params"] = instrument.describe()
        rms = float(np.sqrt(np.mean(audio**2)))
        if rms < 1e-6:
            continue
        gain_db = float(rng.uniform(*(DRUM_GAIN_DB if track.is_drum else PITCHED_GAIN_DB)))
        mix += audio * (_TRACK_RMS * 10 ** (gain_db / 20) / rms)
        records.append({**record, "renderer": renderer, "gain_db": round(gain_db, 2), "n_notes": len(notes)})
    # Sub-audio offsets (an FM sideband at 0 Hz, an envelope thump) would otherwise reach the lowest CQT bins.
    mix = sosfilt(butter(1, 20.0, btype="highpass", fs=sr, output="sos"), mix)
    return mix.astype(np.float32), records
