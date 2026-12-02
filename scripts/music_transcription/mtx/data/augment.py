"""MIDI-level augmentation of note tracks: transposition, time stretch, velocity and program changes."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from mtx.data.mix import AugmentConfig
from mtx.data.sources.base import Track
from mtx.fmt import MIDI_MAX, MIDI_MIN

# GM programs 112-127 are percussive and sound effects: a pitched part never moves there.
_MAX_RANDOM_PROGRAM = 111


def augment_tracks(tracks: list[Track], rng: np.random.Generator, cfg: AugmentConfig) -> tuple[list[Track], dict]:
    """Augmented copies of `tracks` and a record of what was drawn; drums keep their keys.

    The transposition shrinks toward 0 until every pitched note stays inside the piano range.
    """
    pitched = [n.pitch for t in tracks if not t.is_drum for n in t.notes]
    shift = int(rng.integers(cfg.transpose[0], cfg.transpose[1] + 1))
    if pitched:
        shift = int(np.clip(shift, MIDI_MIN - min(pitched), MIDI_MAX - max(pitched)))
    stretch = float(rng.uniform(*cfg.stretch))
    scale = float(rng.uniform(*cfg.velocity_scale))
    programs = {}
    out = []
    for i, track in enumerate(tracks):
        program = track.program
        if not track.is_drum and rng.random() < cfg.program_p:
            program = int(rng.integers(_MAX_RANDOM_PROGRAM + 1))
            programs[i] = program
        jitter = rng.normal(0.0, cfg.velocity_jitter, len(track.notes))
        notes = tuple(
            replace(
                n,
                onset_s=n.onset_s * stretch,
                offset_s=n.offset_s * stretch,
                pitch=n.pitch if track.is_drum else n.pitch + shift,
                velocity=int(np.clip(round(n.velocity * scale + j), 1, 127)),
                program=program,
            )
            for n, j in zip(track.notes, jitter, strict=True)
        )
        out.append(replace(track, program=program, notes=notes))
    record = {
        "transpose": shift,
        "stretch": round(stretch, 4),
        "velocity_scale": round(scale, 4),
        "programs": programs,
    }
    return out, record
