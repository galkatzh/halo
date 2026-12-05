"""The mix config of a build: clips per source and split, renderer weights, effects tiers and augmentation.

A mix is a JSON file (see `mixes/*.json`). Source sections override the top-level `renderers` and `augment`;
a top-level `features` section overrides DSP parameters of `mtx.data.features.FEATURES` for the whole build, and
`exclude` names finished builds whose windows this one leaves out (an eval set of windows nothing has seen).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path

from mtx.data.effects import TIERS, Tier
from mtx.data.features import FEATURES, FeatureConfig
from mtx.data.sources.base import SPLITS, Split
from mtx.data.synth.instruments import INSTRUMENTS
from mtx.data.synth.mixdown import DRUMKIT, FLUIDSYNTH

# 125 frames: with top-K 8, ~95% of prompts fit 6,000 tokens and answers 1,500 (`mtx.data.feature_sweep`).
DEFAULT_WINDOW_S = 5.0
# The clip table's audio is stored at one rate, so the features' sample rate is not a mix setting.
TUNABLE_FEATURES = frozenset(f.name for f in fields(FeatureConfig)) - {"sample_rate"}


@dataclass(frozen=True)
class AugmentConfig:
    """MIDI-level augmentation, applied to train-split renders only."""

    transpose: tuple[int, int] = (-5, 6)  # semitones, inclusive
    stretch: tuple[float, float] = (0.85, 1.2)  # time multiplier
    velocity_scale: tuple[float, float] = (0.6, 1.3)
    velocity_jitter: float = 8.0
    program_p: float = 0.3  # chance that a pitched track gets a random GM program


@dataclass(frozen=True)
class RendererWeights:
    pitched: dict[str, float]
    drums: dict[str, float]


@dataclass(frozen=True)
class SourceMix:
    clips: dict[Split, int]
    effects: dict[Tier, float]
    renderers: RendererWeights
    augment: AugmentConfig
    options: dict = field(default_factory=dict)  # constructor options of the source


@dataclass(frozen=True)
class Mix:
    name: str
    seed: int
    window_s: float
    sources: dict[str, SourceMix]
    soundfonts: tuple[str, ...] = ()  # SoundFont assets fluidsynth renders draw from
    features: FeatureConfig = FEATURES
    exclude: tuple[str, ...] = ()  # builds under <data-root>/clips: a window overlapping one of their clips is skipped

    @property
    def uses_fluidsynth(self) -> bool:
        return any(
            sm.renderers.pitched.get(FLUIDSYNTH, 0) + sm.renderers.drums.get(FLUIDSYNTH, 0) > 0
            for sm in self.sources.values()
        )

    @property
    def uses_effects(self) -> bool:
        return any(set(sm.effects) - {"clean"} for sm in self.sources.values())

    def as_dict(self) -> dict:
        return asdict(self)


def _validate_weights(weights: dict[str, float], allowed: set[str], what: str) -> dict[str, float]:
    unknown = set(weights) - allowed
    if unknown or not any(w > 0 for w in weights.values()):
        raise ValueError(f"{what}: weights {weights} need a positive weight and keys from {sorted(allowed)}")
    return {k: float(v) for k, v in weights.items()}


def load_mix(path: Path) -> Mix:
    """Parse and validate a mix file; unknown keys raise."""
    raw = json.loads(path.read_text())
    unknown = set(raw) - {
        "name",
        "seed",
        "window_s",
        "renderers",
        "augment",
        "sources",
        "soundfonts",
        "features",
        "exclude",
    }
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    features = raw.get("features", {})
    if set(features) - TUNABLE_FEATURES:
        raise ValueError(
            f"{path}: features {sorted(set(features) - TUNABLE_FEATURES)} are not among {sorted(TUNABLE_FEATURES)}"
        )
    default_renderers = raw.get("renderers", {})
    default_augment = raw.get("augment", {})
    sources = {}
    for name, sec in raw["sources"].items():
        extra = set(sec) - {"clips", "effects", "renderers", "augment", "options"}
        if extra:
            raise ValueError(f"{path}: source {name!r} has unknown keys {sorted(extra)}")
        if set(sec["clips"]) - set(SPLITS):
            raise ValueError(f"{path}: source {name!r} clips keys must be among {SPLITS}")
        renderers = {**default_renderers, **sec.get("renderers", {})}
        sources[name] = SourceMix(
            clips={s: int(n) for s, n in sec["clips"].items()},
            effects=_validate_weights(sec.get("effects", {"clean": 1.0}), set(TIERS), f"{name}.effects"),
            renderers=RendererWeights(
                pitched=_validate_weights(
                    renderers.get("pitched", {"additive": 1.0}),
                    {FLUIDSYNTH, *INSTRUMENTS},
                    f"{name}.renderers.pitched",
                ),
                drums=_validate_weights(
                    renderers.get("drums", {DRUMKIT: 1.0}), {FLUIDSYNTH, DRUMKIT}, f"{name}.drums"
                ),
            ),
            augment=AugmentConfig(**{**default_augment, **sec.get("augment", {})}),
            options=sec.get("options", {}),
        )
    mix = Mix(
        name=raw["name"],
        seed=int(raw["seed"]),
        window_s=float(raw.get("window_s", DEFAULT_WINDOW_S)),
        sources=sources,
        soundfonts=tuple(raw.get("soundfonts", ())),
        features=replace(FEATURES, **features),
        exclude=tuple(raw.get("exclude", ())),
    )
    if mix.uses_fluidsynth and not mix.soundfonts:
        raise ValueError(f'{path}: fluidsynth renderers need a top-level "soundfonts" list of SoundFont assets')
    return mix
