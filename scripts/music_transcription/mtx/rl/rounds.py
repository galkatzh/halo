"""The run directory of SFT plus iterated offline GRPO: where each stage writes, which prompts a round samples and
which checkpoint is each round's policy.

A stage marks its directory finished with `done.json`, written last and atomically, so a rerun of the loop skips
finished stages and redoes an interrupted one: the unit of resume is the stage of a round.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

DONE_FILE = "done.json"


@dataclass(frozen=True, slots=True)
class RunLayout:
    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def configs(self) -> Path:
        """The Halo YAMLs built for this run; outside every `output_dir`, which Halo wants empty at the start."""
        return self.root / "configs"

    @property
    def sft(self) -> Path:
        return self.root / "sft"

    def round_dir(self, round_index: int) -> Path:
        if round_index < 1:
            raise ValueError(f"rounds count from 1, got {round_index}")
        return self.root / "rounds" / f"round-{round_index:02d}"

    def samples(self, round_index: int) -> Path:
        return self.round_dir(round_index) / "sample"

    def grpo(self, round_index: int) -> Path:
        return self.round_dir(round_index) / "train"

    def eval_root(self, model_tag: str) -> Path:
        """Every eval of one model."""
        return self.root / "eval" / model_tag

    def eval_dir(self, model_tag: str, eval_set: str) -> Path:
        return self.eval_root(model_tag) / eval_set


def save_done(stage_dir: Path, payload: dict) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    tmp = stage_dir / f".{DONE_FILE}.tmp"
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, stage_dir / DONE_FILE)


def load_done(stage_dir: Path) -> dict | None:
    path = stage_dir / DONE_FILE
    return json.loads(path.read_text()) if path.exists() else None


def resolve_policy(layout: RunLayout, round_index: int) -> str:
    """The checkpoint round `round_index` samples from and trains on: SFT's export for round 1, the previous round's
    GRPO export after it. Raises FileNotFoundError while that stage has not finished."""
    source = layout.sft if round_index == 1 else layout.grpo(round_index - 1)
    done = load_done(source)
    if done is None:
        raise FileNotFoundError(f"round {round_index} starts from {source}, which has no {DONE_FILE}: run it first")
    return done["checkpoint"]


def select_round_prompts(pool: list[dict], round_index: int, n: int, seed: int) -> list[dict]:
    """Round `round_index`'s `n` prompts: consecutive slices of one seeded shuffle of the pool, so rounds see new
    prompts until the pool runs out and then wrap around. Never repeats a prompt within a round."""
    if not pool:
        raise ValueError("the RL prompt pool is empty")
    order = list(range(len(pool)))
    random.Random(seed).shuffle(order)
    start = (round_index - 1) * n
    return [pool[order[(start + i) % len(pool)]] for i in range(min(n, len(pool)))]
