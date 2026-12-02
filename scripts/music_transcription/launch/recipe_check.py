"""Parse every recipe the tiers train with, under each tier's overrides, through Halo's own config parser, so a key
Halo does not declare or a value it refuses fails on a CPU before any GPU job starts. Halo image only:
  PYTHONPATH=<checkout>/scripts/music_transcription:/workspace python3 -m launch.recipe_check --code_root <checkout>
"""

from __future__ import annotations

import argparse
from pathlib import Path

from trl import SFTConfig

from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from launch.plan import named_recipe_runs

# The dataclasses each training script parses its YAML into (scripts/training/sft.py, scripts/training/grpo/offline.py).
SCRIPT_CONFIGS = {
    "sft": (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments),
    "grpo": (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments),
}
# Parsing only: without it transformers refuses bf16 on a machine with no GPU.
PARSE_ONLY_OVERRIDES = ("use_cpu=true",)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code_root", type=Path, required=True, help="The checkout the recipe paths are under.")
    args = parser.parse_args()
    for tier, method, recipe, overrides in named_recipe_runs():
        halo_parser = HaloArgumentParser(SCRIPT_CONFIGS[method])
        argv = [str(args.code_root / recipe), *(f"--{o}" for o in (*overrides, *PARSE_ONLY_OVERRIDES))]
        halo_parser.parse_dict(halo_parser.load_values(argv))
        print(f"ok: {tier} {method} {recipe} {' '.join(overrides)}", flush=True)


if __name__ == "__main__":
    main()
