"""Parse every recipe the tiers train with, under each tier's overrides, through Halo's own config parser, and build
the model a recipe's `model_init_kwargs` change on the meta device, so a key Halo does not declare, a value it refuses
or an override the model class rejects fails on a CPU before any GPU job starts. Halo image only:
  PYTHONPATH=<checkout>/scripts/music_transcription:/workspace python3 -m launch.recipe_check --code_root <checkout>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from trl import SFTConfig

from halo.configs.grpo_offline import OfflineGRPOConfig, OfflineGRPOScriptArguments
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.parser import HaloArgumentParser
from halo.configs.script_arguments import ModelArguments
from halo.configs.sft import SFTScriptArguments
from halo.model_loading.model_preparation import resolve_auto_model_class, resolve_build_config
from halo.models.introspection.config_access import apply_config_overrides
from launch.plan import named_recipe_runs

# The dataclasses each training script parses its YAML into (scripts/training/sft.py, scripts/training/grpo/offline.py).
SCRIPT_CONFIGS = {
    "sft": (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments),
    "grpo": (OfflineGRPOScriptArguments, OfflineGRPOConfig, ModelArguments, ParallelismArguments),
}
# Parsing only: without it transformers refuses bf16 on a machine with no GPU.
PARSE_ONLY_OVERRIDES = ("use_cpu=true",)


def validate_model_overrides(model_args: ModelArguments, overrides: dict | None) -> None:
    """Build the config as Halo's loader does (the release's config, then each override set as it stands, with no
    remapping) and the model on the meta device; raises what the model class raises on a GPU."""
    if not overrides:
        return
    config = resolve_build_config(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
    )
    apply_config_overrides(config, overrides)
    with torch.device("meta"):
        resolve_auto_model_class(config).from_config(config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code_root", type=Path, required=True, help="The checkout the recipe paths are under.")
    args = parser.parse_args()
    for tier, method, recipe, overrides in named_recipe_runs():
        halo_parser = HaloArgumentParser(SCRIPT_CONFIGS[method])
        argv = [str(args.code_root / recipe), *(f"--{o}" for o in (*overrides, *PARSE_ONLY_OVERRIDES))]
        _, training_args, model_args, _ = halo_parser.parse_dict(halo_parser.load_values(argv))
        validate_model_overrides(model_args, getattr(training_args, "model_init_kwargs", None))
        print(f"ok: {tier} {method} {recipe} {' '.join(overrides)}", flush=True)


if __name__ == "__main__":
    main()
