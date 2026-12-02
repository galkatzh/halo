"""Halo's step checkpoints as servable policies: a run's last complete checkpoint, checked before vLLM is pointed
at it.

The LoRA recipe folds its adapters into every save (`merge_expert_lora_on_save`) and the GRPO recipe trains the full
model, so a finished step directory is a whole HF checkpoint; the unmerged adapter sits in `resume_adapter/`, which
vLLM never reads.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")
_STEP_DIR = re.compile(r"^checkpoint-(\d+)$")


def find_last_checkpoint(output_dir: Path) -> Path:
    """The highest `checkpoint-<step>` holding `trainer_state.json`, which Halo writes last; raises when none does."""
    complete = [
        (int(m.group(1)), path)
        for path in output_dir.glob("checkpoint-*")
        if (m := _STEP_DIR.match(path.name)) and (path / "trainer_state.json").exists()
    ]
    if not complete:
        raise FileNotFoundError(f"{output_dir} holds no complete checkpoint-<step> directory")
    return max(complete)[1]


def verify_servable(checkpoint: Path) -> None:
    """Raise when `checkpoint` lacks what `vllm serve` reads: config, every weight shard, tokenizer, chat template.

    A root `adapter_config.json` means unmerged adapters, which a server would ignore or apply twice.
    """
    missing = [name for name in ("config.json", *TOKENIZER_FILES) if not (checkpoint / name).exists()]
    if (checkpoint / "adapter_config.json").exists():
        raise ValueError(f"{checkpoint} is an adapter checkpoint; train with merge_expert_lora_on_save: true")
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        shards = set(json.loads(index.read_text())["weight_map"].values())
        missing += sorted(s for s in shards if not (checkpoint / s).exists())
    elif not (checkpoint / "model.safetensors").exists():
        missing.append("model.safetensors or model.safetensors.index.json")
    has_template = (checkpoint / "chat_template.jinja").exists() or (
        (checkpoint / "tokenizer_config.json").exists()
        and "chat_template" in json.loads((checkpoint / "tokenizer_config.json").read_text())
    )
    if not has_template:
        missing.append("chat template (chat_template.jinja or tokenizer_config.json's chat_template)")
    if missing:
        raise FileNotFoundError(f"{checkpoint} cannot be served, it lacks: {', '.join(missing)}")
