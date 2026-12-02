"""Token counts of prompts and answers under the Nemotron tokenizer (`tokenizers` only, no transformers)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

TOKENIZER_REPO = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
# What a build should keep about 95% of its clips within.
PROMPT_BUDGET = 6000
TARGET_BUDGET = 1500


def load_tokenizer(source: str = TOKENIZER_REPO) -> Tokenizer:
    """A `tokenizer.json` path, a directory holding one, or a Hub repo id (only that file is downloaded)."""
    path = Path(source)
    if path.is_dir():
        path = path / "tokenizer.json"
    if not path.is_file():
        path = Path(hf_hub_download(source, "tokenizer.json"))
    return Tokenizer.from_file(str(path))


def count_tokens(tokenizer: Tokenizer, texts: Sequence[str]) -> list[int]:
    """Tokens of each text without special tokens: the content of one chat turn, not the template around it."""
    return [len(e.ids) for e in tokenizer.encode_batch(list(texts), add_special_tokens=False)]
