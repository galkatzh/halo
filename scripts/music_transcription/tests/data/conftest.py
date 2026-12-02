"""Shared fixtures of the data tests: the data root, a small SoundFont, and the tokenizer."""

import os
from pathlib import Path

import pytest
from mtx.data.paths import DATA_ROOT_ENV
from mtx.data.synth.soundfonts import find_soundfonts
from mtx.data.tokens import TOKENIZER_REPO, load_tokenizer

# A General MIDI SoundFont small enough for tests; fetched with `python -m mtx.data.download soundfont-timgm6mb`.
TEST_SOUNDFONT = "soundfont-timgm6mb"


@pytest.fixture(scope="session")
def raw_root() -> Path:
    root = os.environ.get(DATA_ROOT_ENV)
    if not root:
        pytest.skip(f"{DATA_ROOT_ENV} is not set")
    return Path(root) / "raw"


@pytest.fixture(scope="session")
def small_soundfont(raw_root: Path):
    found = find_soundfonts(raw_root)
    if TEST_SOUNDFONT not in found:
        pytest.skip(f"{TEST_SOUNDFONT} is not downloaded under {raw_root}")
    return found[TEST_SOUNDFONT]


@pytest.fixture(scope="session")
def tokenizer_source() -> str:
    """`$MTX_TOKENIZER` (a tokenizer.json or its directory), else the Hub repo."""
    return os.environ.get("MTX_TOKENIZER", TOKENIZER_REPO)


@pytest.fixture(scope="session")
def tokenizer(tokenizer_source: str):
    return load_tokenizer(tokenizer_source)
