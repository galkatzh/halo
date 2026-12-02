"""Fixtures of the training-side tests; the clip build they make is described in train_fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest
from train_fixtures import MTX_ROOT, build_fake_clips, write_clip_build


@pytest.fixture
def clip_build(tmp_path: Path) -> Path:
    clips, eval_sets = build_fake_clips()
    return write_clip_build(tmp_path / "build", clips, eval_sets)


@pytest.fixture
def mtx_pythonpath(monkeypatch: pytest.MonkeyPatch) -> None:
    """Subprocesses (the CLIs, the fake vLLM) import mtx and launch from this checkout."""
    monkeypatch.setenv("PYTHONPATH", str(MTX_ROOT))
