"""Passage-set configs: the shipped sets load, and a set asking for passages the build cannot make is refused."""

import json
from pathlib import Path

import pytest
from mtx.sheet.build import BACH_SOURCE, GENERATED_SOURCE, GUITARSET_SOURCE, load_sheet_set

SETS_DIR = Path(__file__).resolve().parents[2] / "mtx" / "sheet" / "sets"


@pytest.mark.parametrize("path", sorted(SETS_DIR.glob("*.json")), ids=lambda p: p.stem)
def test_the_shipped_sets_load(path):
    sheet_set = load_sheet_set(path)
    assert sheet_set.passages[GENERATED_SOURCE]["test"] > 0 and sheet_set.passages[BACH_SOURCE]["test"] > 0
    assert set(sheet_set.passages[GUITARSET_SOURCE]) <= {"val", "test"}


def _write(tmp_path, **changes):
    raw = json.loads((SETS_DIR / "sheet-smoke.json").read_text()) | changes
    path = tmp_path / "set.json"
    path.write_text(json.dumps(raw))
    return path


def test_a_set_asking_for_what_the_build_cannot_make_is_refused(tmp_path):
    with pytest.raises(ValueError, match="unknown keys"):
        load_sheet_set(_write(tmp_path, tempo=120))
    with pytest.raises(ValueError, match="not something this build makes"):
        load_sheet_set(_write(tmp_path, passages={"sheet-maestro": {"train": 1}}))
    with pytest.raises(ValueError, match="not something this build makes"):
        load_sheet_set(_write(tmp_path, passages={GENERATED_SOURCE: {"dev": 1}}))
    # GuitarSet recordings are for evaluation: training on them would leave no real-audio test of the score step.
    with pytest.raises(ValueError, match="evaluation only"):
        load_sheet_set(_write(tmp_path, passages={GUITARSET_SOURCE: {"train": 4}}))
