"""GuitarSet's split: no test player or progression is heard in train or val, and test keeps 40 excerpts."""

import re
from collections import Counter

import pytest
from mtx.data.sources.guitarset import GuitarSetSource, resolve_guitarset_split

# GuitarSet's 30 lead sheets: <style><progression>-<bpm>-<key>.
LEAD_SHEETS = (
    "BN1-129-Eb BN1-147-Gb BN2-131-B BN2-166-Ab BN3-119-G BN3-154-E Funk1-114-Ab Funk1-97-C Funk2-108-Eb "
    "Funk2-119-G Funk3-112-C# Funk3-98-A Jazz1-130-D Jazz1-200-B Jazz2-110-Bb Jazz2-187-F# Jazz3-137-Eb Jazz3-150-C "
    "Rock1-130-A Rock1-90-C# Rock2-142-D Rock2-85-F Rock3-117-Bb Rock3-148-C SS1-100-C# SS1-68-E SS2-107-Ab SS2-88-F "
    "SS3-84-Bb SS3-98-C"
).split()
EXCERPTS = [
    f"{player:02d}_{sheet}_{mode}" for player in range(6) for sheet in LEAD_SHEETS for mode in ("comp", "solo")
]


def _player_and_progression(stem: str) -> tuple[str, str]:
    return stem[:2], re.match(r"[A-Za-z]+\d", stem[3:]).group(0)


def test_no_test_player_or_progression_reaches_train_or_val():
    splits = {stem: resolve_guitarset_split(stem) for stem in EXCERPTS}
    test = [s for s, split in splits.items() if split == "test"]
    test_players = {_player_and_progression(s)[0] for s in test}
    test_progressions = {_player_and_progression(s)[1] for s in test}
    for stem, split in splits.items():
        if split in ("train", "val"):
            player, progression = _player_and_progression(stem)
            assert player not in test_players and progression not in test_progressions, stem
    assert Counter(splits.values()) == {"train": 148, "val": 12, "test": 40, None: 160}
    # Both tempi of a progression go together, and test spans every style.
    assert len(test_progressions) == 5 and len({p.rstrip("0123456789") for p in test_progressions}) == 5
    assert all(splits[s] == "test" for s in EXCERPTS if _player_and_progression(s) == ("05", "Rock1"))


def test_unknown_excerpt_names_raise():
    with pytest.raises(ValueError, match="GuitarSet excerpt"):
        resolve_guitarset_split("05_Rock1-130-A_mix")


def test_downloaded_guitarset_follows_the_split(raw_root):
    if not (raw_root / "guitarset" / "annotation").is_dir():
        pytest.skip("GuitarSet is not downloaded")
    pieces = GuitarSetSource(raw_root, {"train": 1}).list_pieces()
    assert Counter(p.split for p in pieces) == {"train": 148, "val": 12, "test": 40}
