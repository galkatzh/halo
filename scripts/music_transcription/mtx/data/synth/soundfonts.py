"""The SoundFonts a build renders with: found under `<raw_root>/soundfont-*/`, each with the license on record.

Download them with `python -m mtx.data.download soundfont-fluidr3 soundfont-generaluser ...`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

SOUNDFONT_PREFIX = "soundfont-"


@dataclass(frozen=True)
class SoundFont:
    name: str
    path: Path
    license: str


def find_soundfonts(raw_root: Path) -> dict[str, SoundFont]:
    """Every downloaded SoundFont asset (a `SOURCE.json` and one `.sf2` under it), keyed by asset name."""
    found = {}
    for directory in sorted(raw_root.glob(f"{SOUNDFONT_PREFIX}*")):
        record = directory / "SOURCE.json"
        files = sorted(directory.rglob("*.sf2"))
        if not record.is_file() or not files:
            continue
        if len(files) > 1:
            raise ValueError(f"{directory} holds {len(files)} .sf2 files; keep one per SoundFont asset")
        found[directory.name] = SoundFont(directory.name, files[0], json.loads(record.read_text())["license"])
    return found


def require_soundfonts(raw_root: Path, names: Iterable[str]) -> dict[str, SoundFont]:
    """The SoundFont assets `names`; raises naming the download for any that is missing."""
    found = find_soundfonts(raw_root)
    missing = [n for n in names if n not in found]
    if missing:
        raise FileNotFoundError(
            f"SoundFonts {missing} are not under {raw_root}; run python -m mtx.data.download {' '.join(missing)}"
        )
    return {n: found[n] for n in names}
