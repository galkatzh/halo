"""The source interface: pieces with an official split and license, and their notes in seconds."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

Split = Literal["train", "val", "test"]
Kind = Literal["real", "synthetic"]
SPLITS: tuple[Split, ...] = ("train", "val", "test")


@dataclass(frozen=True, slots=True)
class NoteEvent:
    onset_s: float
    offset_s: float
    pitch: int  # MIDI number; drums carry the GM percussion key
    velocity: int  # 1..127; 0 when the source has none (GuitarSet)
    program: int  # GM program 0..127 (0 for drums)
    is_drum: bool


@dataclass(frozen=True, slots=True)
class Track:
    program: int
    is_drum: bool
    notes: tuple[NoteEvent, ...]
    name: str = ""


@dataclass(frozen=True, slots=True)
class Piece:
    """One composition or performance: every clip cut from it shares `piece_id` and `split`."""

    source: str
    piece_id: str
    split: Split
    license: str
    audio_path: Path | None = None  # real recordings only
    midi_path: Path | None = None
    duration_s: float | None = None
    meta: Mapping[str, str] = field(default_factory=dict, compare=False)


class SourceBase(ABC):
    """A dataset or generator of pieces. Subclasses register by `name`; `kind` says whether audio is recorded."""

    name: ClassVar[str]
    kind: ClassVar[Kind]
    registry: ClassVar[dict[str, type[SourceBase]]] = {}

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__:
            SourceBase.registry[cls.name] = cls

    def __init__(self, raw_root: Path, clips: Mapping[Split, int]) -> None:
        self.raw_root = raw_root
        self.clips = dict(clips)  # what the build asks of each split; generators size themselves by it

    @abstractmethod
    def list_pieces(self) -> list[Piece]:
        """Every usable piece, sorted by `piece_id`."""

    @abstractmethod
    def load_tracks(self, piece: Piece) -> list[Track]:
        """The piece's note tracks, times in seconds from the start of its audio or MIDI."""

    def iter_pieces(self) -> Iterator[tuple[Piece, list[Track]]]:
        for piece in self.list_pieces():
            yield piece, self.load_tracks(piece)


def build_source(name: str, raw_root: Path, clips: Mapping[Split, int], **options) -> SourceBase:
    """The registered source `name`, reading its files under `raw_root`; `options` go to its constructor."""
    if name not in SourceBase.registry:
        raise KeyError(f"unknown source {name!r}; registered: {sorted(SourceBase.registry)}")
    return SourceBase.registry[name](raw_root, clips, **options)
