"""One row of the clip table: window choice, render or load, effects, features, prompt, target and token counts.

`ClipJob(source, split, index)` names a row before it exists; `build_clip` turns it into the row, deterministically
from the build seed and the clip id, so any shard on any machine produces the same bytes.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow as pa
from tokenizers import Tokenizer

from mtx.data.audio import SAMPLE_RATE, encode_flac, load_audio_window, pcm16_to_float, quantize_pcm16
from mtx.data.augment import augment_tracks
from mtx.data.effects import Tier, apply_chain, sample_chain
from mtx.data.features import build_frames_text, resolve_n_frames
from mtx.data.mix import Mix
from mtx.data.rooms import RoomBank
from mtx.data.seeding import build_rng, resolve_seed
from mtx.data.sources.base import Piece, SourceBase, Split, Track
from mtx.data.synth.fluid import FluidRenderer
from mtx.data.synth.mixdown import PREROLL_S, render_window
from mtx.data.tokens import count_tokens
from mtx.data.windows import find_window_starts, resolve_duration
from mtx.fmt import FORMAT_VERSION, build_prompt, encode_notes, notes_from_seconds

NOTE_TYPE = pa.struct(
    [
        ("onset_s", pa.float64()),
        ("offset_s", pa.float64()),
        ("pitch", pa.int16()),
        ("velocity", pa.int16()),
        ("program", pa.int16()),
        ("is_drum", pa.bool_()),
    ]
)
CLIP_SCHEMA = pa.schema(
    [
        ("clip_id", pa.string()),
        ("source", pa.string()),
        ("kind", pa.string()),
        ("piece_id", pa.string()),
        ("split", pa.string()),
        ("license", pa.string()),
        ("window_start_s", pa.float64()),
        ("duration_s", pa.float64()),
        ("sample_rate", pa.int32()),
        ("audio_flac", pa.binary()),
        ("notes", pa.list_(NOTE_TYPE)),
        ("render", pa.string()),
        ("features_version", pa.string()),
        ("n_frames", pa.int32()),
        ("prompt", pa.string()),
        ("target", pa.string()),
        ("prompt_tokens", pa.int32()),
        ("target_tokens", pa.int32()),
    ]
)


@dataclass(frozen=True, slots=True, order=True)
class ClipJob:
    source: str
    split: Split
    index: int  # position among the clips this build asks of (source, split)


@dataclass
class BuildContext:
    """Everything a worker needs to build clips; loaded once per process."""

    mix: Mix
    sources: dict[str, SourceBase]
    pieces: dict[tuple[str, Split], list[Piece]]  # in the build's shuffled order
    tokenizer: Tokenizer
    fluid: FluidRenderer | None
    rooms: RoomBank | None
    # Piece id -> (start, end) in the piece's seconds of every clip the mix's excluded builds hold. Keyed by piece id
    # alone, so a recording and the renders of its MIDI exclude each other.
    excluded: dict[str, list[tuple[float, float]]] = field(default_factory=dict)
    _tracks: dict[tuple[str, str], list[Track]] = field(default_factory=dict)

    def load_tracks(self, piece: Piece) -> list[Track]:
        key = (piece.source, piece.piece_id)
        if key not in self._tracks:
            self._tracks.clear()  # jobs of one piece tend to be adjacent; one entry is enough
            self._tracks[key] = self.sources[piece.source].load_tracks(piece)
        return self._tracks[key]


def resolve_piece_slot(index: int, n_clips: int, n_pieces: int) -> tuple[int, int]:
    """(piece, slot) of clip `index` of `n_clips` over `n_pieces`: consecutive clips share a piece."""
    per_piece = math.ceil(n_clips / n_pieces)
    return index // per_piece, index % per_piece


def _choose_tier(weights: dict[Tier, float], rng: np.random.Generator) -> Tier:
    names = sorted(k for k, w in weights.items() if w > 0)
    p = np.array([weights[k] for k in names])
    return names[int(rng.choice(len(names), p=p / p.sum()))]


def _window_notes(tracks: list[Track], start_s: float, end_s: float) -> list[dict]:
    """Every note sounding in the window, times relative to its start; drums included and flagged."""
    out = []
    for t in tracks:
        for n in t.notes:
            if n.onset_s < end_s and n.offset_s > start_s:
                out.append(
                    {
                        "onset_s": n.onset_s - start_s,
                        "offset_s": n.offset_s - start_s,
                        "pitch": n.pitch,
                        "velocity": n.velocity,
                        "program": n.program,
                        "is_drum": n.is_drum,
                    }
                )
    out.sort(key=lambda d: (d["onset_s"], d["pitch"]))
    return out


def is_excluded_window(
    excluded: dict[str, list[tuple[float, float]]], piece_id: str, start: float, end: float
) -> bool:
    """Whether the window [start, end) of a piece overlaps a clip of an excluded build; touching ends do not overlap."""
    return any(start < b and a < end for a, b in excluded.get(piece_id, ()))


def load_real_window(audio_path: Path, start_s: float, window_s: float, sr: int) -> tuple[np.ndarray, float]:
    """A recording's window from `start_s` with up to `PREROLL_S` of the audio before it ahead, and that lead in s."""
    lead = min(start_s, PREROLL_S)
    return load_audio_window(audio_path, start_s - lead, window_s + lead, sr), lead


def build_window_pcm(
    audio: np.ndarray, sr: int, chain: list[dict], rooms: RoomBank | None, lead_s: float, window_s: float
) -> np.ndarray:
    """A window's 16-bit PCM: `chain` (`sample_chain`'s) run over its audio, lead included, then the lead cut off."""
    lead_samples = int(round(lead_s * sr))
    audio = apply_chain(audio, sr, chain, rooms, lead_samples)
    return quantize_pcm16(audio[lead_samples : lead_samples + int(round(window_s * sr))])


def build_clip(ctx: BuildContext, job: ClipJob) -> dict | None:
    """The clip-table row of `job`, or None when the job would repeat an existing clip (a real clip re-used clean) or
    overlap a clip of an excluded build."""
    mix = ctx.mix
    smix = mix.sources[job.source]
    source = ctx.sources[job.source]
    pieces = ctx.pieces[(job.source, job.split)]
    piece_index, slot = resolve_piece_slot(job.index, smix.clips[job.split], len(pieces))
    piece = pieces[piece_index]
    tracks = ctx.load_tracks(piece)
    duration = piece.duration_s if piece.duration_s is not None else resolve_duration(tracks)
    is_real = source.kind == "real"
    is_augmented = not is_real and job.split == "train"
    # A render stretched by k keeps only the first window_s / k seconds of its window's notes.
    span = mix.window_s / max(1.0, smix.augment.stretch[1]) if is_augmented else mix.window_s
    starts = find_window_starts(
        tracks, duration, mix.window_s, build_rng(mix.seed, "windows", piece.piece_id), onset_span_s=span
    )
    if not starts:
        return None
    window_idx, render_idx = slot % len(starts), slot // len(starts)
    if is_excluded_window(ctx.excluded, piece.piece_id, starts[window_idx], starts[window_idx] + mix.window_s):
        return None
    clip_id = f"{job.source}:{piece.piece_id}:{window_idx}:{render_idx}"
    seed = resolve_seed(mix.seed, clip_id)
    tier: Tier = "clean" if is_real and job.split != "train" else _choose_tier(smix.effects, build_rng(seed, "tier"))
    if is_real and tier == "clean" and render_idx > 0:
        return None
    start = starts[window_idx]
    sr = SAMPLE_RATE
    render: dict = {"seed": seed, "effects_tier": tier}
    if is_real:
        audio, lead = load_real_window(piece.audio_path, start, mix.window_s, sr)
    else:
        if is_augmented:
            tracks, render["augment"] = augment_tracks(tracks, build_rng(seed, "augment"), smix.augment)
            start = round(start * render["augment"]["stretch"], 4)
        lead = PREROLL_S
        audio, render["tracks"] = render_window(
            tracks,
            start,
            mix.window_s,
            sr,
            build_rng(seed, "render"),
            smix.renderers.pitched,
            smix.renderers.drums,
            ctx.fluid,
        )
    chain = sample_chain(tier, build_rng(seed, "effects"), ctx.rooms)
    render["effects"] = chain
    pcm = build_window_pcm(audio, sr, chain, ctx.rooms, lead, mix.window_s)
    if not pcm.any():
        return None  # a silent render (no sample for its notes) teaches nothing and matches every other silent clip
    n_frames = resolve_n_frames(mix.window_s)
    prompt = build_prompt(build_frames_text(pcm16_to_float(pcm), n_frames, mix.features), n_frames)
    events = [(n.onset_s, n.offset_s, n.pitch) for t in tracks if not t.is_drum for n in t.notes]
    target = encode_notes(notes_from_seconds(events, start, n_frames))
    prompt_tokens, target_tokens = count_tokens(ctx.tokenizer, [prompt, target])
    return {
        "clip_id": clip_id,
        "source": job.source,
        "kind": source.kind,
        "piece_id": piece.piece_id,
        "split": job.split,
        "license": piece.license,
        "window_start_s": start,
        "duration_s": mix.window_s,
        "sample_rate": sr,
        "audio_flac": encode_flac(pcm, sr),
        "notes": _window_notes(tracks, start, start + mix.window_s),
        "render": "" if is_real and tier == "clean" else json.dumps(render, sort_keys=True),
        "features_version": FORMAT_VERSION,
        "n_frames": n_frames,
        "prompt": prompt,
        "target": target,
        "prompt_tokens": prompt_tokens,
        "target_tokens": target_tokens,
    }
