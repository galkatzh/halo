"""Build a passage set: compose or load pieces, render each passage once (or cut it from a recording), cut it into the
windows the note model reads, and write per split the window rows (step 1), the passage records with their reference
scores (step 2) and, for val and test, the passage audio.

    python -m mtx.sheet.build --set mtx/sheet/sets/sheet-v1.json --out DIR [--data-root DIR] [--workers N]

Sources: `sheet-generated` (composed per passage), `sheet-bach` (the music21 chorales, split by tune) and
`sheet-guitarset` (recordings, with reference scores from their annotations; one passage per excerpt).
Writes `<out>/<split>/{windows.jsonl,passages.jsonl}`, `<out>/<split>/audio/<id>.flac` for val and test, and
`<out>/set.json`; the output appears only once complete. Every passage is a pure function of the set's seed and its id.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from mtx.data.audio import SAMPLE_RATE, encode_flac, load_audio_window, pcm16_to_float, quantize_pcm16
from mtx.data.build import ROOMS_DEFAULT, WORKER_BASE_GB
from mtx.data.effects import Tier, apply_chain, sample_chain
from mtx.data.note_model import MODEL_FILE, build_note_frames_text, load_note_model
from mtx.data.paths import resolve_data_root
from mtx.data.resources import resolve_workers
from mtx.data.rooms import RoomBank, load_room_bank
from mtx.data.seeding import build_rng
from mtx.data.sources.base import SPLITS, Piece, Split
from mtx.data.sources.guitarset import GUITARSET_LICENSE, GuitarSetSource
from mtx.data.splits import resolve_hash_split
from mtx.data.synth.fluid import FluidRenderer
from mtx.data.synth.mixdown import PREROLL_S, render_window
from mtx.data.synth.soundfonts import require_soundfonts
from mtx.data.tokens import TOKENIZER_REPO, count_tokens, load_tokenizer
from mtx.fmt import NOTE_MODEL_VERSION, build_messages, encode_notes, notes_from_seconds
from mtx.sheet.compose import ComposedPiece, compose_piece
from mtx.sheet.corpora import CorpusPiece, load_bach_chorales
from mtx.sheet.guitarset import build_guitarset_score, resolve_guitarset_notes
from mtx.sheet.passages import (
    PASSAGE_WINDOWS,
    WINDOW_FRAMES,
    WINDOW_S,
    build_sheet_prompt,
    cut_passage_score,
    renumber_bars,
    stitch_window_notes,
)
from mtx.sheet.perform import perform_piece
from mtx.sheet.score import encode_score

GENERATED_SOURCE = "sheet-generated"
BACH_SOURCE = "sheet-bach"
GUITARSET_SOURCE = "sheet-guitarset"
GENERATED_LICENSE = "CC0-1.0"
# Share of chorale tunes per split, by a hash of the tune, so every harmonization of a tune lands in one split.
BACH_VAL_FRACTION, BACH_TEST_FRACTION = 0.1, 0.2  # of the chorale tunes; every harmonization of a tune shares one
AUDIO_SPLITS = ("val", "test")  # splits whose passage audio is kept, for end-to-end runs from audio
PASSAGE_S = PASSAGE_WINDOWS * WINDOW_S
TASKS_PER_WORKER = 50

_worker: dict = {}


@dataclass(frozen=True, slots=True)
class SheetSet:
    """What a passage set holds and how it sounds; stored with the build."""

    name: str
    seed: int
    bars: int  # length of each composed piece; a passage is cut from a random point of it
    soundfonts: tuple[str, ...]
    renderers: Mapping[str, float]  # pitched renderer weights, as in a clip mix
    effects: Mapping[Tier, float]
    passages: Mapping[str, Mapping[Split, int]]  # per source, passages per split


@dataclass(frozen=True, slots=True)
class PassageAudio:
    """A passage's audio with what it plays: the notes in seconds of the source's timeline, from `start_s`."""

    pcm: np.ndarray  # int16, PASSAGE_S long
    events: list[tuple[float, float, int]]  # (onset_s, offset_s, MIDI pitch)
    start_s: float
    score_text: str
    piece_id: str
    kind: str
    license: str
    render: dict


def load_sheet_set(path: Path) -> SheetSet:
    raw = json.loads(path.read_text())
    unknown = set(raw) - set(SheetSet.__dataclass_fields__)
    if unknown:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
    for source, splits in raw["passages"].items():
        if source not in (GENERATED_SOURCE, BACH_SOURCE, GUITARSET_SOURCE) or set(splits) - set(SPLITS):
            raise ValueError(
                f"{path}: passages of {source!r} over {sorted(splits)} are not something this build makes"
            )
    if set(raw["passages"].get(GUITARSET_SOURCE, {})) - set(AUDIO_SPLITS):
        raise ValueError(f"{path}: {GUITARSET_SOURCE} is for evaluation only ({AUDIO_SPLITS})")
    return SheetSet(**{**raw, "soundfonts": tuple(raw["soundfonts"])})


def plan_corpus_pieces(sheet_set: SheetSet, raw_root: Path) -> dict[tuple[str, Split], list]:
    """The corpus pieces each (source, split) of the set draws from, in id order; raises when a split has none, or
    when GuitarSet is asked for more passages than it has excerpts (one passage each)."""
    out: dict[tuple[str, Split], list] = {}
    if BACH_SOURCE in sheet_set.passages:
        chorales = sorted(load_bach_chorales(), key=lambda c: c.piece_id)
        for split in sheet_set.passages[BACH_SOURCE]:
            out[(BACH_SOURCE, split)] = [
                c for c in chorales if resolve_hash_split(c.group, BACH_VAL_FRACTION, BACH_TEST_FRACTION) == split
            ]
    if GUITARSET_SOURCE in sheet_set.passages:
        excerpts = GuitarSetSource(raw_root, {}).list_pieces()
        for split, n in sheet_set.passages[GUITARSET_SOURCE].items():
            out[(GUITARSET_SOURCE, split)] = [p for p in excerpts if p.split == split]
            if n > len(out[(GUITARSET_SOURCE, split)]):
                raise ValueError(
                    f"{GUITARSET_SOURCE} {split} has {len(out[(GUITARSET_SOURCE, split)])} excerpts, not {n}"
                )
    empty = [key for key, pieces in out.items() if not pieces]
    if empty:
        raise ValueError(f"no pieces for {empty}")
    return out


def _init_worker(
    sheet_set: SheetSet, corpus: dict[tuple[str, Split], list], raw_root: str, rooms: str, tokenizer: str
) -> None:
    """Load a worker's assets. A failure is kept for its first job to raise: a pool whose initializer raises starts
    new workers forever and never returns."""
    root = Path(raw_root)
    try:
        _worker.update(
            sheet_set=sheet_set,
            corpus=corpus,
            fluid=FluidRenderer(require_soundfonts(root, sheet_set.soundfonts)),
            rooms=load_room_bank(Path(rooms)),
            session=load_note_model(root / "basic-pitch" / MODEL_FILE),
            tokenizer=load_tokenizer(tokenizer),
        )
    except Exception as e:  # noqa: BLE001 - re-raised by the worker's first job
        _worker["error"] = e


def _choose(weights: Mapping[str, float], rng: np.random.Generator) -> str:
    names = sorted(k for k, w in weights.items() if w > 0)
    p = np.array([weights[k] for k in names])
    return names[int(rng.choice(len(names), p=p / p.sum()))]


def render_passage(
    sheet_set: SheetSet,
    piece: ComposedPiece,
    piece_id: str,
    license_id: str,
    passage_id: str,
    fluid: FluidRenderer,
    rooms: RoomBank,
) -> PassageAudio:
    """A performance of `piece` rendered from a random point, with its reference score."""
    seed = sheet_set.seed
    performance = perform_piece(piece, build_rng(seed, "perform", passage_id))
    last_start = max(0.0, performance.quarter_times_s[-1] - PASSAGE_S)
    start_s = round(float(build_rng(seed, "start", passage_id).uniform(0.0, last_start)), 4)
    # One renderer for every part, so a solo keyboard piece sounds as one instrument.
    render_rng = build_rng(seed, "render", passage_id)
    renderer = _choose(sheet_set.renderers, render_rng)
    audio, tracks = render_window(
        performance.tracks, start_s, PASSAGE_S, SAMPLE_RATE, render_rng, {renderer: 1.0}, {}, fluid
    )
    tier: Tier = _choose(sheet_set.effects, build_rng(seed, "tier", passage_id))
    chain = sample_chain(tier, build_rng(seed, "effects", passage_id), rooms)
    lead = int(round(PREROLL_S * SAMPLE_RATE))
    audio = apply_chain(audio, SAMPLE_RATE, chain, rooms, lead)
    pcm = quantize_pcm16(audio[lead : lead + int(round(PASSAGE_S * SAMPLE_RATE))])
    events = [(n.onset_s, n.offset_s, n.pitch) for t in performance.tracks for n in t.notes]
    score = cut_passage_score(piece.score, performance.quarter_times_s, start_s, PASSAGE_S)
    render = {"tracks": tracks, "effects_tier": tier, "effects": chain}
    return PassageAudio(pcm, events, start_s, encode_score(score), piece_id, "synthetic", license_id, render)


def cut_recorded_passage(seed: int, excerpt: Piece, passage_id: str) -> PassageAudio:
    """A GuitarSet passage from a random point of its excerpt, with its annotated notes and reference score."""
    doc = json.loads(Path(excerpt.meta["annotation"]).read_text())
    last_start = max(0.0, (excerpt.duration_s or 0.0) - PASSAGE_S)
    start_s = round(float(build_rng(seed, "start", passage_id).uniform(0.0, last_start)), 4)
    pcm = quantize_pcm16(load_audio_window(excerpt.audio_path, start_s, PASSAGE_S, SAMPLE_RATE))
    score = renumber_bars(build_guitarset_score(doc, start_s, start_s + PASSAGE_S))
    return PassageAudio(
        pcm,
        resolve_guitarset_notes(doc, 0.0, float("inf")),
        start_s,
        encode_score(score),
        excerpt.piece_id,
        "real",
        GUITARSET_LICENSE,
        {},
    )


def resolve_passage_audio(
    sheet_set: SheetSet,
    source: str,
    split: Split,
    index: int,
    corpus: dict[tuple[str, Split], list],
    fluid: FluidRenderer,
    rooms: RoomBank,
) -> tuple[str, PassageAudio]:
    """(passage id, its audio and labels) of job `index` of (source, split)."""
    passage_id = f"{source}:{split}-{index:06d}"
    if source == GUITARSET_SOURCE:
        return passage_id, cut_recorded_passage(sheet_set.seed, corpus[(source, split)][index], passage_id)
    if source == GENERATED_SOURCE:
        piece = compose_piece(f"{sheet_set.seed}:{passage_id}", sheet_set.bars)
        return passage_id, render_passage(sheet_set, piece, passage_id, GENERATED_LICENSE, passage_id, fluid, rooms)
    pieces: list[CorpusPiece] = corpus[(source, split)]
    chosen = pieces[index % len(pieces)]  # several passages per chorale: other starts, sounds and rooms
    passage = render_passage(sheet_set, chosen.piece, chosen.piece_id, chosen.license, passage_id, fluid, rooms)
    return passage_id, passage


def build_passage(
    sheet_set: SheetSet,
    source: str,
    split: Split,
    index: int,
    *,
    corpus: dict[tuple[str, Split], list],
    fluid: FluidRenderer,
    rooms: RoomBank,
    session,
    tokenizer: Tokenizer,
) -> dict:
    """One passage: its record, its window rows and its audio (FLAC bytes)."""
    passage_id, passage = resolve_passage_audio(sheet_set, source, split, index, corpus, fluid, rooms)
    window_samples = int(round(WINDOW_S * SAMPLE_RATE))
    windows, window_notes = [], []
    for k in range(PASSAGE_WINDOWS):
        segment = pcm16_to_float(passage.pcm[k * window_samples : (k + 1) * window_samples])
        frames_text = build_note_frames_text(segment, SAMPLE_RATE, WINDOW_FRAMES, session)
        notes = notes_from_seconds(passage.events, passage.start_s + k * WINDOW_S, WINDOW_FRAMES)
        window_notes.append(notes)
        windows.append(
            {
                "id": f"{passage_id}:{k}",
                "source": source,
                "kind": passage.kind,
                "n_frames": WINDOW_FRAMES,
                "prompt": build_messages(frames_text, WINDOW_FRAMES, features_version=NOTE_MODEL_VERSION),
                "target": encode_notes(notes),
            }
        )
    oracle = stitch_window_notes(window_notes)
    n_frames = PASSAGE_WINDOWS * WINDOW_FRAMES
    prompt_tokens, target_tokens = count_tokens(tokenizer, [build_sheet_prompt(oracle, n_frames), passage.score_text])
    record = {
        "id": passage_id,
        "source": source,
        "kind": passage.kind,
        "piece_id": passage.piece_id,
        "split": split,
        "license": passage.license,
        "start_s": passage.start_s,
        "duration_s": PASSAGE_S,
        "n_frames": n_frames,
        "windows": [w["id"] for w in windows],
        "score": passage.score_text,
        "oracle_notes": encode_notes(oracle),
        "oracle_prompt_tokens": prompt_tokens,
        "target_tokens": target_tokens,
        "render": passage.render,
    }
    return {"passage": record, "windows": windows, "flac": encode_flac(passage.pcm, SAMPLE_RATE)}


def _run_job(job: tuple[str, Split, int]) -> dict:
    w = _worker
    if "error" in w:
        raise RuntimeError("a build worker could not load its assets") from w["error"]
    return build_passage(
        w["sheet_set"],
        *job,
        corpus=w["corpus"],
        fluid=w["fluid"],
        rooms=w["rooms"],
        session=w["session"],
        tokenizer=w["tokenizer"],
    )


def save_passage_set(
    sheet_set: SheetSet, out: Path, raw_root: Path, rooms: Path, tokenizer: str, workers: int
) -> dict[str, dict[str, int]]:
    """Build every passage of `sheet_set` into `out` (which must not exist); returns passages per split and source."""
    if out.exists():
        raise FileExistsError(f"{out} exists; remove it or pass another --out")
    corpus = plan_corpus_pieces(sheet_set, raw_root)
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    jobs = [
        (source, split, i)
        for source, splits in sorted(sheet_set.passages.items())
        for split, n in sorted(splits.items())
        for i in range(n)
    ]
    counts: dict[str, dict[str, int]] = {}
    files: dict[tuple[str, str], object] = {}
    init = (sheet_set, corpus, str(raw_root), str(rooms), tokenizer)
    with get_context("spawn").Pool(workers, _init_worker, init, maxtasksperchild=TASKS_PER_WORKER) as pool:
        for done, result in enumerate(pool.imap(_run_job, jobs, chunksize=4), 1):
            record = result["passage"]
            split = record["split"]
            split_dir = tmp / split
            for name, rows in (("passages", [record]), ("windows", result["windows"])):
                if (split, name) not in files:
                    split_dir.mkdir(parents=True, exist_ok=True)
                    files[(split, name)] = (split_dir / f"{name}.jsonl").open("w")
                for row in rows:
                    files[(split, name)].write(json.dumps(row) + "\n")
            if split in AUDIO_SPLITS:
                audio_dir = split_dir / "audio"
                audio_dir.mkdir(exist_ok=True)
                (audio_dir / f"{record['id'].replace(':', '_')}.flac").write_bytes(result["flac"])
            by_source = counts.setdefault(split, {})
            by_source[record["source"]] = by_source.get(record["source"], 0) + 1
            if done % 200 == 0:
                print(f"{done}/{len(jobs)} passages", flush=True)
    for f in files.values():
        f.close()
    meta = {"set": asdict(sheet_set), "counts": counts, "features_version": NOTE_MODEL_VERSION}
    (tmp / "set.json").write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(tmp, out)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", type=Path, required=True, help="a passage-set JSON (mtx/sheet/sets/)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, help="defaults to $MTX_DATA_ROOT")
    parser.add_argument("--workers", type=int, help="pool size; default: what memory and CPUs allow")
    parser.add_argument("--max-memory-gb", type=float, help="memory the pool may use; default: what is free")
    parser.add_argument("--tokenizer", default=TOKENIZER_REPO, help="tokenizer.json, its directory, or a Hub repo")
    parser.add_argument("--rooms", type=Path, help=f"room bank directory; defaults to <data-root>/{ROOMS_DEFAULT}")
    args = parser.parse_args()
    sheet_set = load_sheet_set(args.set)
    data_root = resolve_data_root(args.data_root)
    raw_root = data_root / "raw"
    soundfonts = require_soundfonts(raw_root, sheet_set.soundfonts).values()
    peak_gb = WORKER_BASE_GB + max(sf.path.stat().st_size for sf in soundfonts) / 2**30
    workers = resolve_workers(args.workers, peak_gb, args.max_memory_gb)
    counts = save_passage_set(
        sheet_set, args.out.resolve(), raw_root, args.rooms or data_root / ROOMS_DEFAULT, args.tokenizer, workers
    )
    print(json.dumps({"out": str(args.out), "workers": workers, "counts": counts}))


if __name__ == "__main__":
    main()
