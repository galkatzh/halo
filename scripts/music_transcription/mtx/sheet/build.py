"""Build a passage set: compose or load pieces, render each passage once (or cut it from a recording), read it with
the note model, and write per split the passage records (features of the whole passage, reference notes and score)
and, for val and test, the passage audio.

    python -m mtx.sheet.build --set mtx/sheet/sets/sheet-v1.json --out DIR [--data-root DIR] [--workers N]

Sources: `sheet-generated` (composed per passage), `sheet-bach` (the music21 chorales, split by tune) and
`sheet-guitarset` (recordings, with reference scores from their annotations; one passage per excerpt).
Writes `<out>/<split>/passages.jsonl`, `<out>/<split>/audio/<id>.flac` for val and test, and
`<out>/set.json`; the output appears only once complete. Every passage is a pure function of the set's seed and its id.
`--add_labels DIR` instead adds bar grids and chords to the passages of a set built before records carried them,
replaying each performance without rendering it.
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
from mtx.fmt import NOTE_MODEL_VERSION, encode_notes, notes_from_seconds
from mtx.sheet.chords import build_annotated_segments, build_chord_segments
from mtx.sheet.compose import ComposedPiece, compose_piece
from mtx.sheet.corpora import CorpusPiece, load_bach_chorales
from mtx.sheet.guitarset import build_guitarset_score, resolve_guitarset_chords, resolve_guitarset_notes
from mtx.sheet.passages import (
    PASSAGE_FRAMES,
    PASSAGE_S,
    build_bar_grid,
    build_sheet_prompt,
    cut_passage_score,
    encode_sheet_answer,
    renumber_bars,
)
from mtx.sheet.perform import Performance, perform_piece
from mtx.sheet.score import encode_score

GENERATED_SOURCE = "sheet-generated"
BACH_SOURCE = "sheet-bach"
GUITARSET_SOURCE = "sheet-guitarset"
GENERATED_LICENSE = "CC0-1.0"
BACH_VAL_FRACTION, BACH_TEST_FRACTION = 0.1, 0.2  # of the chorale tunes; every harmonization of a tune shares one
AUDIO_SPLITS = ("val", "test")  # splits whose passage audio is kept, for end-to-end runs from audio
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
    bars: list[list[int]] | None  # beat frames per bar (`build_bar_grid`); None for a recording
    chords: list[tuple[int, int, str]] | None  # chord spans in frames; None where the source names no chords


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


def perform_passage(sheet_set: SheetSet, piece: ComposedPiece, passage_id: str) -> tuple[Performance, float]:
    """The performance of `piece` a passage is cut from, and the second the passage starts at in it."""
    performance = perform_piece(piece, build_rng(sheet_set.seed, "perform", passage_id))
    last_start = max(0.0, performance.quarter_times_s[-1] - PASSAGE_S)
    start_s = round(float(build_rng(sheet_set.seed, "start", passage_id).uniform(0.0, last_start)), 4)
    return performance, start_s


def build_passage_chords(piece: ComposedPiece, performance: Performance, start_s: float) -> list | None:
    """The chord spans of a passage of a composed piece; None for a piece with no progression (a corpus piece)."""
    if not piece.harmony:
        return None
    return build_chord_segments(piece.harmony, piece.key, performance.quarter_times_s, start_s)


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
    performance, start_s = perform_passage(sheet_set, piece, passage_id)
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
    bars = build_bar_grid(piece.score, performance.quarter_times_s, start_s)
    chords = build_passage_chords(piece, performance, start_s)
    render = {"tracks": tracks, "effects_tier": tier, "effects": chain}
    return PassageAudio(
        pcm, events, start_s, encode_score(score), piece_id, "synthetic", license_id, render, bars, chords
    )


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
        None,
        build_annotated_segments(resolve_guitarset_chords(doc), start_s),
    )


def resolve_composed_piece(
    sheet_set: SheetSet, source: str, split: Split, index: int, corpus: dict[tuple[str, Split], list]
) -> tuple[ComposedPiece, str, str]:
    """(piece, piece id, license) job `index` of a scored source (generated or Bach) performs."""
    if source == GENERATED_SOURCE:
        passage_id = f"{source}:{split}-{index:06d}"
        return compose_piece(f"{sheet_set.seed}:{passage_id}", sheet_set.bars), passage_id, GENERATED_LICENSE
    pieces: list[CorpusPiece] = corpus[(source, split)]
    chosen = pieces[index % len(pieces)]  # several passages per chorale: other starts, sounds and rooms
    return chosen.piece, chosen.piece_id, chosen.license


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
    piece, piece_id, license_id = resolve_composed_piece(sheet_set, source, split, index, corpus)
    return passage_id, render_passage(sheet_set, piece, piece_id, license_id, passage_id, fluid, rooms)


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
    """One passage: its record (features, reference notes and score) and its audio (FLAC bytes)."""
    passage_id, passage = resolve_passage_audio(sheet_set, source, split, index, corpus, fluid, rooms)
    frames_text = build_note_frames_text(pcm16_to_float(passage.pcm), SAMPLE_RATE, PASSAGE_FRAMES, session)
    notes = notes_from_seconds(passage.events, passage.start_s, PASSAGE_FRAMES)
    prompt_tokens, answer_tokens = count_tokens(
        tokenizer, [build_sheet_prompt(frames_text), encode_sheet_answer(notes, passage.score_text)]
    )
    record = {
        "id": passage_id,
        "source": source,
        "kind": passage.kind,
        "piece_id": passage.piece_id,
        "split": split,
        "license": passage.license,
        "start_s": passage.start_s,
        "duration_s": PASSAGE_S,
        "n_frames": PASSAGE_FRAMES,
        "frames": frames_text,
        "notes": encode_notes(notes),
        "score": passage.score_text,
        "prompt_tokens": prompt_tokens,
        "answer_tokens": answer_tokens,
        "render": passage.render,
        "bars": passage.bars,
        "chords": passage.chords,
    }
    return {"passage": record, "flac": encode_flac(passage.pcm, SAMPLE_RATE)}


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
    files: dict[str, object] = {}
    init = (sheet_set, corpus, str(raw_root), str(rooms), tokenizer)
    with get_context("spawn").Pool(workers, _init_worker, init, maxtasksperchild=TASKS_PER_WORKER) as pool:
        for done, result in enumerate(pool.imap(_run_job, jobs, chunksize=4), 1):
            record = result["passage"]
            split = record["split"]
            split_dir = tmp / split
            if split not in files:
                split_dir.mkdir(parents=True, exist_ok=True)
                files[split] = (split_dir / "passages.jsonl").open("w")
            files[split].write(json.dumps(record) + "\n")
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


def add_passage_labels(sheet_set: SheetSet, set_dir: Path, raw_root: Path) -> dict[str, int]:
    """Add bar grids and chords to the records of a built set, in place; returns passages given a bar grid per split.
    Raises when a replayed performance does not give the record's start and score: the set was built by other code or
    from another set file."""
    corpus = plan_corpus_pieces(sheet_set, raw_root)
    added: dict[str, int] = {}
    for path in sorted(set_dir.glob("*/passages.jsonl")):
        tmp = path.with_name(path.name + ".partial")
        with path.open() as src, tmp.open("w") as dst:
            for line in src:
                record = json.loads(line)
                source, rest = record["id"].split(":")
                split, index = rest.rsplit("-", 1)
                record["bars"] = None
                if source == GUITARSET_SOURCE:
                    excerpt = corpus[(source, split)][int(index)]
                    doc = json.loads(Path(excerpt.meta["annotation"]).read_text())
                    record["chords"] = build_annotated_segments(resolve_guitarset_chords(doc), record["start_s"])
                else:
                    piece, _, _ = resolve_composed_piece(sheet_set, source, split, int(index), corpus)
                    performance, start_s = perform_passage(sheet_set, piece, record["id"])
                    times = performance.quarter_times_s
                    score_text = encode_score(cut_passage_score(piece.score, times, start_s, PASSAGE_S))
                    if start_s != record["start_s"] or score_text != record["score"]:
                        raise ValueError(f"{record['id']}: the replayed performance is not the one {path} holds")
                    record["bars"] = build_bar_grid(piece.score, times, start_s)
                    record["chords"] = build_passage_chords(piece, performance, start_s)
                    added[split] = added.get(split, 0) + 1
                dst.write(json.dumps(record) + "\n")
        os.replace(tmp, path)
    return added


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set", type=Path, required=True, help="a passage-set JSON (mtx/sheet/sets/)")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path, help="where the new set goes")
    target.add_argument("--add_labels", type=Path, metavar="DIR", help="add bar grids and chords to the set in DIR")
    parser.add_argument("--data-root", type=Path, help="defaults to $MTX_DATA_ROOT")
    parser.add_argument("--workers", type=int, help="pool size; default: what memory and CPUs allow")
    parser.add_argument("--max-memory-gb", type=float, help="memory the pool may use; default: what is free")
    parser.add_argument("--tokenizer", default=TOKENIZER_REPO, help="tokenizer.json, its directory, or a Hub repo")
    parser.add_argument("--rooms", type=Path, help=f"room bank directory; defaults to <data-root>/{ROOMS_DEFAULT}")
    args = parser.parse_args()
    sheet_set = load_sheet_set(args.set)
    data_root = resolve_data_root(args.data_root)
    raw_root = data_root / "raw"
    if args.add_labels:
        added = add_passage_labels(sheet_set, args.add_labels, raw_root)
        print(json.dumps({"set": str(args.add_labels), "bars_added": added}))
        return
    soundfonts = require_soundfonts(raw_root, sheet_set.soundfonts).values()
    peak_gb = WORKER_BASE_GB + max(sf.path.stat().st_size for sf in soundfonts) / 2**30
    workers = resolve_workers(args.workers, peak_gb, args.max_memory_gb)
    counts = save_passage_set(
        sheet_set, args.out.resolve(), raw_root, args.rooms or data_root / ROOMS_DEFAULT, args.tokenizer, workers
    )
    print(json.dumps({"out": str(args.out), "workers": workers, "counts": counts}))


if __name__ == "__main__":
    main()
