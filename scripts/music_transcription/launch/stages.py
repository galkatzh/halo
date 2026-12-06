"""Run one stage of a music-transcription run against its run directory, inside the image the stage needs.

  PYTHONPATH=<repo>/scripts/music_transcription:$PYTHONPATH python3 -m launch.stages --run_dir <dir> <stage> [...]
Stages: convert, pull-data, push-data, check-recipes, general-data (Halo image: pyarrow, Halo); sft, grpo (Halo image,
torchrun from --halo_root); sample, eval, general-eval, sheet-eval (vLLM image); heuristic, push-model, pull-model,
publish-model, general-compare (either). A finished stage leaves `done.json` (eval: `report.json`) and is skipped when run again; sft
and grpo resume from their last complete checkpoint, sample and eval from the prompts already written. Hub repos are
named by flag and must already exist.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
from fnmatch import fnmatch
from pathlib import Path

import yaml
from huggingface_hub import HfApi, RepoFile, snapshot_download
from mtx.evaluate.general import SETS_MANIFEST, THINKING_MODES, resolve_mode_dir
from mtx.evaluate.generation import load_jsonl
from mtx.rl.rounds import RunLayout, load_done, resolve_policy, save_done, select_round_prompts
from mtx.train.checkpoints import find_last_checkpoint, verify_servable

from launch.bucket_uploads import (
    delete_bucket_dir,
    open_staging_dir,
    publish_staging_dir,
    resolve_bucket_path,
    wait_for_job_uploads,
)

CODE_ROOT = Path(__file__).resolve().parents[3]  # the checkout: examples/ and scripts/music_transcription/
DATA_MANIFEST = "manifest.json"
SFT_ROWS = "sft.jsonl"
RL_PROMPTS = "rl_prompts.jsonl"
ROUND_PROMPTS = "prompts.jsonl"
GENERAL_SETS = "general"  # the general-regression rows, under the run's data directory
# What `convert --build_repo` downloads of a clip build: the eval set ids and the shards, as the build directory has them.
CLIP_BUILD_PATTERNS = ["eval_sets.json", "*/part-*.parquet"]
# What a policy upload carries: the servable checkpoint, not the resume adapter or a torn save.
CHECKPOINT_UPLOAD_IGNORE = ["resume_adapter/*", "resume_adapter.json", "_*", "*.pt", "done.json"]
# What a public upload leaves out besides: the model card and the training statistics, which stay with the run.
PUBLIC_UPLOAD_IGNORE = [*CHECKPOINT_UPLOAD_IGNORE, "README.md", "trainer_state.json", "moe_expert_token_counts.json"]
_ROUND_REF = re.compile(r"^round-(\d+)$")
# A done.json checkpoint published to a public Hub repo, to free the bucket's private storage: hf://models/<repo>/<tag>.
_HUB_CHECKPOINT = re.compile(r"^hf://models/([^/]+/[^/]+)/([^/]+)$")
HUB_CHECKPOINT_ROOT = Path("/tmp/mtx-hub")  # on the job's own disk


def run_command(command: list[str], *, cwd: Path | None = None) -> None:
    print("+", shlex.join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def write_run_config(recipe: Path, path: Path, values: dict) -> Path:
    """The recipe with `values` written over keys it already has (a key it lacks raises), saved at `path`."""
    config = yaml.safe_load(recipe.read_text())
    unknown = sorted(set(values) - set(config))
    if unknown:
        raise KeyError(f"{recipe} has no {unknown}: this runner only fills keys a recipe declares")
    config.update(values)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def fetch_checkpoint(checkpoint: str) -> str:
    """A done.json checkpoint as a path a stage loads: one published to the Hub is downloaded first."""
    m = _HUB_CHECKPOINT.match(checkpoint)
    if m is None:
        return checkpoint
    repo, tag = m.groups()
    local = HUB_CHECKPOINT_ROOT / repo.replace("/", "__")
    snapshot_download(repo, allow_patterns=[f"{tag}/*"], local_dir=local)
    return str(local / tag)


def resolve_stage_dir(layout: RunLayout, ref: str) -> tuple[str, Path]:
    """`(tag, stage directory)` of `sft` or `round-<n>`."""
    if ref == "sft":
        return "sft", layout.sft
    if m := _ROUND_REF.match(ref):
        return f"round-{int(m.group(1)):02d}", layout.grpo(int(m.group(1)))
    raise ValueError(f"--model must be sft or round-<n>, got {ref!r}")


def resolve_model(layout: RunLayout, ref: str) -> tuple[str, str]:
    """`(tag, model)`: `sft` and `round-<n>` name this run's exports; anything else is a Hub id or path as given."""
    if ref == "sft":
        source = layout.sft
    elif m := _ROUND_REF.match(ref):
        source = layout.grpo(int(m.group(1)))
        ref = f"round-{int(m.group(1)):02d}"
    elif m := _HUB_CHECKPOINT.match(ref):
        return f"{m.group(1).replace('/', '__')}__{m.group(2)}", ref
    else:
        return ref.strip("/").replace("/", "__"), ref
    done = load_done(source)
    if done is None:
        raise FileNotFoundError(f"{ref} has not finished: {source} holds no done.json")
    return ref, done["checkpoint"]


def run_training(
    args: argparse.Namespace, script: str, recipe: Path, config_path: Path, values: dict, output_dir: Path
) -> None:
    """torchrun of a Halo training script from `--halo_root` writing `output_dir` (on HF Jobs through a local staging
    directory, published even when training fails, so a rerun resumes), then the export check and the done marker."""
    train_dir = open_staging_dir(output_dir)
    config = write_run_config(recipe, config_path, values | {"output_dir": str(train_dir)})
    command = ["torchrun", f"--nproc_per_node={args.nproc}", script, str(config), *(f"--{s}" for s in args.set)]
    if train_dir.exists() and any(train_dir.iterdir()):
        # An interrupted attempt: continue from its last complete checkpoint, or start over when it saved none.
        command += ["--resume_from_checkpoint=true", "--overwrite_output_dir=true"]
    try:
        run_command(command, cwd=Path(args.halo_root))
    finally:
        publish_staging_dir(train_dir, output_dir)
    trained = find_last_checkpoint(train_dir)
    verify_servable(trained)
    checkpoint = output_dir / trained.relative_to(train_dir)
    save_done(output_dir, {"checkpoint": str(checkpoint)})
    print(f"export: {checkpoint}", flush=True)


def verify_finished_sampling(done: dict, round_index: int, temperature: float) -> None:
    """Raise when the round's finished samples were drawn at another temperature than the one asked for now."""
    drawn = done.get("sampling", {}).get("temperature")
    if drawn is not None and drawn != temperature:
        raise ValueError(
            f"round {round_index} was sampled at temperature {drawn}, and this run asks {temperature}: pass the "
            "temperatures the run's rounds were sampled at, or sample in a run of another name"
        )


def verify_round_loss_type(config_path: Path, round_index: int, loss_type: str) -> None:
    """Raise when the round's config, written when it started training, names another loss type: a finished or
    interrupted round would be skipped or resumed under a loss it was not trained with."""
    if not config_path.exists():
        return
    trained = yaml.safe_load(config_path.read_text()).get("loss_type")
    if trained != loss_type:
        raise ValueError(
            f"round {round_index} of this run trains with loss_type {trained} ({config_path}), and this run asks "
            f"{loss_type}: pass the loss types its rounds trained with, or train in a run of another name"
        )


def stage_convert(layout: RunLayout, args: argparse.Namespace) -> None:
    """Convert the clip build into the run's datasets; on a converted run, add only the split eval sets it lacks."""
    converted = (layout.data / DATA_MANIFEST).exists()
    build_dir = args.build_dir
    if args.build_repo:
        build_dir = layout.root / "clips"
        snapshot_download(
            args.build_repo,
            repo_type="dataset",
            revision=args.revision,
            local_dir=build_dir,
            allow_patterns=CLIP_BUILD_PATTERNS,
        )
    command = [sys.executable, "-m", "mtx.train.convert", "--build_dir", str(build_dir), "--out_dir", str(layout.data)]
    if converted:
        command.append("--add_split_eval_sets")
    run_command(command + shlex.split(args.convert_args))


def stage_check_recipes(layout: RunLayout, args: argparse.Namespace) -> None:
    run_command([sys.executable, "-m", "launch.recipe_check", "--code_root", str(CODE_ROOT)])


def stage_pull_data(layout: RunLayout, args: argparse.Namespace) -> None:
    snapshot_download(args.repo, repo_type="dataset", revision=args.revision, local_dir=layout.data)
    if not (layout.data / DATA_MANIFEST).exists():
        raise FileNotFoundError(f"{args.repo} holds no {DATA_MANIFEST}: it is not an mtx.train.convert output")


def stage_push_data(layout: RunLayout, args: argparse.Namespace) -> None:
    if not (layout.data / DATA_MANIFEST).exists():
        raise FileNotFoundError(f"{layout.data} holds no {DATA_MANIFEST}: convert first")
    HfApi().upload_folder(folder_path=layout.data, repo_id=args.repo, repo_type="dataset")


def stage_sft(layout: RunLayout, args: argparse.Namespace) -> None:
    """SFT on the run's rows, from the recipe's model or, with `--init`, from another export (e.g. a published round
    of an earlier run, to teach it a second task)."""
    if load_done(layout.sft):
        print(f"skip: {layout.sft} is done", flush=True)
        return
    values = {"dataset": [str(layout.data / args.rows)]}
    if args.init:
        values["model_name_or_path"] = fetch_checkpoint(resolve_model(layout, args.init)[1])
    run_training(
        args, "scripts/training/sft.py", CODE_ROOT / args.recipe, layout.configs / "sft.yaml", values, layout.sft
    )


def stage_sample(layout: RunLayout, args: argparse.Namespace) -> None:
    out = layout.samples(args.round)
    if done := load_done(out):
        verify_finished_sampling(done, args.round, args.temperature)
        print(f"skip: {out} is done", flush=True)
        return
    policy = resolve_policy(layout, args.round)
    prompts = select_round_prompts(
        load_jsonl(layout.data / RL_PROMPTS), args.round, args.prompts_per_round, args.prompt_seed
    )
    out.mkdir(parents=True, exist_ok=True)
    with (out / ROUND_PROMPTS).open("w") as f:
        for row in prompts:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    command = [sys.executable, "-m", "mtx.rl.sample", "--model", fetch_checkpoint(policy)]
    command += ["--prompts", str(out / ROUND_PROMPTS)]
    command += ["--output_dir", str(out), "--k", str(args.k), "--temperature", str(args.temperature)]
    # Unseeded: one seed for every request would give every prompt the same random draws.
    command += ["--gpus", args.gpus, "--tp", str(args.tp)]
    if args.keep_tied_groups:
        command.append("--keep_tied_groups")
    run_command(command + shlex.split(args.endpoint_args))
    save_done(out, {"policy": policy, **json.loads((out / "stats.json").read_text())})


def stage_grpo(layout: RunLayout, args: argparse.Namespace) -> None:
    if any(s.startswith("loss_type=") for s in args.set):
        raise ValueError("grpo takes the loss type as --loss_type, which the run's config records; not --set")
    out = layout.grpo(args.round)
    config_path = layout.configs / f"round-{args.round:02d}-grpo.yaml"
    recipe = CODE_ROOT / args.recipe
    loss_type = args.loss_type or yaml.safe_load(recipe.read_text())["loss_type"]
    verify_round_loss_type(config_path, args.round, loss_type)
    if load_done(out):
        print(f"skip: {out} is done", flush=True)
        return
    rows = layout.samples(args.round) / "grpo.jsonl"
    if not load_done(layout.samples(args.round)):
        raise FileNotFoundError(f"round {args.round} has no finished samples in {rows.parent}: run sample first")
    values = {"model_name_or_path": fetch_checkpoint(resolve_policy(layout, args.round)), "dataset": [str(rows)]}
    values["loss_type"] = loss_type
    run_training(args, "scripts/training/grpo/offline.py", recipe, config_path, values, out)


def stage_eval(layout: RunLayout, args: argparse.Namespace) -> None:
    tag, model = ("heuristic", None) if args.stage == "heuristic" else resolve_model(layout, args.model)
    retry = getattr(args, "retry_truncated", 0)
    if retry:
        tag = f"{tag}@retry{retry}-t{args.retry_temperature:g}"
    samples = getattr(args, "samples", 1)
    if samples > 1:
        tag = f"{tag}@samples{samples}-t{args.temperature:g}"
    if getattr(args, "repeat", 1) > 1:
        tag = f"{tag}@repeat-{args.repeat}"
    out = layout.eval_dir(tag, args.eval_set)
    if (out / "report.json").exists():
        print(f"skip: {out} has its report", flush=True)
        return
    model = model and fetch_checkpoint(model)
    command = [
        sys.executable,
        "-m",
        "mtx.evaluate.run",
        "--eval_set",
        str(layout.data / "eval" / f"{args.eval_set}.jsonl"),
    ]
    command += ["--output_dir", str(out)]
    if model is None:
        command.append("--heuristic")
    else:
        command += ["--model", model, "--gpus", args.gpus, "--tp", str(args.tp), *shlex.split(args.endpoint_args)]
    if retry:
        command += ["--retry_truncated", str(retry), "--retry_temperature", str(args.retry_temperature)]
    if samples > 1:
        command += ["--samples", str(samples), "--temperature", str(args.temperature)]
    if args.limit:
        command += ["--limit", str(args.limit)]
    run_command(command)


def stage_sheet_eval(layout: RunLayout, args: argparse.Namespace) -> None:
    """Grade a model's sheet music on a sheet eval set of run_dir/data/eval."""
    tag, model = resolve_model(layout, args.model)
    out = layout.eval_dir(tag, args.eval_set)
    if (out / "report.json").exists():
        print(f"skip: {out} has its report", flush=True)
        return
    eval_set = layout.data / "eval" / f"{args.eval_set}.jsonl"
    command = [sys.executable, "-m", "mtx.sheet.evaluate", "--eval_set", str(eval_set), "--output_dir", str(out)]
    command += ["--max_tokens", str(args.max_tokens), "--model", fetch_checkpoint(model)]
    command += ["--gpus", args.gpus, "--tp", str(args.tp), *shlex.split(args.endpoint_args)]
    if args.limit:
        command += ["--limit", str(args.limit)]
    run_command(command)


def stage_general_data(layout: RunLayout, args: argparse.Namespace) -> None:
    out = layout.data / GENERAL_SETS
    if (out / SETS_MANIFEST).exists():
        print(f"skip: {out} is built", flush=True)
        return
    run_command([sys.executable, "-m", "mtx.evaluate.general_sets", "--out_dir", str(out)])


def stage_general_eval(layout: RunLayout, args: argparse.Namespace) -> None:
    tag, model = resolve_model(layout, args.model)
    root = layout.eval_root(tag)
    if all((resolve_mode_dir(root, mode) / "report.json").exists() for mode in args.thinking):
        print(f"skip: {root} has the general reports", flush=True)
        return
    command = [sys.executable, "-m", "mtx.evaluate.general", "run", "--model", fetch_checkpoint(model)]
    command += ["--sets_dir", str(layout.data / GENERAL_SETS), "--output_root", str(root)]
    command += ["--thinking", *args.thinking]
    command += ["--gpus", args.gpus, "--tp", str(args.tp), *shlex.split(args.endpoint_args)]
    if args.limit:
        command += ["--limit", str(args.limit)]
    run_command(command)


def stage_general_compare(layout: RunLayout, args: argparse.Namespace) -> None:
    (base_tag, _), (tag, _) = resolve_model(layout, args.base), resolve_model(layout, args.model)
    command = [sys.executable, "-m", "mtx.evaluate.general", "compare"]
    command += ["--base_root", str(layout.eval_root(base_tag)), "--trained_root", str(layout.eval_root(tag))]
    command += ["--output_dir", str(layout.eval_root(tag) / f"general-vs-{base_tag}"), "--thinking", *args.thinking]
    run_command(command)


def stage_push_model(layout: RunLayout, args: argparse.Namespace) -> None:
    tag, checkpoint = resolve_model(layout, args.model)
    checkpoint = fetch_checkpoint(checkpoint)
    verify_servable(Path(checkpoint))
    HfApi().upload_folder(
        folder_path=checkpoint,
        repo_id=args.repo,
        path_in_repo=tag,
        ignore_patterns=CHECKPOINT_UPLOAD_IGNORE,
        commit_message=f"{layout.root.name}: {tag}",
    )


def stage_pull_model(layout: RunLayout, args: argparse.Namespace) -> None:
    """Fetch a policy another platform pushed, and mark its stage finished here so later stages resolve it."""
    tag, stage_dir = resolve_stage_dir(layout, args.model)
    local = layout.root / "hub" / args.repo.replace("/", "__")
    snapshot_download(args.repo, revision=args.revision, allow_patterns=[f"{tag}/*"], local_dir=local)
    verify_servable(local / tag)
    save_done(stage_dir, {"checkpoint": str(local / tag), "pulled_from": args.repo})


def stage_publish_model(layout: RunLayout, args: argparse.Namespace) -> None:
    """Move a policy of this run to a public Hub repo, to free private storage: upload its servable files (no model
    card, no training statistics) under its tag, check that every one landed at its size, point done.json at the
    repo, and delete the run's own copy. Later stages download it with `fetch_checkpoint`."""
    tag, stage_dir = resolve_stage_dir(layout, args.model)
    done = load_done(stage_dir)
    if done is None:
        raise FileNotFoundError(f"{args.model} has not finished: {stage_dir} holds no done.json")
    if _HUB_CHECKPOINT.match(done["checkpoint"]):
        print(f"skip: {args.model} is already at {done['checkpoint']}", flush=True)
        return
    checkpoint = Path(done["checkpoint"])
    verify_servable(checkpoint)
    api = HfApi()
    api.upload_folder(
        folder_path=checkpoint, repo_id=args.repo, path_in_repo=tag, ignore_patterns=PUBLIC_UPLOAD_IGNORE
    )
    files = {p.relative_to(checkpoint).as_posix(): p.stat().st_size for p in checkpoint.rglob("*") if p.is_file()}
    wanted = {rel: size for rel, size in files.items() if not any(fnmatch(rel, pat) for pat in PUBLIC_UPLOAD_IGNORE)}
    held = {
        f.path.removeprefix(f"{tag}/"): f.size
        for f in api.list_repo_tree(args.repo, path_in_repo=tag, recursive=True)
        if isinstance(f, RepoFile)
    }
    if held != wanted:
        different = sorted(k for k in wanted.keys() | held.keys() if wanted.get(k) != held.get(k))
        raise RuntimeError(f"{args.repo}/{tag} does not hold {checkpoint} whole: {different[:5]}")
    save_done(stage_dir, {**done, "checkpoint": f"hf://models/{args.repo}/{tag}", "published_from": str(checkpoint)})
    if (found := resolve_bucket_path(checkpoint)) is not None:
        delete_bucket_dir(*found, api=api)
    else:
        shutil.rmtree(checkpoint)
    print(f"published {checkpoint} to {args.repo}/{tag} and deleted the run's copy", flush=True)


STAGES = {
    "convert": stage_convert,
    "check-recipes": stage_check_recipes,
    "pull-data": stage_pull_data,
    "push-data": stage_push_data,
    "sft": stage_sft,
    "sample": stage_sample,
    "grpo": stage_grpo,
    "eval": stage_eval,
    "heuristic": stage_eval,
    "push-model": stage_push_model,
    "pull-model": stage_pull_model,
    "publish-model": stage_publish_model,
    "general-data": stage_general_data,
    "general-eval": stage_general_eval,
    "general-compare": stage_general_compare,
    "sheet-eval": stage_sheet_eval,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run_dir", type=Path, required=True, help="The run's directory (a volume or bucket path).")
    sub = parser.add_subparsers(dest="stage", required=True)

    p = sub.add_parser("convert", help="Clip build -> run_dir/data (mtx.train.convert).")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--build_dir", help="A clip build directory this machine reads.")
    source.add_argument("--build_repo", help="A Hub dataset repo holding a clip build, downloaded to run_dir/clips.")
    p.add_argument("--revision", help="Revision of --build_repo.")
    p.add_argument("--convert_args", default="", help="Extra mtx.train.convert flags, one string.")
    sub.add_parser("check-recipes", help="Parse every tier's recipes with Halo's parser (Halo image, no GPU).")
    for name, help_text in (("pull-data", "Hub dataset repo -> run_dir/data."), ("push-data", "run_dir/data -> Hub.")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--repo", required=True, help="Hub dataset repo id.")
        p.add_argument("--revision")

    for name, help_text in (("sft", "LoRA SFT from the recipe."), ("grpo", "One round of offline GRPO.")):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--recipe", required=True, help="Recipe path relative to the checkout.")
        p.add_argument("--nproc", type=int, default=8, help="GPUs of the one node the run trains on.")
        p.add_argument("--set", action="append", default=[], help="A Halo key=value override; repeatable.")
        p.add_argument("--halo_root", default="/workspace", help="Halo checkout torchrun starts from (the image's).")
        if name == "sft":
            p.add_argument("--rows", default=SFT_ROWS, help="Rows file of run_dir/data to train on.")
            p.add_argument("--init", help="Start from this export (sft, round-<n>, hf://models/<repo>/<tag>, a path).")
        if name == "grpo":
            p.add_argument("--round", type=int, required=True)
            p.add_argument("--loss_type", help="Halo offline-GRPO loss_type in place of the recipe's.")

    p = sub.add_parser("sample", help="Serve the round's policy and sample its GRPO groups.")
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--prompts_per_round", type=int, default=1024)
    p.add_argument("--prompt_seed", type=int, default=0, help="Seed of the pool's one shuffle, fixed per run.")
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--keep_tied_groups", action="store_true")

    for name, help_text in (("eval", "Score a model on an eval set."), ("heuristic", "Score the baseline.")):
        p = sub.add_parser(name, help=help_text)
        if name == "eval":
            p.add_argument("--model", required=True, help="sft, round-<n>, or a Hub id / path.")
            p.add_argument("--retry_truncated", type=int, default=0, help="Redraws of an answer cut at max_tokens.")
            p.add_argument("--retry_temperature", type=float, default=0.5)
            p.add_argument(
                "--repeat", type=int, default=1, help="Which run of the same eval this is: 2 and up score it again."
            )
            p.add_argument("--samples", type=int, default=1, help="Answers per clip, for mtx.evaluate.vote.")
            p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature of those answers.")
        p.add_argument("--eval_set", required=True, help="An eval set name of run_dir/data/eval.")
        p.add_argument("--limit", type=int)

    sub.add_parser("general-data", help="GSM8K and MMLU rows of the general-regression check -> run_dir/data.")
    p = sub.add_parser("general-eval", help="Score a model on the general-regression check, per thinking mode.")
    p.add_argument("--model", required=True, help="sft, round-<n>, a Hub id / path, or hf://models/<repo>/<tag>.")
    p.add_argument("--thinking", nargs="+", choices=sorted(THINKING_MODES), default=list(THINKING_MODES))
    p.add_argument("--limit", type=int, help="Items per benchmark (smoke runs).")
    p = sub.add_parser("general-compare", help="Paired bootstrap of a model's general scores against the base's.")
    p.add_argument("--base", required=True, help="The base model, as general-eval named it.")
    p.add_argument("--model", required=True, help="The trained model, as general-eval named it.")
    p.add_argument("--thinking", nargs="+", choices=sorted(THINKING_MODES), default=list(THINKING_MODES))

    p = sub.add_parser("sheet-eval", help="Grade a model's sheet music on a sheet eval set.")
    p.add_argument("--model", required=True, help="sft, round-<n>, a Hub id / path, or hf://models/<repo>/<tag>.")
    p.add_argument("--eval_set", required=True, help="A sheet eval set name of run_dir/data/eval.")
    p.add_argument("--max_tokens", type=int, default=8192)
    p.add_argument("--limit", type=int)

    for name in ("sample", "eval", "general-eval", "sheet-eval"):
        p = sub.choices[name]
        p.add_argument("--gpus", default="all")
        p.add_argument("--tp", type=int, default=2)
        p.add_argument("--endpoint_args", default="", help="Extra serving flags (mtx.evaluate.serving), one string.")

    p = sub.add_parser("push-model", help="Upload a policy of this run to a Hub model repo, under its tag.")
    p.add_argument("--model", required=True, help="sft or round-<n>.")
    p.add_argument("--repo", required=True)
    p = sub.add_parser("pull-model", help="Download a pushed policy and mark its stage finished.")
    p.add_argument("--model", required=True, help="sft or round-<n>.")
    p.add_argument("--repo", required=True)
    p.add_argument("--revision")
    p = sub.add_parser("publish-model", help="Move a policy to a public Hub repo, freeing the run's private copy.")
    p.add_argument("--model", required=True, help="sft or round-<n>.")
    p.add_argument("--repo", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    started = time.time()
    try:
        STAGES[args.stage](RunLayout(args.run_dir), args)
    finally:
        # Also after a failure: the checkpoints a rerun resumes from must reach the bucket.
        wait_for_job_uploads(args.run_dir, started)


if __name__ == "__main__":
    main()
