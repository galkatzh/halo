"""What a run is, for every platform: the smoke tiers and the full run, the stages each runs in which image on how
many GPUs, and which stages may run side by side on separate nodes.

A pipeline is a list of steps; the calls of one step are independent (each on its own node where the platform
has several), and a step starts when the previous one finished. Training stages never span nodes.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeVar

import yaml
from mtx.evaluate.general import THINKING_MODES

HALO_VERSION = "1.3.0"
HALO_IMAGES = {
    "hopper": f"public.ecr.aws/whitecircle/halo:hopper-{HALO_VERSION}",
    "blackwell": f"public.ecr.aws/whitecircle/halo:blackwell-{HALO_VERSION}",
}
VLLM_IMAGE = f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_VERSION}"
GPU_ARCH = {"H100": "hopper", "H200": "hopper", "B200": "blackwell", "B300": "blackwell"}
# The image each stage needs: Halo trains, vLLM serves, and the CPU stages need pyarrow or the Hub client only.
STAGE_IMAGE = {
    "convert": "halo",
    "pull-data": "halo",
    "push-data": "halo",
    "sft": "halo",
    "grpo": "halo",
    "push-model": "halo",
    "pull-model": "halo",
    "publish-model": "halo",
    "heuristic": "halo",
    "check-recipes": "halo",
    "sample": "vllm",
    "eval": "vllm",
    "general-data": "halo",
    "general-eval": "vllm",
    "general-compare": "halo",
    "sheet-eval": "vllm",
}
# Where the launchers put this checkout's scripts/music_transcription and recipes inside an image, and the image's own
# PYTHONPATH, which a job's PYTHONPATH must keep (vLLM's patches load from it).
IMAGE_CODE_ROOT = "/mtx-code"
IMAGE_PYTHONPATH = {"halo": "/workspace", "vllm": "/opt/vllm_patches:/opt/nccl_compat"}
# A stage that runs out of time resumes when started again, so these bound a hang, not the work.
STAGE_TIMEOUT_HOURS = {"sft": 20, "grpo": 8, "sample": 4, "eval": 4, "general-eval": 4, "sheet-eval": 4}
CPU_STAGE_TIMEOUT_HOURS = 2
SFT_RECIPE = "examples/sft/nemotron_h/music-transcription-lightning-ep8-lora.yaml"
SFT_CUT_RECIPE = "examples/sft/nemotron_h/music-transcription-lightning-cut9-ep2-lora-smoke.yaml"
GRPO_RECIPE = "examples/grpo/offline/nemotron_h/music-transcription-lightning-ep8-grpo.yaml"
GRPO_LORA_RECIPE = "examples/grpo/offline/nemotron_h/music-transcription-lightning-ep8-grpo-lora.yaml"

T = TypeVar("T")  # a platform's handle on a started stage
V = TypeVar("V")


@dataclass(frozen=True, slots=True)
class Tier:
    gpus: int  # per node, for every GPU stage
    eval_sets: tuple[str, ...]
    sft_recipe: str | None = None  # None: no training, only the data, the baseline and the recipe parse
    grpo_recipe: str | None = None
    rounds: int = 0
    prompts_per_round: int = 0
    k: int = 0
    tp: int = 1  # tensor-parallel size of each vLLM replica
    sft_overrides: tuple[str, ...] = ()  # Halo `key=value` overrides on the recipe
    grpo_overrides: tuple[str, ...] = ()
    eval_limit: int | None = None
    keep_tied_groups: bool = False
    eval_base: bool = False
    temperatures: tuple[float, ...] = (1.0,)  # sampling temperature per RL round, or one for every round
    loss_types: tuple[str, ...] = ()  # Halo GRPO loss_type per round, or one for every round; () keeps the recipe's


TIERS = {
    # CPU only, in the images: the data conversion, the heuristic baseline and Halo's parse of every recipe.
    "tier0": Tier(gpus=0, eval_sets=("eval-mini",)),
    # Two GPUs, minutes: the whole chain on Lightning cut to 9 layers.
    "tier1": Tier(
        gpus=2,
        eval_sets=("eval-mini",),
        sft_recipe=SFT_CUT_RECIPE,
        grpo_recipe=GRPO_RECIPE,
        rounds=1,
        prompts_per_round=16,
        k=4,
        tp=1,
        grpo_overrides=("expert_parallel_size=2", "gradient_accumulation_steps=2", "max_steps=3", "warmup_steps=0"),
        eval_limit=32,
        keep_tied_groups=True,
    ),
    # Two GPUs, about half an hour: LoRA SFT of the full model at ep2 on ~5k clips, then its eval. Whether the
    # model learns the task, and the step time a full run is sized by, for a quarter of an 8-GPU node's price.
    "probe": Tier(
        gpus=2,
        eval_sets=("eval-mini",),
        sft_recipe=SFT_RECIPE,
        tp=1,
        sft_overrides=(
            "expert_parallel_size=2",
            "gradient_accumulation_steps=4",
            "max_steps=150",
            "save_steps=150",
            "eval_strategy=no",
        ),
    ),
    # Two GPUs, about two and a half hours: one SFT epoch at the 8-GPU recipe's batch (64 packs a step, through
    # accumulation), then its evals; the RL rounds start from it later.
    "sft": Tier(
        gpus=2,
        eval_sets=("eval-mini", "eval-full"),
        sft_recipe=SFT_RECIPE,
        tp=1,
        sft_overrides=("expert_parallel_size=2", "gradient_accumulation_steps=32"),
    ),
    # Two GPUs: the `sft` tier, then one round of LoRA GRPO (1024 prompts x 8, 64 completions a step through
    # accumulation), the round's evals and the base model's. A run of the `sft` tier resumes into it. Checkpoints
    # are chosen on val; eval-full, from the test split, is the reported score.
    "rl": Tier(
        gpus=2,
        eval_sets=("val", "eval-mini", "eval-full"),
        sft_recipe=SFT_RECIPE,
        grpo_recipe=GRPO_LORA_RECIPE,
        rounds=1,
        prompts_per_round=1024,
        k=8,
        tp=1,
        sft_overrides=("expert_parallel_size=2", "gradient_accumulation_steps=32"),
        grpo_overrides=("expert_parallel_size=2", "gradient_accumulation_steps=32"),
        eval_base=True,
    ),
    # One 8-GPU node, the full model, a handful of steps per stage.
    "tier2": Tier(
        gpus=8,
        eval_sets=("eval-mini",),
        sft_recipe=SFT_RECIPE,
        grpo_recipe=GRPO_RECIPE,
        rounds=1,
        prompts_per_round=32,
        k=4,
        tp=2,
        sft_overrides=("max_steps=8", "save_steps=8", "eval_strategy=no", "warmup_steps=0"),
        grpo_overrides=("gradient_accumulation_steps=1", "max_steps=4", "warmup_steps=0"),
        keep_tied_groups=True,
    ),
    "full": Tier(
        gpus=8,
        eval_sets=("eval-mini", "eval-full"),
        sft_recipe=SFT_RECIPE,
        grpo_recipe=GRPO_RECIPE,
        rounds=4,
        prompts_per_round=1024,
        k=8,
        tp=2,
        eval_base=True,
    ),
}


@dataclass(frozen=True, slots=True)
class StageCall:
    stage: str
    args: tuple[str, ...]
    gpus: int
    background: bool = False  # nothing waits on it but the end of the run: evals and baselines

    @property
    def image(self) -> str:
        return STAGE_IMAGE[self.stage]

    @property
    def timeout_hours(self) -> int:
        return STAGE_TIMEOUT_HOURS.get(self.stage, CPU_STAGE_TIMEOUT_HOURS)

    def argv(self, run_dir: str) -> list[str]:
        """The stage runner's command line inside the image."""
        return ["--run_dir", run_dir, self.stage, *self.args]


@dataclass(frozen=True, slots=True)
class DataSource:
    """Exactly one of: a converted dataset repo (`push-data` output), a clip build on the Hub, or a clip build
    directory the stage's machine can read."""

    data_repo: str | None = None
    build_repo: str | None = None
    build_dir: str | None = None
    revision: str | None = None

    def __post_init__(self) -> None:
        if sum(v is not None for v in (self.data_repo, self.build_repo, self.build_dir)) != 1:
            raise ValueError("give exactly one of data_repo, build_repo and build_dir")
        if self.revision and self.build_dir:
            raise ValueError("revision names a Hub revision; build_dir is a directory")

    def build_call(self) -> StageCall:
        revision = ("--revision", self.revision) if self.revision else ()
        if self.data_repo is not None:
            return StageCall("pull-data", ("--repo", self.data_repo, *revision), 0)
        if self.build_repo is not None:
            return StageCall("convert", ("--build_repo", self.build_repo, *revision), 0)
        return StageCall("convert", ("--build_dir", self.build_dir), 0)


@dataclass(frozen=True, slots=True)
class Overrides:
    """Per-run Halo overrides on top of a tier's, e.g. one point of a learning-rate sweep."""

    sft: tuple[str, ...] = ()
    grpo: tuple[str, ...] = ()


def resolve_base_model(code_root: Path, tier: Tier) -> str:
    """The model the SFT recipe starts from, read off the recipe so it has one home."""
    return yaml.safe_load((code_root / tier.sft_recipe).read_text())["model_name_or_path"]


def named_recipe_runs() -> list[tuple[str, str, str, tuple[str, ...]]]:
    """`(tier, method, recipe, overrides)` for every training stage a tier launches."""
    runs = []
    for name, tier in TIERS.items():
        if tier.sft_recipe:
            runs.append((name, "sft", tier.sft_recipe, tier.sft_overrides))
        if tier.grpo_recipe:
            runs.append((name, "grpo", tier.grpo_recipe, tier.grpo_overrides))
    return runs


def resolve_per_round(values: tuple[V, ...], rounds: int, what: str) -> tuple[V, ...]:
    """`values` for rounds 1..`rounds`: a single value is every round's, otherwise there must be one per round."""
    if len(values) == 1:
        return values * rounds
    if len(values) != rounds:
        raise ValueError(f"{len(values)} values of {what} for {rounds} RL rounds: give one, or one per round")
    return values


def _set_args(overrides: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(arg for o in overrides for arg in ("--set", o))


def build_pipeline(
    tier: Tier, data: DataSource, base_model: str | None, overrides: Overrides, *, baselines: bool = True
) -> list[list[StageCall]]:
    """The steps of one run, each a list of `StageCall`s that may run at once.

    Each policy's evals run in the background beside the next round, so eval never holds up training. `baselines`
    adds the heuristic and the base model's evals, which every point of a sweep shares and one run needs to do.
    """
    eval_limit = ("--limit", str(tier.eval_limit)) if tier.eval_limit else ()
    serve = ("--tp", str(tier.tp))

    def evals(model: str, *, background: bool) -> list[StageCall]:
        return [
            StageCall("eval", ("--model", model, "--eval_set", s, *serve, *eval_limit), tier.gpus, background)
            for s in tier.eval_sets
        ]

    first = []
    if baselines:
        first += [StageCall("heuristic", ("--eval_set", s, *eval_limit), 0, background=True) for s in tier.eval_sets]
    if tier.sft_recipe is None:
        return [[data.build_call()], [*first, StageCall("check-recipes", (), 0)]]
    if baselines and tier.eval_base:
        first += evals(base_model, background=True)
    sft_sets = _set_args(tier.sft_overrides + overrides.sft)
    sft = StageCall("sft", ("--recipe", tier.sft_recipe, "--nproc", str(tier.gpus), *sft_sets), tier.gpus)
    steps = [[data.build_call()], [sft, *first]]
    policy = "sft"
    temperatures = resolve_per_round(tier.temperatures, tier.rounds, "temperature")
    loss_types = resolve_per_round(tier.loss_types, tier.rounds, "loss_type") if tier.loss_types else ()
    for r in range(1, tier.rounds + 1):
        sample_args = ["--round", str(r), "--prompts_per_round", str(tier.prompts_per_round), "--k", str(tier.k)]
        sample_args += ["--temperature", str(temperatures[r - 1]), *serve]
        if tier.keep_tied_groups:
            sample_args.append("--keep_tied_groups")
        steps.append([StageCall("sample", tuple(sample_args), tier.gpus), *evals(policy, background=True)])
        grpo_sets = _set_args(tier.grpo_overrides + overrides.grpo)
        grpo_args = ("--round", str(r), "--recipe", tier.grpo_recipe, "--nproc", str(tier.gpus), *grpo_sets)
        if loss_types:
            grpo_args += ("--loss_type", loss_types[r - 1])
        steps.append([StageCall("grpo", grpo_args, tier.gpus)])
        policy = f"round-{r}"
    steps.append(evals(policy, background=False))
    return steps


def build_general_pipeline(
    base_model: str, models: Sequence[str], *, gpus: int, tp: int, thinking: Sequence[str]
) -> list[list[StageCall]]:
    """The general-regression check: its rows, then every model's answers side by side (the base's included), then
    each model's paired comparison with the base."""
    modes = ("--thinking", *thinking)
    evals = [StageCall("general-eval", ("--model", m, "--tp", str(tp), *modes), gpus) for m in (base_model, *models)]
    compares = [StageCall("general-compare", ("--base", base_model, "--model", m, *modes), 0) for m in models]
    return [[StageCall("general-data", (), 0)], evals, compares]


def parse_sweep(spec: str | None) -> list[tuple[str, Overrides]]:
    """`[sft:|grpo:]key=v1,v2,...` -> one `(run suffix, Overrides)` per value; no spec is one unsuffixed run."""
    if not spec:
        return [("", Overrides())]
    target, _, assignment = spec.rpartition(":")
    key, sep, values = assignment.partition("=")
    if target not in ("", "sft", "grpo") or not sep or not key or not values:
        raise ValueError(f"--sweep {spec!r} is not [sft:|grpo:]key=v1,v2,...")
    runs = []
    for value in values.split(","):
        override = (f"{key}={value}",)
        runs.append((f"-{key}-{value}", Overrides(grpo=override) if target == "grpo" else Overrides(sft=override)))
    return runs


def resolve_tier(
    tier_name: str,
    *,
    rounds: int | None = None,
    temperatures: tuple[float, ...] | None = None,
    loss_types: tuple[str, ...] | None = None,
) -> Tier:
    """The tier `tier_name` with its count of RL rounds, sampling temperatures and GRPO loss types replaced where
    given; raises ValueError on a tier that runs no RL rounds or on values that do not fit its rounds."""
    tier = TIERS[tier_name]
    given = {"rounds": rounds, "temperatures": temperatures, "loss_types": loss_types}
    if tier.grpo_recipe is None and any(v is not None for v in given.values()):
        raise ValueError(f"{tier_name} runs no RL rounds: --rounds, --temperature and --loss_type do not apply")
    if rounds is not None:
        if rounds < 1:
            raise ValueError(f"--rounds {rounds}: the count is below 1")
        tier = replace(tier, rounds=rounds)
    if temperatures is not None:
        if not temperatures or min(temperatures) <= 0:
            raise ValueError(f"--temperature {temperatures}: every temperature must be above 0")
        tier = replace(tier, temperatures=tuple(temperatures))
    if loss_types is not None:
        tier = replace(tier, loss_types=tuple(loss_types))
    resolve_per_round(tier.temperatures, tier.rounds, "temperature")
    if tier.loss_types:
        resolve_per_round(tier.loss_types, tier.rounds, "loss_type")
    return tier


def build_runs(
    run_name: str,
    tier_name: str,
    data: DataSource,
    sweep: str | None,
    code_root: Path,
    *,
    rounds: int | None = None,
    temperatures: tuple[float, ...] | None = None,
    loss_types: tuple[str, ...] | None = None,
) -> list[tuple[str, list[list[StageCall]]]]:
    """`(run name, steps)` of a tier, one run per sweep value; the first run alone does the baselines. `rounds`,
    `temperatures` and `loss_types` replace the tier's own (`resolve_tier`)."""
    tier = resolve_tier(tier_name, rounds=rounds, temperatures=temperatures, loss_types=loss_types)
    if tier.sft_recipe is None:
        if sweep:
            raise ValueError(f"{tier_name} trains nothing to sweep")
        return [(run_name, build_pipeline(tier, data, None, Overrides()))]
    base_model = resolve_base_model(code_root, tier)
    return [
        (f"{run_name}{suffix}", build_pipeline(tier, data, base_model, overrides, baselines=i == 0))
        for i, (suffix, overrides) in enumerate(parse_sweep(sweep))
    ]


def add_run_args(parser: argparse.ArgumentParser) -> None:
    """The `tier`, `general` and `stage` commands every platform's launcher takes, read back by
    `build_runs_from_args`."""
    sub = parser.add_subparsers(dest="mode", required=True)
    tier = sub.add_parser("tier", help="A whole tier: data, SFT, the RL rounds and the evals.")
    tier.add_argument("tier", choices=sorted(TIERS))
    source = tier.add_mutually_exclusive_group(required=True)
    source.add_argument("--build_dir", help="A clip build directory the stage's machine reads.")
    source.add_argument("--build_repo", help="A Hub dataset repo holding a clip build.")
    source.add_argument("--data_repo", help="A Hub dataset repo of converted data (launch.stages push-data).")
    tier.add_argument("--revision", help="Revision of the Hub repo.")
    tier.add_argument("--sweep", help="[sft:|grpo:]key=v1,v2: one run per value.")
    tier.add_argument("--rounds", type=int, help="RL rounds, in place of the tier's own count.")
    tier.add_argument(
        "--temperature",
        type=float,
        nargs="+",
        help="Sampling temperature of the RL rounds, one for all or one per round, in place of the tier's.",
    )
    tier.add_argument(
        "--loss_type",
        nargs="+",
        help="Halo offline-GRPO loss_type (grpo, dapo, dr_grpo), one for all rounds or one per round; default: "
        "the recipe's. A run keeps its rounds' loss types: train another in a run of its own name.",
    )
    general = sub.add_parser("general", help="The general-regression check: GSM8K and MMLU, models vs the base.")
    general.add_argument(
        "--model", dest="models", action="append", required=True, help="sft, round-<n>, or a Hub id; repeatable."
    )
    general.add_argument("--base", help="The base model (default: the one the SFT recipe starts from).")
    general.add_argument("--eval_gpus", type=int, default=1, help="GPUs per model's eval (default: %(default)s).")
    general.add_argument("--tp", type=int, default=1, help="Tensor-parallel size of each vLLM replica.")
    general.add_argument("--thinking", nargs="+", choices=sorted(THINKING_MODES), default=list(THINKING_MODES))
    stage = sub.add_parser("stage", help="One stage: the launch.stages arguments after the run directory.")
    stage.add_argument("--stage_gpus", type=int, default=8, help="GPUs the stage gets; 0 runs it on a CPU.")
    stage.add_argument("stage_args", nargs=argparse.REMAINDER, help="-- <stage> [stage flags]")


def build_runs_from_args(args: argparse.Namespace, code_root: Path) -> list[tuple[str, list[list[StageCall]]]]:
    if args.mode == "tier":
        data = DataSource(args.data_repo, args.build_repo, args.build_dir, args.revision)
        return build_runs(
            args.run_name,
            args.tier,
            data,
            args.sweep,
            code_root,
            rounds=args.rounds,
            temperatures=tuple(args.temperature) if args.temperature else None,
            loss_types=tuple(args.loss_type) if args.loss_type else None,
        )
    if args.mode == "general":
        base = args.base or resolve_base_model(code_root, TIERS["sft"])
        steps = build_general_pipeline(base, args.models, gpus=args.eval_gpus, tp=args.tp, thinking=args.thinking)
        return [(args.run_name, steps)]
    stage_args = args.stage_args[1:] if args.stage_args[:1] == ["--"] else args.stage_args
    if not stage_args:
        raise ValueError("stage needs the launch.stages arguments: stage -- <stage> [flags]")
    return [(args.run_name, [[StageCall(stage_args[0], tuple(stage_args[1:]), args.stage_gpus)]])]


def run_pipeline(steps: list[list[StageCall]], start: Callable[[StageCall], T], wait: Callable[[T], None]) -> None:
    """Run the steps in order on a platform: `start` launches a call and `wait` raises if it failed.

    A step's calls start together and its foreground calls finish before the next step starts; background calls are
    waited for at the end, and their failures raise there, together, after the rest of the run.
    """
    background = []
    for step in steps:
        started = [(call, start(call)) for call in step]
        for call, handle in started:
            if call.background:
                background.append((call, handle))
            else:
                wait(handle)
    failures = []
    for call, handle in background:
        try:
            wait(handle)
        except Exception as e:  # every background failure is reported, not only the first
            failures.append(f"{call.stage} {' '.join(call.args)}: {e}")
    if failures:
        raise RuntimeError(f"{len(failures)} background stage(s) failed:\n" + "\n".join(failures))
