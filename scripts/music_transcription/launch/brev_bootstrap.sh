#!/usr/bin/env bash
# Ready a Brev GPU VM (or any x86_64 GPU host with Docker) for the music-transcription runs, then hand the rest of
# the arguments to launch.docker_run. From the checkout's root:
#   bash scripts/music_transcription/launch/brev_bootstrap.sh <scratch dir on a large disk> \
#       --run_name t1 tier tier1 --build_repo <org>/<clip build>
# It checks the host with whitehalo, makes a host venv for the launcher (uv, requirements-train.txt), pulls the pinned
# images and runs the tier, or a stage, in containers. Export HF_TOKEN first to reach private repos.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    sed -n '2,7p' "$0" >&2
    exit 2
fi
scratch=$(realpath "$1")
shift

mtx_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
command -v docker >/dev/null || { echo "Docker is missing: Brev's GPU images ship it; install it first." >&2; exit 1; }
command -v uv >/dev/null || { echo "uv is missing: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }

mkdir -p "$scratch"
avail_gb=$(df -BG --output=avail "$scratch" | tail -1 | tr -dc '0-9')
if (( avail_gb < 400 )); then
    echo "$scratch has ${avail_gb} GB free; a run keeps the base model, two checkpoints per stage and the HF cache" \
        "(400 GB or more). Pick a larger disk." >&2
    exit 1
fi
export HALO_SCRATCH=$scratch

venv="$scratch/venv-mtx"
[[ -x "$venv/bin/python" ]] || uv venv --python 3.12 "$venv"
uv pip install --python "$venv/bin/python" -q -r "$mtx_dir/requirements-train.txt"
uvx whitehalo==1.3.0 doctor  # reads HALO_SCRATCH

cd "$mtx_dir"
exec "$venv/bin/python" -m launch.docker_run --scratch "$scratch" --pull "$@"
