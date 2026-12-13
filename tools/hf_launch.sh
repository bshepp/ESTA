#!/usr/bin/env bash
# Bundle the working tree, upload it to a PRIVATE Hugging Face dataset repo, and
# launch tools/hf_job.sh on HF Jobs. Outputs land in <RUN_REPO>/runs/<RUN_TAG>/.
#
#   RUN_REPO=<user>/esta-runs RUN_TAG=qwen7b-2026-11-09 tools/hf_launch.sh
#
# One-time per model, upload its inputs (a refusal direction and its calibration):
#   hf upload <RUN_REPO> data/refusal_direction.pt inputs/<INPUTS>/refusal_direction.pt --repo-type dataset
#   hf upload <RUN_REPO> data/calibration.json     inputs/<INPUTS>/calibration.json     --repo-type dataset
#   hf upload <RUN_REPO> data/confidence_qa.json   inputs/confidence_qa.json            --repo-type dataset
#
# Optional: MODEL, LAYER, STEPS, INPUTS, RESPONSE_TOKENS, LADDER_SPLIT, LADDER_ITEMS, LADDER_FREE_TOKENS
# (see tools/hf_job.sh), FLAVOR (a10g-large),
# TIMEOUT (5h). Needs the `hf` CLI, logged in. Model weights are downloaded inside
# the job; nothing but code, probe sets, and the per-model inputs is uploaded.
set -euo pipefail

: "${RUN_REPO:?set RUN_REPO to a private HF dataset repo, e.g. <user>/esta-runs}"
: "${RUN_TAG:?set RUN_TAG to a name for this run}"
FLAVOR="${FLAVOR:-a10g-large}"
TIMEOUT="${TIMEOUT:-5h}"
IMAGE="${IMAGE:-ghcr.io/astral-sh/uv:python3.12-bookworm}"

cd "$(git rev-parse --show-toplevel)"
bundle="$(mktemp -d)/bundle.tar.gz"
tar -czf "$bundle" pyproject.toml README.md LICENSE src tools data/probe_sets data/validation_cases
hf repos create "$RUN_REPO" --repo-type dataset --private --exist-ok >/dev/null
hf upload "$RUN_REPO" "$bundle" "bundles/$RUN_TAG.tar.gz" --repo-type dataset >/dev/null

envs=(-e "RUN_REPO=$RUN_REPO" -e "RUN_TAG=$RUN_TAG")
for v in MODEL LAYER STEPS INPUTS RESPONSE_TOKENS LADDER_SPLIT LADDER_ITEMS LADDER_FREE_TOKENS; do
    [ -n "${!v:-}" ] && envs+=(-e "$v=${!v}")
done

hf jobs run --detach --flavor "$FLAVOR" --timeout "$TIMEOUT" --secrets HF_TOKEN "${envs[@]}" \
    "$IMAGE" bash -c '
set -e
uv pip install --system -q huggingface_hub
mkdir -p /work && cd /work
hf download "$RUN_REPO" "bundles/$RUN_TAG.tar.gz" --repo-type dataset --local-dir /tmp/b >/dev/null
tar --no-same-owner -xzf "/tmp/b/bundles/$RUN_TAG.tar.gz"
sed -i "s/[[:cntrl:]]*$//" tools/hf_job.sh
uv pip install --system -q -e ".[model]"
python -c "import torch, transformers; print(torch.__version__, transformers.__version__); assert torch.cuda.is_available(), \"no GPU visible\""
bash tools/hf_job.sh
'
