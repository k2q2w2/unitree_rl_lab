#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
UNITREE_RL_LAB_PATH="$( cd "${SCRIPT_DIR}/../.." &> /dev/null && pwd )"

if [[ -n "${CONDA_PREFIX:-}" ]]; then
    python_exe="${CONDA_PREFIX}/bin/python"
elif command -v python3 &> /dev/null; then
    python_exe="python3"
else
    python_exe="python"
fi

num_gpus="${NUM_GPUS:-}"
case "${1:-}" in
    --num_gpus|--nproc_per_node|-n)
        num_gpus="$2"
        shift 2
        ;;
esac

if [[ -z "${num_gpus}" ]]; then
    num_gpus="$("${python_exe}" - <<'PY'
import torch

count = torch.cuda.device_count()
print(count if count > 0 else 1)
PY
)"
fi

if [[ -n "${TORCHRUN_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    torchrun_args=(${TORCHRUN_ARGS})
else
    torchrun_args=(--standalone --nnodes=1)
fi

exec "${python_exe}" -m torch.distributed.run \
    "${torchrun_args[@]}" \
    --nproc_per_node="${num_gpus}" \
    "${UNITREE_RL_LAB_PATH}/scripts/rsl_rl/train.py" \
    --distributed \
    --headless \
    "$@"
