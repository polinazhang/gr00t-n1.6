#!/bin/bash
#SBATCH --job-name=gr00t-n16-franka
#SBATCH --output=/coc/testnvme/xzhang3205/tmp/gr00t-n16-franka-%J.out
#SBATCH --error=/coc/testnvme/xzhang3205/tmp/gr00t-n16-franka-%J.err
#SBATCH --partition=kira-lab
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus-per-node=a40:1
#SBATCH --qos=long
#SBATCH --time=3-00:00:00
#SBATCH --mem-per-gpu=45G
source ~/.bashrc
set -euo pipefail
REPO_ROOT=/coc/testnvme/xzhang3205/vla-adaptation;ROOT=${REPO_ROOT}/models/gr00t-n1.6;source "${ROOT}/.venv/bin/activate";cd "${REPO_ROOT}"
export PYTHONPATH=${REPO_ROOT}/static-inference:${REPO_ROOT}:${ROOT}:${PYTHONPATH:-} TMPDIR=/coc/testnvme/xzhang3205/tmp
: "${DATASET_DIR:?}" "${OUTPUT_DIR:?}";mkdir -p "${OUTPUT_DIR}" "${TMPDIR}"
"${ROOT}/.venv/bin/python" "${ROOT}/static_inference/run_franka_static_inference.py" --dataset-dir "${DATASET_DIR}" --output-dir "${OUTPUT_DIR}" --save-meta ${EXTRA_ARGS:-}
