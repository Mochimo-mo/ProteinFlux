#!/usr/bin/env bash
# One-click demo: predict phosphorylation sites on human BK channel (Q08460).
#
# Usage:
#   bash run_demo.sh [--threshold 0.5] [--device cuda] [extra predict.py args...]
#
# All paths below point to artefacts that already exist in this repository.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"

PYTHON="${PYTHON:-python}"

MODEL="${REPO_ROOT}/phos_st_data_ptms_output_Dual_attention_win63-3-25_trans8/pho_st_model.pt"
CONFIG="${REPO_ROOT}/phosphorylation_st_config2.json"
FEATURES="${REPO_ROOT}/QT/BK/Q08460esm_features.h5"
POSITIONS="${REPO_ROOT}/QT/BK/Q08460.positions.csv"
OUT_DIR="${OUT_DIR:-${SCRIPT_DIR}/prediction_output}"

for path in "${MODEL}" "${CONFIG}" "${FEATURES}" "${POSITIONS}"; do
    if [[ ! -e "${path}" ]]; then
        echo "[error] Required file not found: ${path}" >&2
        exit 1
    fi
done

echo "[demo] PTM type : phosphorylation"
echo "[demo] Protein  : Q08460 (human BK channel)"
echo "[demo] Model    : ${MODEL}"
echo "[demo] Output   : ${OUT_DIR}"
echo

"${PYTHON}" "${SCRIPT_DIR}/predict.py" \
    --model "${MODEL}" \
    --config "${CONFIG}" \
    --features "${FEATURES}" \
    --positions "${POSITIONS}" \
    --out_dir "${OUT_DIR}" \
    "$@"
