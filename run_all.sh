#!/usr/bin/env bash
# End-to-end AudioGuard pipeline: data -> features -> training -> evaluation.
# Usage: ./run_all.sh            (full run)
#        QUICK=1 ./run_all.sh    (2-epoch smoke test)
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-.venv/bin/python}
EPOCHS_ARG=""
if [ "${QUICK:-0}" = "1" ]; then EPOCHS_ARG="--epochs 2"; fi

echo "== 1/6 download RAVDESS";            bash scripts/download_ravdess.sh
echo "== 2/6 generate TTS deepfakes";      $PY scripts/generate_tts_fakes.py
echo "== 3/6 manifest + degraded copies";  $PY scripts/prepare_data.py
echo "== 4/6 feature extraction";          $PY scripts/extract_features.py
echo "== 5/6 training";
for v in fusion acoustic semantic; do $PY scripts/train.py --variant $v $EPOCHS_ARG; done
echo "== 6/6 evaluation";
$PY scripts/run_baselines.py
$PY scripts/evaluate.py
# v1 + v2 ensemble (needs the v1 checkpoint in runs_v1/fusion, included in the repo)
if [ -f runs_v1/fusion/model.pt ]; then $PY scripts/ensemble.py; fi
$PY scripts/summarize.py
