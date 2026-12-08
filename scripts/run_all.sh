#!/usr/bin/env bash
#
# Reproduce the results in results/ from a clean environment.
#
#   bash scripts/run_all.sh smoke     # ~2 minutes, no dataset needed, proves the chain runs
#   bash scripts/run_all.sh main      # the paper's main result: H1 and H2, 3 seeds each
#   bash scripts/run_all.sh tables    # re-derive every table from existing run directories
#
# The default is `smoke`, because that is the one step a reader can run immediately.
#
# On Windows use Git Bash, or run the python commands directly: they are identical, only
# the venv path differs (.venv/Scripts/python.exe instead of .venv/bin/python).
#
# Every command below writes into results/ and every table in the paper is produced by
# one of them. Nothing in the paper comes from a number typed by hand.

set -euo pipefail

cd "$(dirname "$0")/.."
STAGE="${1:-smoke}"

# --- interpreter -----------------------------------------------------------
if   [ -x ".venv/Scripts/python.exe" ]; then PY=".venv/Scripts/python.exe"   # Windows
elif [ -x ".venv/bin/python" ];        then PY=".venv/bin/python"            # Linux/macOS
else
  echo "No .venv found. Create it first:"
  echo "    python -m venv .venv"
  echo "    .venv/Scripts/python -m pip install -r requirements.txt   # Windows"
  echo "    .venv/bin/python     -m pip install -r requirements.txt   # Linux / macOS"
  exit 1
fi

say() { printf '\n===== %s =====\n' "$1"; }

RUNS=results/runs
H1_SEEDS=(0 1 2)

# ---------------------------------------------------------------------------
case "$STAGE" in

smoke)
  say "environment"
  "$PY" -c "import torch, transformers, scipy, soundfile; print('torch', torch.__version__)"
  "$PY" -m pytest -q

  say "codec alignment on synthetic audio (no dataset needed)"
  "$PY" scripts/check_codec_alignment.py --synthetic 24 \
        --out results/codec_alignment_synthetic.csv

  say "WavLM frame geometry against the 20 ms label grid"
  "$PY" scripts/check_wavlm_frames.py --out results/wavlm_frame_alignment.txt

  say "model, loss and metrics end to end on synthetic audio"
  "$PY" scripts/check_model.py --out results/model_check.txt

  echo
  echo "Smoke run complete. No dataset was required."
  ;;

main)
  say "dataset integrity"
  "$PY" scripts/inspect_dataset.py --root data/PartialEdit \
        --out results/dataset_inspection.txt

  say "codec alignment on real speech, all 7 conditions"
  "$PY" scripts/check_codec_alignment.py --wav-dir data/PartialEdit/E1 --limit 200 \
        --out results/codec_alignment_real.csv

  say "precompute the compressed pool"
  "$PY" scripts/make_compressed_set.py --config configs/cpu_h2_augmented.yaml

  # The four model arms. cpu_h1_clean and cpu_h2_augmented are the hypothesis test;
  # cpu_b0_lfcc* and cpu_h1_clean_conv are the classical-baseline comparison and the
  # context control that makes it interpretable.
  for cfg in cpu_h1_clean cpu_h2_augmented              cpu_b0_lfcc cpu_b0_lfcc_nocontext cpu_h1_clean_conv; do
    for seed in "${H1_SEEDS[@]}"; do
      say "train $cfg seed $seed"
      "$PY" -m src.train --config "configs/$cfg.yaml" --seed "$seed" \
            --runs-dir "$RUNS"
      say "evaluate $cfg seed $seed"
      "$PY" -m src.evaluate --run "$RUNS/${cfg}_seed${seed}" \
            --split test --max-files 250 --confirm-test
    done
  done

  "$0" tables
  ;;

tables)
  say "aggregate seeds into the paper's tables"
  "$PY" scripts/aggregate_seeds.py \
        --runs "$RUNS"/cpu_h1_clean_seed* "$RUNS"/cpu_h2_augmented_seed* \
        --split test --out results/paper_tables.md

  say "localizer against the classical baseline, with context controlled"
  "$PY" scripts/model_comparison.py --runs-dir "$RUNS" --split test         --out results/model_comparison.md

  say "paired significance analysis"
  "$PY" scripts/paired_tests.py \
        --runs "$RUNS"/cpu_h1_clean_seed* "$RUNS"/cpu_h2_augmented_seed* \
        --split test --out results/paired_tests.md

  say "presentation figure"
  "$PY" demo/localize.py --run "$RUNS/cpu_h1_clean_seed0" \
        --from-dataset 0 --split test \
        --conditions clean opus_12k opus_6k \
        --out results/figures/demo_h1.png

  say "check the figures quoted in the paper against the run directories"
  "$PY" scripts/check_paper_numbers.py --quiet

  echo
  echo "Tables written: results/paper_tables.md, results/paired_tests.md,"
  echo "                results/model_comparison.md"
  echo "Every figure quoted in paper/paper.md was re-derived and matches."
  ;;

*)
  echo "unknown stage: $STAGE (expected smoke, main or tables)" >&2
  exit 2
  ;;
esac
