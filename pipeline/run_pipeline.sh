#!/usr/bin/env bash
# Copyright 2026 Mingyu Jeong (rathmango)
# Licensed under the Apache License, Version 2.0.
# Adapted from Hyper Grey's and MASIHA's Apache-2.0 run_pipeline.sh (filter bank derived
# from J.d'Arc's GamAM-MLP, SNN derived from smallwave and Akshobhya).
#
# Deterministic offline CPU pipeline for the hybrid SNN + dual PoT filter-bank decoder:
#   bash pipeline/run_pipeline.sh train    <data_dir> [options...]
#   bash pipeline/run_pipeline.sh generate <session>
#   bash pipeline/run_pipeline.sh all      [<data_dir>] [options...]
#   bash pipeline/run_pipeline.sh          [--data-dir <data_dir>] [options...]  (defaults to `all`, using NEAT_DATA if unset)
#
# Options for `train` / `all`:
#   --data-dir <dir>         path to test-blanked sandbox NPZ directory (fallback: $NEAT_DATA)
#   --arm {3a,3b,3c,4a,4b,4c,4d,4e} pre-registered candidate arm (default: 4a (CLI --arm only; ignores ambient env))
#   --split {train,trainval} permitted data split (default: trainval for official regeneration; train for Gate 3-1/4-0a)
#   --seed-set {s0,s1,s2}    deterministic seed bundle (default: s0)
#   --steps <N>              override Stage-1 SNN base steps (default: 3000)
#   --qat-steps <N>          override Stage-2 sparse grid-8 QAT steps (default: 600)
#   --fb-steps <N>           override filter-bank QAT steps (default: arm preset; auto-scaled when --steps < 500)
set -euo pipefail

B="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${NEAT_PYTHON:-python3}"

# Force strict single-thread CPU / Intel AVX2 determinism (overriding any inherited thread counts)
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
if [[ "$(uname -m)" == "x86_64" || "$(uname -m)" == "amd64" ]]; then
  export ATEN_CPU_CAPABILITY=avx2
  export MKL_CBWR=AVX2
  export MKL_ENABLE_INSTRUCTIONS=AVX2
  export ONEDNN_MAX_CPU_ISA=AVX2
  export OPENBLAS_CORETYPE=Haswell
fi
export SNN_DEVICE=cpu

SESSIONS="indy_20160622_01 indy_20160630_01 indy_20170131_02"

usage() {
  cat <<'EOF'
usage:
  pipeline/run_pipeline.sh train <data_dir> [--arm 3a|3b|3c|4a|4b|4c|4d|4e] [--split train|trainval] [--seed-set s0|s1|s2] [--steps N] [--qat-steps N] [--fb-steps N]
  pipeline/run_pipeline.sh generate <session>
  pipeline/run_pipeline.sh all [<data_dir>] [--data-dir <dir>] [--arm 3a|3b|3c|4a|4b|4c|4d|4e] [--split train|trainval] [--seed-set s0|s1|s2] [--steps N] [--qat-steps N] [--fb-steps N]
  pipeline/run_pipeline.sh [--data-dir <dir>] [options...]   (runs `all`, reading --data-dir or $NEAT_DATA)
EOF
  exit "${1:-2}"
}

MODE="all"
if [[ $# -gt 0 ]]; then
  case "$1" in
    -h|--help) usage 0 ;;
    train|generate|all) MODE="$1"; shift ;;
    --*) MODE="all" ;;
    *) echo "unknown subcommand: $1" >&2; usage 2 ;;
  esac
fi

if [[ "$MODE" == "generate" ]]; then
  S="${1:?usage: run_pipeline.sh generate <session>}"
  "$PY" "$B/pipeline/hybrid_gen.py" "$B/models" "$S" "$B/rtl/gen/$S"
  "$PY" "$B/pipeline/update_submission.py" "$B/submission.json" "$S" "$B/rtl/gen/$S/affine.json"
  exit 0
fi

DATA_DIR=""
if [[ $# -gt 0 && "$1" != --* ]]; then
  DATA_DIR="$1"
  shift
fi

ARM=""
SPLIT="trainval"
SEED_SET="s0"
STEPS_OVR=""
QAT_STEPS_OVR=""
FB_STEPS_OVR=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir) DATA_DIR="${2:?missing --data-dir value}"; shift 2 ;;
    --arm) ARM="${2:?missing --arm value}"; shift 2 ;;
    --split) SPLIT="${2:?missing --split value}"; shift 2 ;;
    --seed-set) SEED_SET="${2:?missing --seed-set value}"; shift 2 ;;
    --steps) STEPS_OVR="${2:?missing --steps value}"; shift 2 ;;
    --qat-steps) QAT_STEPS_OVR="${2:?missing --qat-steps value}"; shift 2 ;;
    --fb-steps) FB_STEPS_OVR="${2:?missing --fb-steps value}"; shift 2 ;;
    -h|--help) usage 0 ;;
    *) echo "unknown option: $1" >&2; usage 2 ;;
  esac
done

if [[ -z "$DATA_DIR" ]]; then
  DATA_DIR="${NEAT_DATA:-}"
fi
[[ -n "$DATA_DIR" && -d "$DATA_DIR" ]] || { echo "error: valid data directory required (positional, --data-dir, or NEAT_DATA)" >&2; exit 2; }

# Resolve arm & seed hyperparameters cleanly from pipeline/arms.py
RESOLVED="$("$PY" - "$B/pipeline" "$ARM" "$SEED_SET" "$STEPS_OVR" "$QAT_STEPS_OVR" "$FB_STEPS_OVR" <<'PY'
import shlex, sys
sys.path.insert(0, sys.argv[1])
import arms

arm_id = sys.argv[2] or arms.DEFAULT_ARM
seed_id = sys.argv[3] or arms.DEFAULT_SEED_SET
if arm_id not in arms.ARM_CONFIGS:
    raise SystemExit(f"Unsupported --arm {arm_id!r}; choices: {sorted(arms.ARM_CONFIGS)}")
if seed_id not in arms.SEED_SETS:
    raise SystemExit(f"Unsupported --seed-set {seed_id!r}; choices: {sorted(arms.SEED_SETS)}")

cfg = arms.ARM_CONFIGS[arm_id]
ss = arms.SEED_SETS[seed_id]
steps = int(sys.argv[4]) if sys.argv[4] else cfg.snn_steps
qat_steps = int(sys.argv[5]) if sys.argv[5] else cfg.qat_steps
if sys.argv[6]:
    fb_steps = int(sys.argv[6])
elif steps < 500:
    fb_steps = max(10, steps)
else:
    fb_steps = cfg.fb_steps

vals = {
    "ARM_ID": arm_id,
    "SNN_SEEDS": ",".join(str(x) for x in ss["snn_seeds"]),
    "WARM_SEED": str(ss["warm_seed"]),
    "FB_A_SEED": str(ss["fb_a_seed"]),
    "FB_B_SEED": str(ss["fb_b_seed"]),
    "SNN_H": str(cfg.snn_h),
    "SNN_K1": cfg.snn_k1,
    "SNN_K2": ",".join(str(x) for x in cfg.snn_k2),
    "SNN_STEPS": str(steps),
    "QAT_STEPS": str(qat_steps),
    "W1_SPARS": str(cfg.w1_sparsity),
    "WR_SPARS": str(cfg.wr_sparsity),
    "SNN_SPK_PEN": str(cfg.snn_spk_pen),
    "SNN_SPK_TARGET": str(cfg.snn_spk_target),
    "FB_KS_A": ",".join(str(x) for x in cfg.fb_ks_a),
    "FB_KS_B": ",".join(str(x) for x in cfg.fb_ks_b),
    "FB_DB_A": ",".join(str(x) for x in cfg.fb_db_a),
    "FB_DB_B": ",".join(str(x) for x in cfg.fb_db_b),
    "FB_QS": ",".join(str(x) for x in cfg.fb_qs),
    "FB_STEPS": str(fb_steps),
    "FB_RECENCY": str(cfg.fb_recency),
    "FB_L1_COARSE": "1" if cfg.fb_l1_coarse_qat else "0",
    "FB_RK_TRAIN": ",".join(str(x) for x in cfg.fb_rk_train),
    "FB_SPARS": str(cfg.fb_sparsity),
}
print("; ".join(f"{k}={shlex.quote(v)}" for k, v in vals.items()))
PY
)"
eval "$RESOLVED"

run_train() {
  mkdir -p "$B/models"
  local stage
  stage="$(mktemp -d "$B/models/.train.XXXXXXXX")"
  trap 'rm -rf -- "$stage"' RETURN

  echo "==== [NEAT Pipeline] arm=$ARM_ID split=$SPLIT seeds=$SEED_SET ($SNN_SEEDS / warm=$WARM_SEED / fb=$FB_A_SEED,$FB_B_SEED) steps=$SNN_STEPS+$QAT_STEPS spk_pen=$SNN_SPK_PEN@$SNN_SPK_TARGET fb_steps=$FB_STEPS fb_db=($FB_DB_A)/($FB_DB_B) ===="

  "$PY" "$B/pipeline/snn_train.py" \
    --data-dir "$DATA_DIR" \
    --out "$stage/snn_model.pt" \
    --raw-out "$stage/snn_raw.pt" \
    --seeds "$SNN_SEEDS" \
    --warm-seed "$WARM_SEED" \
    --H "$SNN_H" \
    --k1 "$SNN_K1" \
    --k2 "$SNN_K2" \
    --steps "$SNN_STEPS" \
    --qat-steps "$QAT_STEPS" \
    --w1-sparsity "$W1_SPARS" \
    --wr-sparsity "$WR_SPARS" \
    --spk_pen "$SNN_SPK_PEN" \
    --spk_target "$SNN_SPK_TARGET" \
    --split "$SPLIT"

  local fb_extra=()
  if [[ "$FB_L1_COARSE" == "1" ]]; then
    fb_extra+=(--l1-coarse-qat)
  fi

  "$PY" "$B/pipeline/fb_train.py" \
    --data-dir "$DATA_DIR" \
    --output "$stage/fb_net.npz" \
    --seed "$FB_A_SEED" \
    --ks "$FB_KS_A" \
    --qs "$FB_QS" \
    --steps "$FB_STEPS" \
    --sparsity "$FB_SPARS" \
    --recency "$FB_RECENCY" \
    --rk-train "$FB_RK_TRAIN" \
    --split "$SPLIT" \
    ${fb_extra[@]+"${fb_extra[@]}"}

  "$PY" "$B/pipeline/fb_train.py" \
    --data-dir "$DATA_DIR" \
    --output "$stage/fb_net_alt.npz" \
    --seed "$FB_B_SEED" \
    --ks "$FB_KS_B" \
    --qs "$FB_QS" \
    --steps "$FB_STEPS" \
    --sparsity "$FB_SPARS" \
    --recency "$FB_RECENCY" \
    --rk-train "$FB_RK_TRAIN" \
    --split "$SPLIT" \
    ${fb_extra[@]+"${fb_extra[@]}"}

  "$PY" "$B/pipeline/fit.py" \
    --snn "$stage/snn_model.pt" \
    --fb-a "$stage/fb_net.npz" \
    --fb-b "$stage/fb_net_alt.npz" \
    --data-dir "$DATA_DIR" \
    --out-dir "$stage" \
    --arm "$ARM_ID" \
    --fb-db-a "$FB_DB_A" \
    --fb-db-b "$FB_DB_B" \
    --split "$SPLIT"

  rm -rf "$B/models/parts"
  mv -f -- "$stage/snn_raw.pt" "$stage/snn_model.pt" "$stage/fb_net.npz" "$stage/fb_net_alt.npz" "$stage/fb.npz" "$stage/fit_meta.json" "$B/models/"
  for S in $SESSIONS; do
    mkdir -p "$B/models/$S"
    mv -f -- "$stage/$S/model.npz" "$B/models/$S/"
  done
}

run_train

if [[ "$MODE" == "all" ]]; then
  for S in $SESSIONS; do
    "$B/pipeline/run_pipeline.sh" generate "$S"
  done
  # Verify session-shared headers are byte-for-byte identical across all 3 sessions
  for HFILE in neat_config.vh neat_weights.vh; do
    cmp -s "$B/rtl/gen/indy_20160622_01/$HFILE" "$B/rtl/gen/indy_20160630_01/$HFILE"
    cmp -s "$B/rtl/gen/indy_20160622_01/$HFILE" "$B/rtl/gen/indy_20170131_02/$HFILE"
  done
  echo "==== [Sparse QAT Hybrid Pipeline] verified identical neat_config.vh and neat_weights.vh across all 3 sessions ===="
fi
