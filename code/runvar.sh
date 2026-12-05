#!/usr/bin/env bash
# Usage: ./runvar.sh <variant_name> <ppo|idaac> <game> <seed> <extra flags...>
export PYTHONUNBUFFERED=1
VARIANT=${1:?variant}; ALGO=${2:?algo}; ENV=${3:?game}; SEED=${4:?seed}; shift 4
FLAGS="$@"
STEPS=${STEPS:-10000000}
RUN=${VARIANT}_10m_${ENV}_s${SEED}
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate idaac
cd ~/proj/idaac
EXTRA=""
[ "$ALGO" = "ppo" ] && EXTRA="--ppo_epoch 3"
python train.py --env_name "$ENV" --algo "$ALGO" --seed "$SEED" \
  --num_levels 200 --start_level 0 --num_env_steps "$STEPS" \
  --log_interval 25 --log_dir "logs/$RUN" --save_dir "models/$RUN" $EXTRA $FLAGS
BEST=models/$RUN/agent-${ENV}-${ALGO}-s${SEED}-best.pt
FINAL=models/$RUN/agent-${ENV}-${ALGO}-s${SEED}.pt
python eval_levels.py --env_name "$ENV" --algo "$ALGO" --model_path "$BEST" --out "results/$RUN.json" --tag best
python eval_levels.py --env_name "$ENV" --algo "$ALGO" --model_path "$FINAL" --out "results/${RUN}_final.json" --tag final
