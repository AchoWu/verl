#!/usr/bin/env bash
set -euo pipefail

# Run all three groups by default. Use all to pass the same Hydra overrides to every group.
# DAPO_PARQUET and MODEL_PATH may point to existing files on an offline server.
case "${1:-all}" in
    all) groups=(A C B) ;;
    A|B|C) groups=("$1") ;;
    *) echo "Usage: $0 [all|A|B|C] [Hydra overrides ...]" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
algo=${ALGO:-dapo}
case "$algo" in
    dapo) filter=True; clip_high=0.28; overlong=True; kl_loss=False; gen_batch=128 ;;
    grpo) filter=False; clip_high=0.20; overlong=False; kl_loss=True; gen_batch=64 ;;
    *) echo "ALGO must be dapo or grpo" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
seed=${TRAIN_SEED:-1}
gpus=${NGPUS:-8}
run_root=${RUN_ROOT:-"$HOME/verl-runs/token-recovery"}
data_root=${DATA_DIR:-"$HOME/data/dapo-token-recovery"}
prepare_args=(--output-dir "$data_root" --split-seed "${SPLIT_SEED:-42}" --holdout-size "${HOLDOUT_SIZE:-512}")
if [[ -n "${DAPO_PARQUET:-}" ]]; then
    prepare_args+=(--source "$DAPO_PARQUET")
fi
split=$(python -m recipe.dapo.prepare_token_recovery_data "${prepare_args[@]}")
for group in "${groups[@]}"; do
    case "$group" in
        A) loss_mode=token_recovery_baseline ;;
        C) loss_mode=token_recovery_detach ;;
        B) loss_mode=token_recovery_clipped ;;
    esac
    name="${algo}-r1-distill-1.5b-${group}-seed${seed}"
    echo "Starting $name with data from $split"
    mkdir -p "$run_root/$name"
    # FileLogger opens a new file for each launch, including when resuming a checkpoint.
    export VERL_FILE_LOGGER_PATH
    VERL_FILE_LOGGER_PATH=$(mktemp "$run_root/$name/metrics-XXXXXXXX.jsonl")

    python -m recipe.dapo.main_dapo \
        "data.train_files=['$split/train.parquet']" \
        "data.val_files=['$split/holdout.parquet']" \
        data.max_prompt_length=2048 data.max_response_length=8192 \
        data.filter_overlong_prompts=True data.truncation=error \
        data.train_batch_size=64 data.gen_batch_size="$gen_batch" data.val_batch_size=32 \
        data.shuffle=True +data.seed="$seed" data.validation_shuffle=False \
        algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
        algorithm.filter_groups.enable="$filter" algorithm.filter_groups.metric=acc \
        algorithm.filter_groups.max_num_gen_batches=10 \
        actor_rollout_ref.model.path="${MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}" \
        actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.policy_loss.loss_mode="$loss_mode" \
        actor_rollout_ref.actor.ppo_mini_batch_size=16 actor_rollout_ref.actor.ppo_epochs=1 \
        actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10240 \
        actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.entropy_coeff=0 \
        actor_rollout_ref.actor.use_kl_loss="$kl_loss" actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.loss_agg_mode=token-mean \
        actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high="$clip_high" \
        actor_rollout_ref.actor.clip_ratio_c=10.0 \
        actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=sync \
        +actor_rollout_ref.rollout.seed="$seed" actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=1.0 \
        actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1 \
        actor_rollout_ref.rollout.max_model_len=10240 actor_rollout_ref.rollout.max_num_batched_tokens=10240 \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.60 \
        actor_rollout_ref.rollout.val_kwargs.do_sample=False actor_rollout_ref.rollout.val_kwargs.n=1 \
        reward_model.reward_manager=dapo reward_model.overlong_buffer.enable="$overlong" \
        reward_model.overlong_buffer.len=1024 reward_model.overlong_buffer.penalty_factor=1.0 \
        trainer.logger='["console","file"]' trainer.project_name=token-grad-recovery \
        trainer.experiment_name="$name" trainer.default_local_dir="$run_root/$name/checkpoints" \
        trainer.nnodes=1 trainer.n_gpus_per_node="$gpus" trainer.val_before_train=True \
        trainer.test_freq=10 trainer.save_freq=10 trainer.total_epochs=50 trainer.total_training_steps=100 \
        "$@"
done

# Hydra can exit successfully after printing configuration or help without training.
for arg in "$@"; do
    case "$arg" in
        --cfg|--cfg=*|-c|-c?*|--help|-h|--hydra-help|--info|--info=*|-i|-i?*|--version|--shell-completion|-sc)
            exit 0 ;;
    esac
done

hold_script=${GPU_HOLD_SCRIPT:-/group/40143/howu/verl/test_gpu.py}
echo "[$(date '+%F %T')] Training completed. Starting $hold_script"
exec python "$hold_script"
