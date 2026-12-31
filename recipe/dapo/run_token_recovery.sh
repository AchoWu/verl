#!/usr/bin/env bash
set -euo pipefail
trap '
    echo ""
    echo "============================================================"
    echo "[$(date "+%F %T")] Script exiting, start GPU occupation..."
    echo "============================================================"
    python /group/40143/howu/verl/test_gpu.py
' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM


# "all" runs the original A/C/B experiments. "sides" runs the three clipping-side ablations.
# "paired" compares A and positive_only with training seed 2 by default.
# "up_dapo" runs the matched UP-DAPO control for seeds 1 and 2, or just TRAIN_SEED if supplied.
# DAPO_PARQUET and MODEL_PATH may point to existing files on an offline server.
selection=${1:-all}
seeds=("${TRAIN_SEED:-1}")
case "$selection" in
    all) groups=(A C B) ;;
    sides) groups=(positive_only negative_only both) ;;
    paired) groups=(A positive_only); seeds=("${TRAIN_SEED:-2}") ;;
    up_dapo)
        groups=(up_dapo)
        if [[ -z ${TRAIN_SEED:-} ]]; then seeds=(1 2); fi
        ;;
    A|B|C|positive_only|negative_only|both) groups=("$selection") ;;
    *) echo "Usage: $0 [all|A|B|C|sides|paired|positive_only|negative_only|both|up_dapo] [Hydra overrides ...]" >&2; exit 2 ;;
esac
if (( $# )); then shift; fi
algo=${ALGO:-dapo}
gpus=${NGPUS:-8}
data_options=()
profile=$algo
case "$algo" in
    dapo)
        # Use a separate checkpoint directory for the 64-prompt training batch.
        profile=dapo-batch64
        data_options=(--keep-train-rows)
        nodes=${NNODES:-1}
        world_size=$((nodes * gpus))
        # This model has 12 attention heads. Both SP and TP must divide the world size.
        parallel=1
        if (( world_size % 4 == 0 )); then parallel=4
        elif (( world_size % 2 == 0 )); then parallel=2
        fi
        options=(
            data.train_batch_size=64 data.gen_batch_size=192 data.truncation=left
            actor_rollout_ref.actor.ppo_mini_batch_size=4 actor_rollout_ref.rollout.n=16
            algorithm.filter_groups.enable=True algorithm.kl_ctrl.kl_coef=0.0
            actor_rollout_ref.actor.use_kl_loss=False actor_rollout_ref.actor.kl_loss_coef=0.0
            actor_rollout_ref.actor.clip_ratio_high=0.28
            actor_rollout_ref.actor.optim.lr_warmup_steps=10 actor_rollout_ref.actor.optim.weight_decay=0.1
            actor_rollout_ref.actor.fsdp_config.param_offload=True actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
            actor_rollout_ref.ref.fsdp_config.param_offload=True
            actor_rollout_ref.actor.ulysses_sequence_parallel_size="$parallel"
            actor_rollout_ref.ref.ulysses_sequence_parallel_size="$parallel"
            actor_rollout_ref.rollout.tensor_model_parallel_size="$parallel" actor_rollout_ref.rollout.gpu_memory_utilization=0.80
            actor_rollout_ref.rollout.val_kwargs.do_sample=True actor_rollout_ref.rollout.val_kwargs.temperature=1.0
            actor_rollout_ref.rollout.val_kwargs.top_p=0.7 +actor_rollout_ref.rollout.val_kwargs.seed="${EVAL_SEED:-42}"
            reward_model.overlong_buffer.enable=True reward_model.overlong_buffer.len=4096
            trainer.nnodes="$nodes" trainer.test_freq=20 trainer.save_freq=20
            trainer.total_epochs=1 trainer.total_training_steps=200
        )
        ;;
    grpo)
        options=(
            data.train_batch_size=64 data.gen_batch_size=64 data.val_batch_size=32 data.filter_overlong_prompts=True
            data.truncation=error actor_rollout_ref.actor.ppo_mini_batch_size=16 actor_rollout_ref.rollout.n=8
            algorithm.filter_groups.enable=False actor_rollout_ref.actor.use_kl_loss=True
            actor_rollout_ref.actor.kl_loss_coef=0.001 actor_rollout_ref.actor.kl_loss_type=low_var_kl
            actor_rollout_ref.actor.clip_ratio_high=0.20 actor_rollout_ref.rollout.tensor_model_parallel_size=1
            actor_rollout_ref.rollout.gpu_memory_utilization=0.60 actor_rollout_ref.rollout.val_kwargs.do_sample=False
            reward_model.overlong_buffer.enable=False reward_model.overlong_buffer.len=1024
            trainer.nnodes=1 trainer.test_freq=10 trainer.save_freq=10 trainer.total_epochs=50 trainer.total_training_steps=100
        )
        ;;
    *) echo "ALGO must be dapo or grpo" >&2; exit 2 ;;
esac

cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
run_root=${RUN_ROOT:-"$HOME/verl-runs/token-recovery"}
data_root=${DATA_DIR:-"$HOME/data/dapo-token-recovery"}
prepare_args=(--output-dir "$data_root" --split-seed "${SPLIT_SEED:-42}" --holdout-size "${HOLDOUT_SIZE:-512}")
if [[ -n "${DAPO_PARQUET:-}" ]]; then
    prepare_args+=(--source "$DAPO_PARQUET")
fi
split=$(python -m recipe.dapo.prepare_token_recovery_data "${prepare_args[@]}" "${data_options[@]}")
failed_groups=()
paired_logs=()
run_group() {
    local group=$1 seed=$2
    shift 2
    local group_options=() loss_mode status
    local name="${profile}-r1-distill-1.5b-${group}-seed${seed}"
    case "$group" in
        A) loss_mode=token_recovery_baseline ;;
        C) loss_mode=token_recovery_detach ;;
        B) loss_mode=token_recovery_clipped ;;
        up_dapo) loss_mode=up_dapo ;;
        positive_only|negative_only|both)
            loss_mode="token_recovery_${group}"
            ;;
    esac
    if [[ $algo == dapo && ( $selection == paired || $group == positive_only || $group == negative_only || $group == both || $group == up_dapo ) ]]; then
        group_options+=(trainer.filter_diagnostics_dir="$run_root/$name/acc-filter")
    fi
    echo "Starting $name with data from $split"
    mkdir -p "$run_root/$name"
    # FileLogger opens a new file for each launch, including when resuming a checkpoint.
    export VERL_FILE_LOGGER_PATH
    VERL_FILE_LOGGER_PATH=$(mktemp "$run_root/$name/metrics-XXXXXXXX.jsonl")
    if [[ $selection == paired ]]; then paired_logs+=("$VERL_FILE_LOGGER_PATH"); fi

    python -m recipe.dapo.main_dapo \
        "data.train_files=['$split/train.parquet']" \
        "data.val_files=['$split/holdout.parquet']" \
        data.max_prompt_length=2048 data.max_response_length=8192 \
        data.shuffle=True +data.seed="$seed" data.validation_shuffle=False \
        algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=False \
        algorithm.filter_groups.metric=acc \
        algorithm.filter_groups.max_num_gen_batches=10 \
        actor_rollout_ref.model.path="${MODEL_PATH:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}" \
        actor_rollout_ref.model.use_remove_padding=True actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.policy_loss.loss_mode="$loss_mode" \
        actor_rollout_ref.actor.ppo_epochs=1 \
        actor_rollout_ref.actor.use_dynamic_bsz=True actor_rollout_ref.actor.ppo_max_token_len_per_gpu=10240 \
        actor_rollout_ref.actor.optim.lr=1e-6 actor_rollout_ref.actor.entropy_coeff=0 \
        actor_rollout_ref.actor.loss_agg_mode=token-mean actor_rollout_ref.actor.clip_ratio_low=0.2 \
        actor_rollout_ref.actor.clip_ratio_c=10.0 \
        actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=sync \
        +actor_rollout_ref.rollout.seed="$seed" actor_rollout_ref.rollout.temperature=1.0 \
        actor_rollout_ref.rollout.top_p=1.0 actor_rollout_ref.rollout.top_k=-1 \
        actor_rollout_ref.rollout.max_model_len=10240 actor_rollout_ref.rollout.max_num_batched_tokens=10240 \
        actor_rollout_ref.rollout.val_kwargs.n=1 \
        reward_model.reward_manager=dapo reward_model.overlong_buffer.penalty_factor=1.0 \
        trainer.logger='["console","file"]' trainer.project_name=token-grad-recovery \
        trainer.experiment_name="$name" trainer.default_local_dir="$run_root/$name/checkpoints" \
        trainer.n_gpus_per_node="$gpus" trainer.val_before_train=True \
        "${options[@]}" "${group_options[@]}" \
        "$@" || {
            status=$?
            echo "Failed $name (exit $status)" >&2
            if [[ ( $selection != sides && $selection != paired && $selection != up_dapo ) || $status == 130 || $status == 143 ]]; then
                exit "$status"
            fi
            if [[ $selection == up_dapo ]]; then
                failed_groups+=("$name")
            else
                failed_groups+=("$group")
            fi
        }
    if [[ $group == up_dapo ]]; then
        echo "Validation results for $name"
        python -m recipe.dapo.summarize_token_recovery_pair --up-dapo "$VERL_FILE_LOGGER_PATH"
    fi
}
for seed in "${seeds[@]}"; do
    for group in "${groups[@]}"; do
        run_group "$group" "$seed" "$@"
    done
done
if [[ $selection == paired ]]; then
    python -m recipe.dapo.summarize_token_recovery_pair "${paired_logs[@]}"
fi
if (( ${#failed_groups[@]} )); then
    echo "Failed experiment groups: ${failed_groups[*]}" >&2
    exit 1
fi
