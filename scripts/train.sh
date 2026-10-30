#!/usr/bin/env bash
set -euo pipefail

ARROL_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
ARROL_DATA_DIR=${ARROL_DATA_DIR:-$ARROL_ROOT/data}
ARROL_MODEL_PATH=${ARROL_MODEL_PATH:-$ARROL_ROOT/arrol_models/Qwen3-1.7B-Base}
ALGORITHM=${ALGORITHM:-dapo}
METHOD=${METHOD:-arrol}
case "$ALGORITHM" in
    grpo) CLIP_HIGH=0.2; REWARD_ARGS=(reward_model.reward_manager=naive) ;;
    dapo)
        CLIP_HIGH=0.28
        REWARD_ARGS=(
            reward_model.reward_manager=dapo
            +reward_model.reward_kwargs.overlong_buffer_cfg.enable=true
            +reward_model.reward_kwargs.overlong_buffer_cfg.len=1024
            +reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0
            +reward_model.reward_kwargs.overlong_buffer_cfg.log=false
            +reward_model.reward_kwargs.max_resp_len=7680
        )
        ;;
    *) echo "ALGORITHM must be grpo or dapo" >&2; exit 2 ;;
esac
case "$METHOD" in
    arrol) USE_PROBE=True; CUTOFF=True; WARMUP=20 ;;
    baseline) USE_PROBE=False; CUTOFF=False; WARMUP=-1 ;;
    *) echo "METHOD must be arrol or baseline" >&2; exit 2 ;;
esac
ARROL_EXPERIMENT_NAME=${ARROL_EXPERIMENT_NAME:-$METHOD-$ALGORITHM-$(date +%Y%m%d-%H%M%S)}
ARROL_GPUS=${ARROL_GPUS:-2}
ARROL_TP=${ARROL_TP:-$ARROL_GPUS}
ARROL_RUN_DIR=${ARROL_RUN_DIR:-$ARROL_ROOT/checkpoints/$ARROL_EXPERIMENT_NAME}
ARROL_CPUS=${ARROL_CPUS:-${SLURM_CPUS_PER_TASK:-8}}
mkdir -p "$ARROL_RUN_DIR"
export VERL_AUTO_PADDING=1
cd "$ARROL_ROOT"

VAL_FILES="['$ARROL_DATA_DIR/aime2024/test.parquet', '$ARROL_DATA_DIR/aime2025/test.parquet', '$ARROL_DATA_DIR/amc23/test.parquet', '$ARROL_DATA_DIR/olympiadbench/test.parquet', '$ARROL_DATA_DIR/math500/test.parquet', '$ARROL_DATA_DIR/minervamath/test.parquet']"

"${ARROL_PYTHON:-python3}" -m verl.trainer.main_ppo \
    "ray_kwargs.ray_init.num_cpus=$ARROL_CPUS" \
    +ray_kwargs.ray_init.object_store_memory=8000000000 \
    "+algorithm.cutoff=$CUTOFF" \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    "data.train_files=$ARROL_DATA_DIR/dapo17k/train.parquet" \
    "data.val_files=$VAL_FILES" \
    data.train_batch_size=16 \
    data.max_prompt_length=512 \
    data.max_response_length=7680 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    "actor_rollout_ref.model.path=$ARROL_MODEL_PATH" \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=2 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.probe_lr=0.01 \
    "actor_rollout_ref.actor.use_probe=$USE_PROBE" \
    actor_rollout_ref.actor.probe_loss_coef=1.0 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    "actor_rollout_ref.actor.clip_ratio_high=$CLIP_HIGH" \
    actor_rollout_ref.actor.fsdp_config.use_orig_params=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.name=vllm \
    "actor_rollout_ref.rollout.tensor_model_parallel_size=$ARROL_TP" \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=16 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.ref.fsdp_config.use_orig_params=True \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    +reward_model.use_format_reward=False \
    "${REWARD_ARGS[@]}" \
    +trainer.p_min=0.4 \
    +trainer.p_max=0.6 \
    "+trainer.probe_warmup_steps=$WARMUP" \
    +trainer.probe_stop_token_num=512 \
    "trainer.n_gpus_per_node=$ARROL_GPUS" \
    trainer.nnodes=1 \
    trainer.val_before_train=True \
    trainer.critic_warmup=0 \
    'trainer.logger=["console"]' \
    "trainer.experiment_name=$ARROL_EXPERIMENT_NAME" \
    "trainer.default_local_dir=$ARROL_RUN_DIR" \
    trainer.save_freq=50 \
    trainer.resume_mode=disable \
    trainer.test_freq=50 \
    trainer.total_epochs=1 "$@" 2>&1 | tee "$ARROL_RUN_DIR/train.log"
