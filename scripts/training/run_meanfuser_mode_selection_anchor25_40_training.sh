#!/bin/bash
set -euo pipefail

export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"

NAVSIM_WORKSPACE="${NAVSIM_WORKSPACE:-/data/zhaomy/code/navsim_workspace}"
PYTHON_BIN="${PYTHON_BIN:-/data/zhaomy/conda_env/meanfuser/bin/python}"
CUDA_DEVICES="${CUDA_DEVICES:-4,5,6,7}"
DEVICES="${DEVICES:-4}"
export NUPLAN_MAP_VERSION="${NUPLAN_MAP_VERSION:-nuplan-maps-v1.0}"
export NAVSIM_DEVKIT_ROOT="${NAVSIM_DEVKIT_ROOT:-/data/zhaomy/code/MeanFuser}"
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-${NAVSIM_DEVKIT_ROOT}/exp}"
export PYTHONPATH="${NAVSIM_DEVKIT_ROOT}:${PYTHONPATH:-}"
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-/data/xinyao/navsim_workspace/dataset}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-${OPENSCENE_DATA_ROOT}/maps}"
export NAVSIM_CACHE_ROOT="${NAVSIM_CACHE_ROOT:-${NAVSIM_WORKSPACE}/cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}"
export USE_SWANLAB="${USE_SWANLAB:-1}"
export SWANLAB_TAGS="${SWANLAB_TAGS:-meanfuser,navtrain,mode-selection,anchor25-40}"
export SAVE_ALL_CHECKPOINTS="${SAVE_ALL_CHECKPOINTS:-1}"
export CHECKPOINT_EVERY_N_EPOCHS="${CHECKPOINT_EVERY_N_EPOCHS:-1}"
export CACHE_INDEX_NUM_WORKERS="${CACHE_INDEX_NUM_WORKERS:-16}"

experiment_name="${EXPERIMENT_NAME:-meanfuser_mode_selection_anchor25_40}"
experiment_project="${EXPERIMENT_PROJECT:-meanfuser_training_new}"
experiment_uid="${EXPERIMENT_UID:-${experiment_name}}"
output_dir="${OUTPUT_DIR:-/data/zhaomy/code/MeanFuser/run_meanfuser_training/${experiment_name}}"
export SWANLAB_PROJECT="${SWANLAB_PROJECT:-${experiment_project}}"
export SWANLAB_MODE="${SWANLAB_MODE:-cloud}"
export SWANLAB_EXPERIMENT_NAME="${SWANLAB_EXPERIMENT_NAME:-${experiment_name}}"
export SWANLAB_LOGDIR="${SWANLAB_LOGDIR:-${output_dir}/swanlab}"

lr="${LR:-2e-4}"
batch_size="${BATCH_SIZE:-8}"
num_workers="${NUM_WORKERS:-8}"
prefetch_factor="${PREFETCH_FACTOR:-4}"
persistent_workers="${PERSISTENT_WORKERS:-True}"
max_epochs="${MAX_EPOCHS:-100}"
resnet34_ckpt_path="${RESNET34_CKPT_PATH:-/data/zhaomy/code/MeanFuser/offical_checkpoints/resnet34_model.bin}"
anchor_warmup_epochs="${ANCHOR_WARMUP_EPOCHS:-25}"
anchor_switch_epochs="${ANCHOR_SWITCH_EPOCHS:-40}"

echo "[INFO] experiment_name=${experiment_name}"
echo "[INFO] experiment_project=${experiment_project}"
echo "[INFO] experiment_uid=${experiment_uid}"
echo "[INFO] swanlab_mode=${SWANLAB_MODE}"
echo "[INFO] swanlab_project=${SWANLAB_PROJECT}"
echo "[INFO] swanlab_workspace=${SWANLAB_WORKSPACE:-<default>}"
echo "[INFO] swanlab_experiment_name=${SWANLAB_EXPERIMENT_NAME}"
echo "[INFO] output_dir=${output_dir}"
echo "[INFO] cuda_devices=${CUDA_DEVICES}, devices=${DEVICES}, per_device_batch_size=${batch_size}"
echo "[INFO] num_workers=${num_workers}, prefetch_factor=${prefetch_factor}, persistent_workers=${persistent_workers}"
echo "[INFO] cache_index_num_workers=${CACHE_INDEX_NUM_WORKERS}"
echo "[INFO] mode_selection=True, anchor_warmup_epochs=${anchor_warmup_epochs}, anchor_switch_epochs=${anchor_switch_epochs}"
echo "[INFO] validation=every_epoch, save_all_checkpoints=${SAVE_ALL_CHECKPOINTS}, checkpoint_every_n_epochs=${CHECKPOINT_EVERY_N_EPOCHS}"
mkdir -p "${output_dir}"

"${PYTHON_BIN}" "${NAVSIM_DEVKIT_ROOT}/navsim/planning/script/run_training.py" \
    --config-name=default_training \
    trainer.params.num_nodes=1 \
    agent=meanfuser_agent \
    experiment_name="${experiment_name}" \
    experiment_uid="${experiment_uid}" \
    train_test_split=navtrain \
    dataloader.params.batch_size="${batch_size}" \
    dataloader.params.num_workers="${num_workers}" \
    dataloader.params.prefetch_factor="${prefetch_factor}" \
    +dataloader.params.persistent_workers="${persistent_workers}" \
    +trainer.params.devices="${DEVICES}" \
    trainer.params.max_epochs="${max_epochs}" \
    trainer.params.check_val_every_n_epoch=1 \
    trainer.params.limit_val_batches=1.0 \
    agent.max_epochs="${max_epochs}" \
    +agent.config.resnet34_ckpt_path="${resnet34_ckpt_path}" \
    +agent.config.scheduler_type=warmup_cos \
    +agent.config.weight_decay=0.1 \
    +agent.config.backbone_wd=0.1 \
    agent.config.num_proposals=8 \
    agent.config.use_mode_selection=True \
    agent.config.anchor_warmup_epochs="${anchor_warmup_epochs}" \
    agent.config.anchor_switch_epochs="${anchor_switch_epochs}" \
    +agent.config.num_sample_steps=1 \
    +agent.config.tf_d_model=128 \
    agent.config.trajectory_sampling.time_horizon=4 \
    agent.config.trajectory_sampling.interval_length=0.5 \
    agent.config.noise_type=multi_gaussian \
    agent.lr="${lr}" \
    cache_path=${NAVSIM_CACHE_ROOT}/trainval_v1_cache \
    use_cache_without_dataset=True  \
    force_cache_computation=False \
    output_dir="${output_dir}"