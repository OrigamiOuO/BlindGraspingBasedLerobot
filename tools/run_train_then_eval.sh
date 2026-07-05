#!/usr/bin/env bash
# =============================================================================
# Train diffusion_baseline_v2 → eval seen & unseen in one go
#
# Usage (直接运行，不需要 conda activate)：
#   bash vibe_scripts/run_train_then_eval.sh
#
# 流程：
#   1. 训练 diffusion_baseline_v2 40000 steps（每 10000 存一次 checkpoint）
#   2. 训练完成后自动跑 pose eval（seen + unseen）
#
# 注意：训练约需数小时，建议用 nohup 后台运行：
#   nohup bash vibe_scripts/run_train_then_eval.sh > train_eval.log 2>&1 &
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

PYTHON="/home/user/miniconda3/envs/lerobot/bin/python3.10"

# ---------------------------------------------------------------------------
# 1. Training
# ---------------------------------------------------------------------------
echo ""
echo "============================================================"
echo "  [1/2] Training diffusion_baseline_v2 ..."
echo "  开始时间: $(date)"
echo "============================================================"
echo ""

$PYTHON -m lerobot.scripts.lerobot_train \
    --dataset.repo_id="grasp10obj" \
    --dataset.root="datasets/Blind_Grasping_LeRobot_No_HandPC" \
    --policy.type="diffusion_baseline_v2" \
    --output_dir="lerobot/checkpoints/luo_proj/diffusion_v2" \
    --batch_size=512 --num_workers=8 --policy.use_amp=true \
    --steps=40000 --save_freq=10000 --job_name="pretrainDP" \
    --policy.down_dims="[256,512]" \
    --policy.scheduler_warmup_steps=2000 --log_freq=100 \
    --filter_unused_dataset_columns=true \
    --dataloader_persistent_workers=true \
    --dataloader_prefetch_factor=4 \
    --wandb.enable=false --policy.push_to_hub=false  --dataset.preload_to_memory=true

TRAIN_EXIT=$?
if [ $TRAIN_EXIT -ne 0 ]; then
    echo ""
    echo "[Error] 训练失败 (exit code $TRAIN_EXIT)，跳过 eval。"
    exit $TRAIN_EXIT
fi

echo ""
echo "============================================================"
echo "  训练完成！开始 eval ..."
echo "  时间: $(date)"
echo "============================================================"
echo ""

# ---------------------------------------------------------------------------
# 2. Eval — seen & unseen objects
# ---------------------------------------------------------------------------
$PYTHON -u xiyan_tac_sim/ckpt_batch_eval_pose.py \
    --config-file eval_config/pose_eavl_baseline_dp_v2.yaml

EVAL_EXIT=$?
if [ $EVAL_EXIT -ne 0 ]; then
    echo "" 
    echo "[Warning] Eval 异常退出 (exit code $EVAL_EXIT)。"
fi

echo ""
echo "============================================================"
echo "  全部完成！"
echo "  Checkpoints: lerobot/checkpoints/luo_proj/diffusion_v2/"
echo "  Eval 结果:   results/baseline_diffusion_v2_seen/"
echo "               results/baseline_diffusion_v2_unseen/"
echo "  完成时间: $(date)"
echo "============================================================"
