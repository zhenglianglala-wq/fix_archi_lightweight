#!/usr/bin/env bash
# 只读查询 GPU 1 轻量化 R0-R6 (clean>=98%) 排队训练进度与汇总表（绝不触碰 GPU 0）
set -euo pipefail

BASE="/home/sxzx409/roof_correction/lightweight/roof_light_iou76_r1r6_c98_20261205"

ssh -o BatchMode=yes -o ConnectTimeout=8 sxzx "
echo '=== 1. GPU 状态 ==='
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader

echo ''
echo '=== 2. GPU 1 队列进程 ==='
ps -ef | grep -E 'run_queue_branches_v2_gpu1|run_queue_r1r6_gpu1|light_correction/train_(lite|branches)\.py|export_teacher_probs' | grep -v grep | head -n 6 || echo '无运行中进程'

echo ''
echo '=== 3. 总控日志 (最新 8 行) ==='
tail -n 8 '$BASE/logs/queue_master.log' 2>/dev/null || echo '暂无总控日志'

echo ''
echo '=== 4. 当前活跃任务日志 (最新 10 行) ==='
LATEST=\$(ls -t '$BASE/logs/'r*.log '$BASE/logs/'branch_*.log '$BASE/logs/'v*.log '$BASE/logs/'best*.log 2>/dev/null | head -n 1 || true)
if [ -n \"\$LATEST\" ]; then
  echo \"[文件] \$LATEST\"
  tail -n 10 \"\$LATEST\"
else
  echo '暂无模型训练日志'
fi

echo ''
echo '=== 5. 已完成模型三数据集 ~85% 档汇总 (queue_summary.json) ==='
cat '$BASE/queue_summary.json' 2>/dev/null || echo '暂无已完成汇总'
"
