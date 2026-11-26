#!/bin/bash
# PLAN §6.6 optional (2026-11-26): M2 and M3 + FFT-magnitude L1 loss (fft_w 1.0), seed 0, setup B; both in parallel on one GPU.
cd /archive/simran.singh/DIP_Project
PY=/archive/simran.singh/envs/simran_kmar50/bin/python
export CUDA_VISIBLE_DEVICES=${GPU:-3} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for m in 2 3; do name=m${m}_fft3p_s0
  [ -f runs/$name/summary.json ] && { echo "skip $name"; continue; }
  ( echo "=== start $name $(date +%H:%M)"
    $PY -u scripts/30_train.py configs/m${m}_fft_3plane.yaml --set name=$name seed=0 train.val_batch=16 wandb.group=fft_loss "wandb.tags=[fft_loss]" > runs/$name.log 2>&1
    echo "=== end $name $(date +%H:%M) exit $?" ) &
done; wait; echo "=== fft queue done $(date +%H:%M)"
