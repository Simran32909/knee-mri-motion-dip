#!/bin/bash
# Phase 5 queue (2026-11-25): one run at a time on GPU 0 (shared with the user's other job), small val batch.
cd /archive/simran.singh/DIP_Project
PY=/archive/simran.singh/envs/simran_kmar50/bin/python
export CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { name=$1; shift
  [ -f runs/$name/summary.json ] && { echo "skip $name (done)"; return; }
  echo "=== $name $(date +%H:%M)"
  $PY -u scripts/30_train.py configs/abl_3plane.yaml --set name=$name seed=0 train.val_batch=16 "$@" 2>&1 | tee runs/$name.log | grep --line-buffered "val PSNR\|Error\|error"
}
run ctrl_random_3p    "model.inputs=[R]"
run ctrl_learnstem_3p "model.inputs=[]" model.learn_stem=15
run abl_G_3p  "model.inputs=[G]"
run abl_H_3p  "model.inputs=[H]"
run abl_D_3p  "model.inputs=[D]"
run abl_GH_3p "model.inputs=[G,H]"
run abl_GD_3p "model.inputs=[G,D]"
run abl_HD_3p "model.inputs=[H,D]"
echo "=== queue done $(date +%H:%M)"
