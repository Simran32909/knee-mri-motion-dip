#!/bin/bash
# Phase 5b queue (2026-11-25): small-data test (12 runs), N runs in parallel on one GPU. Skips runs that already have summary.json (re-running resumes from last.pt).
#   GPU=3 N=3 bash scripts/run_small_data_queue.sh
cd /archive/simran.singh/DIP_Project
export PY=/archive/simran.singh/envs/simran_kmar50/bin/python
export CUDA_VISIBLE_DEVICES=${GPU:-3} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=${N:-3}
run() { set -- $1; name=$1; cfg=$2; shift 2
  [ -f runs/$name/summary.json ] && { echo "skip $name (done)"; return; }
  echo "=== start $name $(date +%H:%M)"
  $PY -u scripts/30_train.py configs/$cfg --set name=$name train.val_batch=16 "$@" > runs/$name.log 2>&1
  echo "=== end   $name $(date +%H:%M) exit $? $(grep 'it  10000' runs/$name.log | tail -1)"
}
export -f run
jobs() {
  for s in 0 1 2; do
    for f in 10 25; do
      echo "small${f}_m2_s$s m2_reg_3plane.yaml seed=$s data.train_frac=0.$f wandb.group=small_data wandb.tags=[phase5b,small_data]"
      echo "small${f}_m3_s$s m3_reg_3plane.yaml seed=$s data.train_frac=0.$f wandb.group=small_data wandb.tags=[phase5b,small_data]"
    done
  done
}
echo "=== queue start $(date +%H:%M) GPU $CUDA_VISIBLE_DEVICES N=$N"
jobs | xargs -P $N -I{} bash -c 'run "{}"'
echo "=== queue done $(date +%H:%M)"
