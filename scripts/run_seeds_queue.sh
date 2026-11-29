#!/bin/bash
# Extra seeds (2026-11-26): M1/M2/M3 under setup B, seeds 1 and 2 (seed 0 = m{1,2,3}_reg3p_s0). N runs in parallel on one GPU.
#   GPU=3 N=3 bash scripts/run_seeds_queue.sh     (skips runs with summary.json)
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
  for s in 1 2; do
    for m in 1 2 3; do
      cfg=$( [ $m = 1 ] && echo m1_reg_3plane.yaml || ([ $m = 2 ] && echo m2_reg_3plane.yaml || echo m3_reg_3plane.yaml) )
      echo "m${m}_reg3p_s$s $cfg seed=$s wandb.group=seeds wandb.tags=[seeds]"
    done
  done
}
echo "=== queue start $(date +%H:%M) GPU $CUDA_VISIBLE_DEVICES N=$N"
jobs | xargs -P $N -I{} bash -c 'run "{}"'
echo "=== queue done $(date +%H:%M)"
