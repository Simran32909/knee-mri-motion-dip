"""Train one model from a YAML config.

    CUDA_VISIBLE_DEVICES=1 python scripts/30_train.py configs/m3_fgresunet.yaml --set seed=1 name=m3_s1

`--set` takes dotted overrides parsed as YAML (e.g. train.iters=1000 model.inputs=[G,D]).
Check `nvidia-smi` first: only use a free GPU.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dipmri.train import load_config, train  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. seed=1 train.iters=1000")
a = ap.parse_args()
train(load_config(a.config, a.set))
