"""Training loop: fixed iteration budget, AdamW + cosine, bf16 autocast, val PSNR checkpoint selection,
resumable. One run = one directory runs/<name>/ holding config.yaml, log.csv, val.csv, last.pt, best.pt,
summary.json (config, seed, git hash, best val metrics, params, throughput).
"""
import copy
import csv
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .data import ROOT, SliceSet, augment
from .metrics import psnr, ssim
from .models import Restorer, n_params

DEFAULTS = dict(
    name=None, out_dir="runs", seed=0,
    # train_frac < 1: keep that fraction of training PATIENTS (nested across fractions, subset_seed).
    data=dict(train="data/processed/train.npz", val="data/processed/val.npz", train_frac=1.0, subset_seed=0),
    model=dict(inputs=[], residual=True, learn_stem=0, base=32, levels=4, features={}),
    train=dict(iters=60000, batch=16, lr=2e-4, weight_decay=1e-4, warmup=500, ssim_w=0.2, fft_w=0.0, grad_clip=1.0,
               augment=True, max_rot_deg=5.0, aug_zoom=0.0, aug_intensity=0.0, bf16=True, log_every=100, val_every=2000, val_batch=64,
               stats_batches=50, resume=True, n_val_images=4),
    # Weights & Biases. Test metrics are NOT logged here: scripts/40_evaluate.py resumes the same wandb run
    # (id saved in runs/<name>/wandb_id.txt) and logs test/* once, at final evaluation.
    wandb=dict(enabled=True, project="knee-mri-motion-dip", entity=None, group=None, tags=[], mode="online"),
)


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path, overrides=()):
    cfg = merge(DEFAULTS, yaml.safe_load(Path(path).read_text()))
    for o in overrides:  # dotted key=value, value parsed as YAML
        k, v = o.split("=", 1)
        d = cfg
        *parents, last = k.split(".")
        for p in parents:
            d = d[p]
        d[last] = yaml.safe_load(v)
    if cfg["name"] is None:
        cfg["name"] = Path(path).stem
    return cfg


def git_hash():
    try:
        h = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        dirty = subprocess.call(["git", "-C", str(ROOT), "diff", "--quiet", "HEAD", "--", "dipmri"]) != 0
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


@torch.no_grad()
def evaluate(model, ds, batch=64, bf16=True):
    model.eval()
    P, Pm, S, P0 = [], [], [], []
    for i in range(0, ds.n, batch):
        idx = torch.arange(i, min(i + batch, ds.n), device=ds.x.device)
        x, y, fg = ds.get(idx)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            pred = model(x)
        pred = pred.float().clamp(0, 1)
        P.append(psnr(pred, y)); Pm.append(psnr(pred, y, mask=fg)); S.append(ssim(pred, y)); P0.append(psnr(x, y))
    model.train()
    c = lambda t: torch.cat(t).mean().item()
    return dict(psnr=c(P), psnr_fg=c(Pm), ssim=c(S), psnr_input=c(P0))


def data_stats(ds, prefix):
    """Plain numbers describing a split (logged to wandb summary and summary.json)."""
    pairs = np.asarray(ds.pair)
    pats = {p.split("_transection")[0].split("_sagittal")[0].split("_coronal")[0] for p in pairs}
    # chunked: a full float32 copy of a 15k-slice split is ~4 GB per array (OOM on a shared GPU)
    sx = sy = sf = 0.0
    P, S = [], []
    for i in range(0, ds.n, 256):
        x, y = ds.x[i:i + 256].float().unsqueeze(1), ds.y[i:i + 256].float().unsqueeze(1)
        sx += x.sum().item(); sy += y.sum().item(); sf += ds.fg[i:i + 256].float().sum().item()
        P.append(psnr(x, y)); S.append(torch.cat([ssim(x[j:j + 64], y[j:j + 64]) for j in range(0, len(x), 64)]))
    npx = ds.x.numel()
    return {f"{prefix}/slices": ds.n, f"{prefix}/pairs": len(set(pairs)), f"{prefix}/patients": len(pats),
            f"{prefix}/slice_size": list(ds.x.shape[-2:]), f"{prefix}/tissue_fraction": sf / npx,
            f"{prefix}/mean_X": sx / npx, f"{prefix}/mean_Y": sy / npx,
            f"{prefix}/input_psnr_X_vs_Y": torch.cat(P).mean().item(),
            f"{prefix}/input_ssim_X_vs_Y": torch.cat(S).mean().item()}


def init_wandb(cfg, out, info):
    w = cfg["wandb"]
    if not w["enabled"]:
        return None
    import wandb
    idf = out / "wandb_id.txt"
    rid = idf.read_text().strip() if idf.exists() else __import__("uuid").uuid4().hex[:12]
    idf.write_text(rid)
    run = wandb.init(project=w["project"], entity=w["entity"], group=w["group"] or cfg["name"].rsplit("_s", 1)[0],
                     name=cfg["name"], id=rid, resume="allow", tags=w["tags"], mode=w["mode"], dir=str(out),
                     config=cfg)
    run.summary.update(info)
    return run


def val_images(model, ds, n, bf16):
    """Fixed val slices (same every time): X | prediction | Y | |error|×4, one row per slice."""
    idx = torch.linspace(0, ds.n - 1, n, device=ds.x.device).long()
    x, y, _ = ds.get(idx)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        p = model(x).float().clamp(0, 1)
    model.train()
    rows = [torch.cat([x[i, 0], p[i, 0], y[i, 0], ((p[i, 0] - y[i, 0]).abs() * 4).clamp(0, 1)], 1) for i in range(n)]
    return (torch.cat(rows, 0).cpu().numpy() * 255).astype(np.uint8)


def lr_at(it, cfg):
    t = cfg["train"]
    if it < t["warmup"]:
        return t["lr"] * (it + 1) / t["warmup"]
    p = (it - t["warmup"]) / max(1, t["iters"] - t["warmup"])
    return t["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def train(cfg, device="cuda", verbose=True):
    t = cfg["train"]
    out = ROOT / cfg["out_dir"] / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True

    dc = cfg["data"]
    tr = SliceSet(ROOT / dc["train"], device, dc["train_frac"], dc["subset_seed"])
    if tr.patients is not None:
        (out / "train_patients.txt").write_text("\n".join(tr.patients) + "\n")
    va = SliceSet(ROOT / cfg["data"]["val"], device)
    model = Restorer(**cfg["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    gen = torch.Generator(device=device).manual_seed(cfg["seed"])
    start, best = 0, -1e9

    last = out / "last.pt"
    if t["resume"] and last.exists():
        ck = torch.load(last, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"].cpu() if hasattr(ck["gen"], "cpu") else ck["gen"])
        start, best = ck["it"], ck["best"]
        if verbose:
            print(f"[{cfg['name']}] resumed at it {start}, best val PSNR {best:.2f}")
    else:
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        if model.feats is not None and not bool(model.feats.fitted):  # per-channel stats, train split, no aug
            g = torch.Generator(device=device).manual_seed(12345)
            batches = (tr.get(torch.randint(tr.n, (t["batch"],), device=device, generator=g))[0]
                       for _ in range(t["stats_batches"]))
            model.feats.fit_stats(batches)

    info = dict(name=cfg["name"], seed=cfg["seed"], git=git_hash(), params=n_params(model),
                n_train=tr.n, n_val=va.n, train_patients=len(tr.patients) if tr.patients is not None else None,
epochs=t["iters"] * t["batch"] / tr.n,
                input_channels=1 + (model.feats.n_channels if model.feats else 0) + cfg["model"]["learn_stem"],
                loss=f"L1 + {t['ssim_w']}*(1-SSIM)" + (f" + {t['fft_w']}*FFT-mag L1" if t["fft_w"] else ""), selection_metric="val PSNR (full image, data range 1)",
                **data_stats(tr, "data_train"), **data_stats(va, "data_val"))
    run = init_wandb(cfg, out, info)
    if verbose:
        print(f"[{cfg['name']}] params {info['params']:,} · train {tr.n} slices · val {va.n} · "
              f"{t['iters']} iters ≈ {info['epochs']:.1f} epochs")

    logf = open(out / "log.csv", "a", newline=""); log = csv.writer(logf)
    valf = open(out / "val.csv", "a", newline=""); vlog = csv.writer(valf)
    if start == 0:
        log.writerow(["it", "loss", "lr", "it_per_s"]); vlog.writerow(["it", "psnr", "psnr_fg", "ssim", "psnr_input"])

    model.train()
    tic, run_loss, seen = time.time(), 0.0, 0
    for it in range(start, t["iters"]):
        for g_ in opt.param_groups:
            g_["lr"] = lr_at(it, cfg)
        idx = torch.randint(tr.n, (t["batch"],), device=device, generator=gen)
        x, y, fg = tr.get(idx)
        if t["augment"]:
            x, y, fg = augment(x, y, fg, gen, t["max_rot_deg"], t["aug_zoom"], t["aug_intensity"])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=t["bf16"]):
            pred = model(x)
        pred = pred.float()
        l1 = F.l1_loss(pred, y)
        ss = ssim(pred, y).mean()
        loss = l1 + t["ssim_w"] * (1 - ss)
        if t["fft_w"]:  # optional FFT-magnitude L1 (PLAN §6.6); ortho FFT keeps it on the pixel-L1 scale (Parseval)
            loss = loss + t["fft_w"] * (torch.fft.rfft2(pred, norm="ortho").abs()
                                        - torch.fft.rfft2(y, norm="ortho").abs()).abs().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"] or float("inf"))
        opt.step()
        acc = torch.stack([loss.detach(), l1.detach(), ss.detach(), gnorm.detach().float()])
        run_loss = run_loss + acc
        seen += 1
        if (it + 1) % t["log_every"] == 0:
            torch.cuda.synchronize()
            ips = seen / (time.time() - tic)
            lo, l1m, ssm, gn_ = (run_loss / seen).tolist()
            log.writerow([it + 1, lo, opt.param_groups[0]["lr"], round(ips, 2)]); logf.flush()
            info["it_per_s"] = ips
            if run:
                run.log({"train/loss": lo, "train/l1": l1m, "train/ssim": ssm, "train/grad_norm": gn_,
                         "train/lr": opt.param_groups[0]["lr"], "train/it_per_s": ips,
                         "train/epoch": (it + 1) * t["batch"] / tr.n}, step=it + 1)
            tic, run_loss, seen = time.time(), 0.0, 0
        if (it + 1) % t["val_every"] == 0 or it + 1 == t["iters"]:
            m = evaluate(model, va, t["val_batch"], t["bf16"])
            vlog.writerow([it + 1] + [round(m[k], 4) for k in ("psnr", "psnr_fg", "ssim", "psnr_input")]); valf.flush()
            if run:
                import wandb
                run.log({**{f"val/{k}": v for k, v in m.items()}, "val/psnr_gain": m["psnr"] - m["psnr_input"],
                         "val/examples": wandb.Image(val_images(model, va, min(t["n_val_images"], va.n), t["bf16"]),
                                                     caption="X | prediction | Y | |error|×4")}, step=it + 1)
            if m["psnr"] > best:
                best = m["psnr"]
                torch.save(dict(model=model.state_dict(), it=it + 1, val=m, cfg=cfg), out / "best.pt")
                info["best"] = dict(it=it + 1, **m)
                if run:
                    run.summary.update({f"best_val/{k}": v for k, v in info["best"].items()})
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), gen=gen.get_state(), it=it + 1,
                            best=best), last)
            if verbose:
                print(f"[{cfg['name']}] it {it + 1:6d}  val PSNR {m['psnr']:.2f} (input {m['psnr_input']:.2f}) "
                      f"SSIM {m['ssim']:.4f}  best {best:.2f}  {info.get('it_per_s', 0):.1f} it/s", flush=True)
    logf.close(); valf.close()
    if "best" not in info and (out / "summary.json").exists():
        info["best"] = json.loads((out / "summary.json").read_text()).get("best")
    (out / "summary.json").write_text(json.dumps(info, indent=2))
    if run:
        run.summary.update({"it_per_s": info.get("it_per_s")})
        run.finish()
    return info


def log_test(run_dir, metrics, tables=None):
    """Final evaluation only (scripts/40_evaluate.py): attach test/* metrics to the run's existing wandb run.
    metrics: flat dict, e.g. {"psnr": .., "ssim": .., "psnr_fg": .., "hfen": .., "edge_f1": ..};
    tables: optional {name: pandas.DataFrame} (e.g. per-patient or per-severity results)."""
    import wandb
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    w = cfg["wandb"]
    run = wandb.init(project=w["project"], entity=w["entity"], id=(run_dir / "wandb_id.txt").read_text().strip(),
                     resume="must", mode=w["mode"], dir=str(run_dir))
    run.summary.update({f"test/{k}": v for k, v in metrics.items()})
    for name, df in (tables or {}).items():
        run.log({f"test/{name}": wandb.Table(dataframe=df)})
    run.finish()
