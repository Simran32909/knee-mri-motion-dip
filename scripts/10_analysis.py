"""Phase 2 (PLAN §2): paired spatial-frequency / directional analysis of X (motion) vs Y (clean) vs R = X - Y.
TRAIN split only (data/processed/train.npz); val/test are never read. CPU only.

    python scripts/10_analysis.py [--limit N]     ->  results/analysis/

Per slice: Fourier radial profile + low/mid/high band energy, angular energy (12 sectors), Sobel gradient
magnitude / total variation / orientation histogram, Laplacian pyramid + db2 wavelet subband energy,
Gabor bank (8 orientations x 2 scales), ghost leakage into the background above/below vs left/right of
the knee, severity = NRMSE(X, Y).
Statistics are aggregated PER PATIENT (slices are not independent): paired Wilcoxon X vs Y with Holm
correction, Spearman of each feature's change vs severity.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pywt
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dipmri.features import DIPFeatures  # noqa: E402

OUT = ROOT / "results/analysis"
NRAD, NANG = 64, 12
BANDS = {"low": (0.0, 0.1), "mid": (0.1, 0.3), "high": (0.3, 1.0)}  # radius as a fraction of Nyquist
THETAS = tuple(np.arange(0, 180, 22.5))
FREQS = (0.08, 0.2)


# ----------------------------------------------------------------------------- geometry helpers
def freq_maps(h, w):
    yy, xx = np.indices((h, w))
    dy, dx = (yy - h // 2) / (h / 2), (xx - w // 2) / (w / 2)
    r = np.hypot(dy, dx)
    ang = np.mod(np.degrees(np.arctan2(dy, dx)), 180)  # 90° = up-down axis of the spectrum
    inside = r <= 1
    rad_idx = np.where(inside, np.minimum((r * NRAD).astype(int), NRAD - 1), -1)
    ang_ok = inside & (r > 0.05)
    ang_idx = np.where(ang_ok, np.minimum((ang / 180 * NANG).astype(int), NANG - 1), -1)
    def onehot(idx, n):
        m = np.zeros((h * w, n), np.float32)
        ok = idx.ravel() >= 0
        m[np.where(ok)[0], idx.ravel()[ok]] = 1
        return m
    band = np.zeros((h * w, 3), np.float32)
    for j, (a, b) in enumerate(BANDS.values()):
        band[:, j] = ((r > a) & (r <= b)).ravel()
    return onehot(rad_idx, NRAD), onehot(ang_idx, NANG), band


def leak(r2, fg, valid, margin=6):
    """Mean R² in the air above/below the knee (within its column span) vs left/right (within its row span).
    Only REAL image pixels count: the zero padding added by crop/pad (X = Y = 0 exactly) is excluded, otherwise
    narrow scans would look artifact-free on the padded sides."""
    out = np.full((len(r2), 2), np.nan, np.float32)
    r2 = np.where(valid, r2, np.nan)
    for i in range(len(r2)):
        rows, cols = np.where(fg[i].any(1))[0], np.where(fg[i].any(0))[0]
        if len(rows) < 10 or len(cols) < 10:
            continue
        r0, r1, c0, c1 = rows[0] - margin, rows[-1] + margin, cols[0] - margin, cols[-1] + margin
        ud = np.concatenate([r2[i, :max(r0, 0), max(c0, 0):c1 + 1].ravel(), r2[i, r1 + 1:, max(c0, 0):c1 + 1].ravel()])
        lr = np.concatenate([r2[i, max(r0, 0):r1 + 1, :max(c0, 0)].ravel(), r2[i, max(r0, 0):r1 + 1, c1 + 1:].ravel()])
        ud, lr = ud[np.isfinite(ud)], lr[np.isfinite(lr)]
        if ud.size > 200 and lr.size > 200:
            out[i] = ud.mean(), lr.mean()
    return out


# ----------------------------------------------------------------------------- per-slice features
def slice_features(x, y, fg, feats, M_rad, M_ang, M_band):
    n = len(x)
    r = x - y
    out = {"sev": np.linalg.norm((r).reshape(n, -1), axis=1) / np.linalg.norm(y.reshape(n, -1), axis=1)}
    sums = {}
    for name, im in (("X", x), ("Y", y), ("R", r)):
        F = np.fft.fftshift(np.fft.fft2(im), axes=(-2, -1))
        P = (np.abs(F) ** 2).reshape(n, -1).astype(np.float32) / im[0].size
        out[f"rad_{name}"] = P @ M_rad / np.maximum(M_rad.sum(0), 1)
        out[f"ang_{name}"] = P @ M_ang
        out[f"band_{name}"] = P @ M_band
        sums[f"logF_{name}"] = np.log1p(np.abs(F)).sum(0)
        t = torch.from_numpy(im[:, None].astype(np.float32))
        bands, low = feats.pyramid(t)
        out[f"pyr_{name}"] = np.stack([(b ** 2).mean((1, 2, 3)).numpy() for b in bands] + [(low ** 2).mean((1, 2, 3)).numpy()], 1)
        co = pywt.wavedec2(im, "db2", level=3, axes=(-2, -1))  # [cA3, (H3,V3,D3), (H2..), (H1..)]
        det = [d for lvl in reversed(co[1:]) for d in lvl]       # level 1 (finest) first: H1 V1 D1 H2 ...
        out[f"wav_{name}"] = np.stack([(d ** 2).mean((-2, -1)) for d in det], 1)
        if name in ("X", "Y"):
            g = feats.G(t)
            gx, gy, gm = g[:, 0].numpy(), g[:, 1].numpy(), g[:, 2].numpy()
            out[f"gmag_{name}"] = gm.mean((1, 2))
            out[f"tv_{name}"] = (np.abs(gx) + np.abs(gy)).mean((1, 2))
            ori = np.mod(np.degrees(np.arctan2(gy, gx)), 180)
            idx = np.minimum((ori / 180 * NANG).astype(int), NANG - 1)
            out[f"gori_{name}"] = np.stack([np.bincount(idx[i].ravel(), gm[i].ravel(), NANG) for i in range(n)])
            out[f"gab_{name}"] = feats.D(t).mean((2, 3)).numpy()
    valid = (x != 0) | (y != 0)
    out["leak_R"] = leak(r ** 2, fg, valid)
    out["leak_Y"] = leak(y ** 2, fg, valid)
    return out, sums


def run_features(limit):
    z = np.load(ROOT / "data/processed/train.npz")
    n = len(z["k"]) if not limit else min(limit, len(z["k"]))
    h, w = z["x"].shape[1:]
    M_rad, M_ang, M_band = freq_maps(h, w)
    feats = DIPFeatures(blocks=("D",), gabor_freqs=FREQS, gabor_thetas=THETAS)
    torch.set_num_threads(16)
    acc, sums = {}, {}
    for i in range(0, n, 64):
        x = z["x"][i:min(i + 64, n)].astype(np.float32)
        y = z["y"][i:min(i + 64, n)].astype(np.float32)
        with torch.no_grad():
            o, s = slice_features(x, y, z["fg"][i:min(i + 64, n)], feats, M_rad, M_ang, M_band)
        for k, v in o.items():
            acc.setdefault(k, []).append(v)
        for k, v in s.items():
            sums[k] = sums.get(k, 0) + v
        if (i // 64) % 20 == 0:
            print(f"  {min(i + 64, n)}/{n} slices", flush=True)
    feat = {k: np.concatenate(v) for k, v in acc.items()}
    feat["pair"] = z["pair"][:n]
    feat["patient"] = np.array([p.split("_transection")[0] for p in feat["pair"]])
    maps = {k: v / n for k, v in sums.items()}
    np.savez(OUT / "slice_features.npz", **feat, **{f"map_{k}": v for k, v in maps.items()})
    return feat, maps


# ----------------------------------------------------------------------------- statistics
def scalar_features(f):
    """Plain-language name -> (X values, Y values) per slice."""
    d = {}
    for j, b in enumerate(BANDS):
        d[f"spectrum energy, {b} frequencies"] = (f["band_X"][:, j], f["band_Y"][:, j])
    ax_names = {0: "left-right axis", 3: "diagonal ↘ axis", 6: "up-down axis", 9: "diagonal ↗ axis"}
    for s, nm in ax_names.items():  # sectors s and s-1 (wrapping) centred on 0/45/90/135 degrees
        sec = [s % NANG, (s - 1) % NANG]
        tot_x, tot_y = f["ang_X"].sum(1), f["ang_Y"].sum(1)
        d[f"share of spectrum energy along {nm}"] = (f["ang_X"][:, sec].sum(1) / tot_x, f["ang_Y"][:, sec].sum(1) / tot_y)
    d["edge strength (mean Sobel magnitude)"] = (f["gmag_X"], f["gmag_Y"])
    d["total variation"] = (f["tv_X"], f["tv_Y"])
    for k, nm in enumerate(["finest", "medium", "coarse", "low-pass"]):
        d[f"pyramid energy, {nm} band"] = (f["pyr_X"][:, k], f["pyr_Y"][:, k])
    for lv in range(3):
        for j, o in enumerate(["horizontal", "vertical", "diagonal"]):
            d[f"wavelet energy, level {lv + 1} {o} detail"] = (f["wav_X"][:, 3 * lv + j], f["wav_Y"][:, 3 * lv + j])
    for k, (fr, th) in enumerate([(fr, th) for fr in FREQS for th in THETAS]):
        d[f"Gabor {'wide' if fr < 0.1 else 'narrow'} {th:g}°"] = (f["gab_X"][:, k], f["gab_Y"][:, k])
    return d


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1, run)
    return adj


def statistics(f):
    pat = pd.Series(f["patient"])
    sev_p = pd.Series(f["sev"]).groupby(pat).mean()
    rows = []
    for name, (xv, yv) in scalar_features(f).items():
        xp, yp = pd.Series(xv).groupby(pat).mean(), pd.Series(yv).groupby(pat).mean()
        rel = (xp - yp) / yp.abs().clip(lower=1e-12)
        w = stats.wilcoxon(xp, yp)
        rho, prho = stats.spearmanr(rel, sev_p[rel.index])
        rows.append(dict(feature=name, median_change_pct=100 * rel.median(), patients_X_higher_pct=100 * (xp > yp).mean(),
                         wilcoxon_p=w.pvalue, spearman_vs_severity=rho, spearman_p=prho, n_patients=len(xp)))
    t = pd.DataFrame(rows)
    t["wilcoxon_p_holm"] = holm(t.wilcoxon_p)
    t["spearman_p_holm"] = holm(t.spearman_p)
    t["reproducible"] = (t.wilcoxon_p_holm < 0.01) & ((t.patients_X_higher_pct >= 75) | (t.patients_X_higher_pct <= 25))
    return t.sort_values("median_change_pct", key=np.abs, ascending=False)


# ----------------------------------------------------------------------------- ghost direction per scan
def ghost_direction(f):
    pairs = pd.Series(f["pair"])
    lr = pd.DataFrame(f["leak_R"], columns=["ud", "lr"]); ly = pd.DataFrame(f["leak_Y"], columns=["ud", "lr"])
    g = pd.DataFrame({"pair": pairs, "R_ud": lr.ud, "R_lr": lr.lr, "Y_ud": ly.ud, "Y_lr": ly.lr, "sev": f["sev"]})
    g = g.groupby("pair").mean()
    g["leak_ratio_ud_over_lr"] = g.R_ud / g.R_lr
    g["direction"] = np.select([g.leak_ratio_ud_over_lr > 1.5, g.leak_ratio_ud_over_lr < 1 / 1.5],
                               ["up-down", "left-right"], "unclear")
    inv = pd.read_csv(ROOT / "data/inventory.csv", dtype={"series": str})
    inv = inv[(inv.plane == "transection") & (inv.split == "train")].copy()
    inv["pair"] = inv.patient + "_transection_" + inv.series
    inv = inv.set_index("pair")
    assert inv.index.is_unique
    g = g.join(inv[["sequence", "shape_art", "scanner", "field_T", "axcodes_art"]])
    sh = g.shape_art.str.split("x", expand=True).astype(int)
    # displayed slice = vol[:, :, k].T  ->  width = axis-0 size, height = axis-1 size
    g["display_w"], g["display_h"] = sh[0], sh[1]
    g["matrix_shape"] = np.select([g.display_w < g.display_h, g.display_w > g.display_h],
                                  ["narrower left-right", "narrower up-down"], "square")
    g["protocol_suffix"] = g.sequence.str.extract(r"_(R|L)$")[0].fillna("none")
    g["severity_tercile"] = pd.qcut(g.sev, 3, labels=["mild", "moderate", "severe"])
    return g


# ----------------------------------------------------------------------------- figures
def figures(f, maps, t, g):
    plt.rcParams.update({"font.size": 11})
    # 1. spectrum
    fig = plt.figure(figsize=(20, 11))
    a = fig.add_subplot(2, 3, 1)
    d = maps["logF_X"] - maps["logF_Y"]; v = np.percentile(np.abs(d), 99)
    a.imshow(d, cmap="RdBu_r", vmin=-v, vmax=v); a.set_title("Average frequency picture: X minus Y\nred = motion ADDS energy here, blue = removes"); a.axis("off")
    a = fig.add_subplot(2, 3, 2)
    a.imshow(maps["logF_R"], cmap="magma"); a.set_title("Average frequency picture of the artifact R = X − Y"); a.axis("off")
    a = fig.add_subplot(2, 3, 3)
    rr = (np.arange(NRAD) + 0.5) / NRAD
    for nm, c in (("X", "#c92a2a"), ("Y", "#1971c2"), ("R", "#2b8a3e")):
        a.semilogy(rr, f[f"rad_{nm}"].mean(0), c=c, label={"X": "X (motion)", "Y": "Y (clean)", "R": "R = X − Y"}[nm])
    for b in (0.1, 0.3):
        a.axvline(b, c="gray", ls=":")
    a.set_xlabel("frequency (0 = centre / broad shapes, 1 = finest detail)"); a.set_ylabel("average energy")
    a.set_title("Energy at each frequency (ring average)"); a.legend()
    a = fig.add_subplot(2, 3, (4, 6))
    pat = pd.Series(f["patient"])
    data = [(pd.Series(f["band_X"][:, j]).groupby(pat).mean() / pd.Series(f["band_Y"][:, j]).groupby(pat).mean()).values
            for j in range(3)]
    a.boxplot(data, labels=[f"{b}\n({BANDS[b][0]}–{BANDS[b][1]})" for b in BANDS], vert=False, showfliers=False)
    a.axvline(1, c="k", lw=1); a.set_xscale("log")
    a.set_xlabel("energy in X ÷ energy in Y, one value per patient (>1 = motion adds energy)")
    a.set_title(f"Per frequency band, across {len(data[0])} training patients")
    fig.suptitle("Phase 2 · Fourier: where in frequency does motion change the image?  (train split only)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "1_spectrum.png", dpi=75); plt.close(fig)

    # 2. direction
    fig = plt.figure(figsize=(21, 11))
    th = np.deg2rad((np.arange(NANG) + 0.5) * 180 / NANG)
    def polar(pos, vals, labels, title):
        a = fig.add_subplot(2, 3, pos, projection="polar")
        for v_, lab, c in zip(vals, labels, ("#c92a2a", "#1971c2", "#2b8a3e")):
            v_ = np.r_[v_, v_]; a.plot(np.r_[th, th + np.pi, th[0]], np.r_[v_, v_[0]], c=c, label=lab)
        a.set_title(title, pad=18); a.legend(loc="lower left", fontsize=9, bbox_to_anchor=(-0.15, -0.15))
        return a
    nrm = lambda m: (m / m.sum(1, keepdims=True)).mean(0)
    polar(1, [nrm(f["ang_X"]), nrm(f["ang_Y"]), nrm(f["ang_R"])], ["X", "Y", "R"],
          "Share of spectrum energy per direction\n(90° = up-down axis of the frequency picture)")
    polar(2, [nrm(f["gori_X"]), nrm(f["gori_Y"])], ["X", "Y"], "Edge directions (gradient orientation)")
    gx, gy = f["gab_X"].mean(0), f["gab_Y"].mean(0)
    a = fig.add_subplot(2, 3, 3)
    for k, (fr, c) in enumerate(zip(FREQS, ("#e8590c", "#5f3dc4"))):
        s = slice(k * len(THETAS), (k + 1) * len(THETAS))
        a.plot(THETAS, 100 * (gx[s] / gy[s] - 1), "o-", c=c, label=f"{'wide' if fr < 0.1 else 'narrow'} stripes (f={fr})")
    a.axhline(0, c="k", lw=1); a.set_xticks(THETAS)
    a.set_xticklabels([f"{t:g}°" for t in THETAS], rotation=45)
    a.set_xlabel("stripe detector angle (0° = | stripes, 90° = — stripes)"); a.set_ylabel("X vs Y response (%)")
    a.set_title("Stripe detectors (Gabor): how much MORE they fire on X"); a.legend()
    a = fig.add_subplot(2, 3, (4, 5))
    lrt = np.log2(g.leak_ratio_ud_over_lr.replace([np.inf, -np.inf], np.nan).dropna())
    a.hist(lrt, bins=40, color="#868e96")
    for v_ in (np.log2(1.5), -np.log2(1.5)):
        a.axvline(v_, c="k", ls=":")
    a.set_xlabel("log₂( artifact in the air above/below the knee ÷ left/right of it )   →  right = ghosts run up-down")
    a.set_ylabel("training pairs"); cnt = g.direction.value_counts()
    a.set_title("NOT RELIABLE (see 5_ghost_examples.png): ghost direction per scan: "
                + ", ".join(f"{k} {v}" for k, v in cnt.items()), color="#c92a2a")
    a = fig.add_subplot(2, 3, 6)
    ct = pd.crosstab(g.matrix_shape, g.direction)
    ct.plot.barh(stacked=True, ax=a, color={"up-down": "#1971c2", "left-right": "#c92a2a", "unclear": "#adb5bd"})
    a.set_xlabel("training pairs"); a.set_ylabel(""); a.set_title("NOT RELIABLE: ghost direction vs matrix shape", color="#c92a2a")
    fig.suptitle("Phase 2 · Direction: does motion favour one direction?  (train split only)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(OUT / "2_direction.png", dpi=75); plt.close(fig)

    # 3. multi-scale
    fig, ax = plt.subplots(1, 2, figsize=(18, 6.5))
    lv = ["finest", "medium", "coarse", "low-pass"]
    xpos = np.arange(4)
    for k, (nm, c) in enumerate((("X", "#c92a2a"), ("Y", "#1971c2"), ("R", "#2b8a3e"))):
        ax[0].bar(xpos + (k - 1) * 0.27, f[f"pyr_{nm}"].mean(0), 0.27, color=c, label=nm)
    ax[0].set_yscale("log"); ax[0].set_xticks(xpos); ax[0].set_xticklabels(lv); ax[0].legend()
    ax[0].set_title("Laplacian pyramid: average energy per band")
    pat = pd.Series(f["patient"])
    names = [f"L{l + 1} {o}" for l in range(3) for o in ("horiz.", "vert.", "diag.")]
    ratio = [(pd.Series(f["wav_X"][:, j]).groupby(pat).mean() / pd.Series(f["wav_Y"][:, j]).groupby(pat).mean()).values for j in range(9)]
    ax[1].boxplot(ratio, labels=names, showfliers=False); ax[1].axhline(1, c="k", lw=1); ax[1].set_yscale("log")
    ax[1].set_title("Wavelet (db2) detail energy, X ÷ Y per patient  (L1 = finest)"); ax[1].tick_params(axis="x", rotation=30)
    fig.suptitle("Phase 2 · Multi-scale: which scales does motion change?  (train split only)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(OUT / "3_multiscale.png", dpi=75); plt.close(fig)

    # 4. effect sizes
    tt = t.sort_values("median_change_pct")
    fig, ax = plt.subplots(1, 2, figsize=(20, max(8, 0.32 * len(tt))), gridspec_kw=dict(width_ratios=[2, 1]))
    col = np.where(tt.reproducible, "#2b8a3e", "#adb5bd")
    ax[0].barh(tt.feature, tt.median_change_pct, color=col); ax[0].axvline(0, c="k", lw=1)
    ax[0].set_xlabel("median change X vs Y per patient (%)   — green = reproducible (Holm p<0.01 and ≥75% of patients agree)")
    ax[1].barh(tt.feature, tt.spearman_vs_severity, color=np.where(tt.spearman_p_holm < 0.01, "#1971c2", "#adb5bd"))
    ax[1].axvline(0, c="k", lw=1); ax[1].set_yticklabels([]); ax[1].set_xlabel("Spearman ρ: change vs artifact severity (blue = Holm p<0.01)")
    fig.suptitle(f"Phase 2 · Every measured feature, motion vs clean ({int(t.n_patients.iloc[0])} training patients)", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(OUT / "4_effects.png", dpi=70); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N train slices")
    ap.add_argument("--reuse", action="store_true", help="reuse results/analysis/slice_features.npz")
    ap.add_argument("--redo-leak", action="store_true", help="with --reuse: recompute only the ghost-leak measure")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.reuse:
        z = np.load(OUT / "slice_features.npz", allow_pickle=False)
        f = {k: z[k] for k in z.files if not k.startswith("map_")}
        maps = {k[4:]: z[k] for k in z.files if k.startswith("map_")}
        if a.redo_leak:
            d = np.load(ROOT / "data/processed/train.npz")
            lr_, ly_ = [], []
            for i in range(0, len(f["sev"]), 256):
                x = d["x"][i:i + 256].astype(np.float32); y = d["y"][i:i + 256].astype(np.float32)
                valid = (x != 0) | (y != 0)
                lr_.append(leak((x - y) ** 2, d["fg"][i:i + 256], valid)); ly_.append(leak(y ** 2, d["fg"][i:i + 256], valid))
            f["leak_R"], f["leak_Y"] = np.concatenate(lr_), np.concatenate(ly_)
            np.savez(OUT / "slice_features.npz", **f, **{f"map_{k}": v for k, v in maps.items()})
            print("recomputed ghost leak (padding excluded)")
    else:
        f, maps = run_features(a.limit)
    t = statistics(f)
    t.to_csv(OUT / "feature_stats.csv", index=False)
    g = ghost_direction(f)
    g.to_csv(OUT / "ghost_direction_per_pair.csv")
    figures(f, maps, t, g)
    summ = dict(
        n_slices=int(len(f["sev"])), n_pairs=int(len(set(f["pair"]))), n_patients=int(len(set(f["patient"]))),
        severity_nrmse=dict(median=float(np.median(f["sev"])), p10=float(np.percentile(f["sev"], 10)),
                            p90=float(np.percentile(f["sev"], 90))),
        reproducible_features=t[t.reproducible].feature.tolist(),
        ghost_direction_NOTE=("leak-based per-scan direction is NOT reliable: confounded by a horizontal dotted-line "
                              "artifact, other leg / tissue at the frame edge, and full-width ghost bands "
                              "(checked in 5_ghost_examples.png). Do not use the counts below as a finding."),
        ghost_direction_counts=g.direction.value_counts().to_dict(),
        ghost_direction_vs_matrix_shape=pd.crosstab(g.matrix_shape, g.direction).to_dict(),
        ghost_direction_vs_protocol_suffix=pd.crosstab(g.protocol_suffix, g.direction).to_dict(),
        ghost_direction_vs_scanner=pd.crosstab(g.scanner, g.direction).to_dict(),
        ghost_direction_vs_severity=pd.crosstab(g.severity_tercile, g.direction).to_dict(),
    )
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2, default=str))
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 48)
    print(t[["feature", "median_change_pct", "patients_X_higher_pct", "wilcoxon_p_holm", "spearman_vs_severity",
             "reproducible"]].round(4).to_string(index=False))
    for k in ("matrix_shape", "protocol_suffix", "scanner", "severity_tercile"):
        print(f"\nghost direction vs {k}:\n", pd.crosstab(g[k], g.direction, margins=True))
    print("\nwrote", OUT)
