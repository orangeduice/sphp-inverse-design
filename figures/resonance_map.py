"""Resonance map and achievable-depth envelope of the dataset (in the spirit of Ellis et al., Sci. Rep. 6, 32959 (2016)).

    PYTHONPATH=src python figures/resonance_map.py --runs ../runs --data ../data/2026_04_15_full_pisa_data.h5

Every dip in every dataset spectrum (all 9800 COMSOL spectra) is found with find_peaks on 1 - R, prominence > 0.1
(the definition used in the final evaluation). For each dip: frequency, minimum R, prominence, and whether it is
*isolated*: the only dip with prominence > 0.1 within +/- 0.5 THz of it (the local scoring window).

Writes runs/resonance_map/:
  dips.csv            one row per dip (sample index, geometry, aspect ratios, dip freq, min R, prominence, isolated)
  10_resonance_map.png  dip frequency vs aspect ratio h/sqrt(dw), elongation, and pillar size; colour = min R
  11_depth_envelope.png deepest isolated (and any) dip vs frequency, the deepest target-like dip and the 18 FIG3
                        targets
  envelope.md         the envelope at each FIG3 centre

The envelope describes what the *sampled* geometry space produces, not a hard physical bound.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).parent))
from training_report import C, GRID, INK, INK2, MUTED  # noqa: E402

from sphp_inverse.data import load_dataset  # noqa: E402
from sphp_inverse.metrics import dip_metrics  # noqa: E402
from sphp_inverse.targets import FIG3  # noqa: E402

PROM = 0.1
HALF = 0.5
BIN = 0.05  # THz, envelope bin width
MAX_FWHM = 0.3      # THz (target 0.2)
MIN_BASELINE = 0.8  # median R in the window (target baseline 0.95)


def target_like(freq, R, centre):
    """Per FIG3 centre: the deepest dataset dip that is centred (deepest point within +/- BIN of the centre), isolated
    in centre +/- 0.5 THz, and, cumulatively, narrow (FWHM <= MAX_FWHM) and on a high baseline (median R >= MIN_BASELINE).
    Returns min R for each level of the filter and the count of spectra at the last level."""
    m = np.abs(freq - centre) <= HALF + 1e-4
    Rm = R[:, m]
    near = np.flatnonzero(np.abs(freq[m][Rm.argmin(1)] - centre) <= BIN)
    sel = [i for i in near if len(find_peaks(1 - Rm[i], prominence=PROM)[0]) == 1]
    res = np.array([(dip_metrics(freq, R[i], m).fwhm, Rm[i].min(), np.median(Rm[i])) for i in sel]).reshape(-1, 3)
    narrow = res[:, 0] <= MAX_FWHM
    clean = narrow & (res[:, 2] >= MIN_BASELINE)
    lo = lambda k: float(res[k, 1].min()) if k.any() else np.nan
    return lo(np.ones(len(res), bool)), lo(narrow), lo(clean), int(clean.sum())


def all_dips(freq, R):
    rows = []
    for i, s in enumerate(R):
        pk, props = find_peaks(1 - s, prominence=PROM)
        f = freq[pk]
        for j, p in enumerate(pk):
            n_near = int(np.sum(np.abs(f - f[j]) <= HALF + 1e-4))
            rows.append((i, float(f[j]), float(s[p]), float(props["prominences"][j]), n_near == 1))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="../runs")
    ap.add_argument("--data", default="../data/2026_04_15_full_pisa_data.h5")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    runs = Path(a.runs).resolve()
    out = runs / "resonance_map"
    out.mkdir(exist_ok=True)
    ds = load_dataset(a.data)
    freq, geo = ds.freq.astype(float), ds.geo.astype(float)
    h, d, w = geo[:, 0], geo[:, 1], geo[:, 2]
    size = np.sqrt(d * w)
    ar_h = h / size
    elong = np.maximum(d / w, w / d)

    dips = all_dips(freq, ds.R)
    idx = np.array([r[0] for r in dips])
    df, dR, dprom = (np.array([r[k] for r in dips]) for k in (1, 2, 3))
    iso = np.array([r[4] for r in dips])
    print(f"{len(ds.R)} spectra, {len(dips)} dips (prominence > {PROM}), {iso.sum()} isolated; "
          f"{np.mean(np.bincount(idx, minlength=len(ds.R)) == 0):.1%} of spectra have no dip")

    with open(out / "dips.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["sample", "h_pill", "d_pill", "w_pill", "d_sep", "w_sep", "angle", "h_over_sqrt_dw",
                     "elongation", "dip_THz", "min_R", "prominence", "isolated"])
        for k in range(len(dips)):
            i = idx[k]
            wr.writerow([i, *np.round(geo[i], 5), round(ar_h[i], 5), round(elong[i], 5),
                         round(df[k], 4), round(dR[k], 5), round(dprom[k], 5), int(iso[k])])

    # ---- 10: resonance map
    cmap = "viridis"
    order = np.argsort(-dR)  # draw deepest dips last (on top)
    xs = (("pillar aspect ratio  h / √(d·w)", ar_h, False), ("in-plane elongation  max(d/w, w/d)", elong, True),
          ("pillar size  √(d·w)  (µm)", size, False))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4), sharey=True)
    for col, (lab, x, logx) in enumerate(xs):
        for row, sel, ttl in ((0, np.ones_like(iso), "all dips"), (1, iso, "isolated dips only (one dip within ± 0.5 THz)")):
            ax = axes[row, col]
            o = order[sel[order]]
            sc = ax.scatter(x[idx[o]], df[o], c=dR[o], s=3, cmap=cmap, vmin=0, vmax=0.9, lw=0, rasterized=True)
            if logx:
                ax.set_xscale("log")
            ax.set_title(f"{ttl}", loc="left", fontsize=9.5)
            if row == 1:
                ax.set_xlabel(lab)
            for c in FIG3.centres():
                ax.axhline(c, color=GRID, lw=0.5, zorder=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("dip frequency (THz)")
    cb = fig.colorbar(sc, ax=axes, shrink=0.8, pad=0.01)
    cb.set_label("reflectance at dip (min R)")
    fig.suptitle("Resonance map of the dataset: every dip (prominence > 0.1) in 9800 COMSOL spectra vs pillar geometry "
                 "(grey lines: FIG3 target centres)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.savefig(out / "10_resonance_map.png", bbox_inches="tight")
    plt.close(fig)

    # ---- 11: envelope
    edges = np.arange(freq[0], freq[-1] + BIN, BIN)
    mid = (edges[:-1] + edges[1:]) / 2

    def env(sel):
        lo, n = np.full(len(mid), np.nan), np.zeros(len(mid), int)
        b = np.digitize(df[sel], edges) - 1
        for k in range(len(mid)):
            v = dR[sel][b == k]
            n[k] = len(v)
            if len(v):
                lo[k] = v.min()
        return lo, n

    env_all, n_all = env(np.ones_like(iso))
    env_iso, n_iso = env(iso)
    p05_iso = np.full(len(mid), np.nan)  # 5th percentile: the envelope without single outliers
    b = np.digitize(df[iso], edges) - 1
    for k in range(len(mid)):
        v = dR[iso][b == k]
        if len(v) >= 5:
            p05_iso[k] = np.percentile(v, 5)

    centres = FIG3.centres()
    tmin = FIG3.spectra(freq).min(1)

    fig, (ax, axn) = plt.subplots(2, 1, figsize=(11, 7.4), sharex=True, gridspec_kw={"height_ratios": [3, 1.1]})
    ax.step(mid, env_all, where="mid", color=MUTED, lw=1.3, label="deepest dip, any (dataset)")
    ax.step(mid, env_iso, where="mid", color=C["blue"], lw=1.8, label="deepest isolated dip (dataset)")
    ax.step(mid, p05_iso, where="mid", color=C["blue"], lw=1.0, ls=":", label="5th percentile of isolated dips")
    tl = np.array([target_like(freq, ds.R, c) for c in centres])
    ax.scatter(centres, tl[:, 2], marker="D", color=C["blue"], s=34, zorder=5,
               label=f"deepest target-like dip (isolated, FWHM ≤ {MAX_FWHM} THz, median R ≥ {MIN_BASELINE})")
    ax.scatter(centres, tmin, marker="x", color=INK, s=40, zorder=5, label="FIG3 target (min R)")
    ax.axvspan(FIG3.f_lo, FIG3.f_hi, color=GRID, alpha=0.5, zorder=0)
    for c, v in zip(centres, tl[:, 2]):
        if np.isnan(v):
            ax.annotate("none", (c, 0.62), ha="center", va="bottom", fontsize=7.5, color=C["blue"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("reflectance at dip (lower = deeper)")
    ax.legend(loc="upper left", fontsize=7.5, ncol=2)
    ax.set_title("Achievable dip depth vs frequency: lower envelope of the dataset (shaded: FIG3 window)",
                 loc="left")
    axn.bar(mid, n_iso, width=BIN * 0.9, color=C["blue"], alpha=0.7, label="isolated dips")
    axn.bar(mid, n_all - n_iso, bottom=n_iso, width=BIN * 0.9, color=MUTED, alpha=0.5, label="dips with a neighbour")
    axn.set_ylabel(f"dips per {BIN:g} THz")
    axn.set_xlabel("frequency (THz)")
    axn.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "11_depth_envelope.png")
    plt.close(fig)

    # ---- table at the FIG3 centres
    near = lambda c, sel: sel & (np.abs(df - c) <= BIN)  # dips within +/- 0.05 THz of the centre
    lines = ["# Achievable dip depth at the FIG3 centres (dataset, 9800 COMSOL spectra)\n",
             f"Dips within ± {BIN} THz of each centre. Isolated = only dip with prominence > {PROM} within ± {HALF} THz.\n",
             f"Target-like = deepest point within ± {BIN} THz of the centre, isolated, FWHM ≤ {MAX_FWHM} THz, median R in the "
             f"window ≥ {MIN_BASELINE} (the target: FWHM 0.2 THz, baseline 0.95).\n",
             "| # | centre (THz) | target min R | deepest any | deepest isolated | centred + isolated | + narrow | + high baseline (target-like) | target-like spectra (n) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for t, c in enumerate(centres):
        a_, i_ = near(c, np.ones_like(iso)), near(c, iso)
        f = lambda m: f"{dR[m].min():.2f}" if m.any() else "–"
        h = lambda v: "–" if np.isnan(v) else f"{v:.2f}"
        lines.append(f"| {t} | {c:.3f} | {tmin[t]:.2f} | {f(a_)} | {f(i_)} | {h(tl[t, 0])} | {h(tl[t, 1])} | {h(tl[t, 2])} | "
                     f"{int(tl[t, 3])} |")
    (out / "envelope.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
