"""Old vs aspect-ratio model on the elongated test targets (elongation max(d/w, w/d) > 2), surrogate only.

    PYTHONPATH=src python figures/ar_elongated_eval.py --runs ../runs --data ../data/2026_04_15_full_pisa_data.h5

For each of the 89 test-split targets with elongation > 2, both models design with:
  plain    5 decoder samples, z ~ N(0, I) (same draws for both models)
  guided   designer.py with the final-evaluation settings (2000 candidates, 20 nearest training spectra,
           aggregate prior, 100 refinement steps), chooser surrogate_mlp_v1
All designs are judged by surrogate_resmlp_v1 (not the chooser). Lookup = best of the 5 nearest training spectra
(true COMSOL). Whole-spectrum MSE, best of 5.

Writes to runs/ar_elongated_eval/: scores.csv, summary.md, examples.png (best / middle / worst by AR guided score).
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
import torch

sys.path.insert(0, str(Path(__file__).parent))
from training_report import C, INK  # noqa: E402

from sphp_inverse import geometry  # noqa: E402
from sphp_inverse.data import load_dataset, reference_split  # noqa: E402
from sphp_inverse.designer import DesignConfig, design  # noqa: E402
from sphp_inverse.geo_param import elongation  # noqa: E402
from sphp_inverse.inference import load_model  # noqa: E402
from sphp_inverse.selection import aggregate_posterior  # noqa: E402
from sphp_inverse.surrogate import load_surrogate, predict_physical  # noqa: E402

MODELS = {"old": "exp/eps_sample_beta1e-2_long_seed0", "AR": "ar_study/reparam_reweight_seed0"}
MIN_ELONGATION = 2.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="../runs")
    ap.add_argument("--data", default="../data/2026_04_15_full_pisa_data.h5")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    runs = Path(a.runs).resolve()
    out = runs / "ar_elongated_eval"
    out.mkdir(exist_ok=True)
    ds = load_dataset(a.data)
    split = reference_split(len(ds.geo))
    el_test = elongation(ds.geo[split.test])
    pos = np.where(el_test > MIN_ELONGATION)[0]           # positions in the test split (= --test-idx)
    rows_ds = split.test[pos]
    targets = ds.R[rows_ds]
    Rtr = ds.R[split.train]
    chooser = load_surrogate(runs / "surrogate_mlp_v1")
    judge = load_surrogate(runs / "surrogate_resmlp_v1")
    print(f"{len(pos)} elongated test targets", flush=True)

    res = {}  # (model, method) -> (best mse (T,), mean mse (T,), best spectrum (T, F), valid frac (T,))
    for mname, mdir in MODELS.items():
        torch.manual_seed(0)
        model, scaler = load_model(runs / mdir)
        model = model.float().cpu().eval()
        geo_s = scaler.transform(ds.geo).astype(np.float32)
        latent = aggregate_posterior(model, geo_s[split.train], Rtr)
        dcfg = DesignConfig(n_out=5, n_candidates=2000, prior="aggregate", refine_steps=100, n_conditions=20, seed=0)
        eps = np.random.default_rng(0).standard_normal((len(pos), 5, model.cfg.latent_dim)).astype(np.float32)
        for method in ("plain", "guided"):
            best, mean, spec_b, valid = [], [], [], []
            for t, tgt in enumerate(targets):
                if method == "guided":
                    g, *_ = design(model, chooser, scaler, tgt, None, dcfg, latent, reference_spectra=Rtr)
                else:
                    with torch.no_grad():
                        g = model.decoder(torch.as_tensor(eps[t]), torch.as_tensor(tgt).expand(5, -1)).numpy()
                phys = scaler.inverse_transform(g)
                pred = predict_physical(*judge, phys)
                e = ((pred - tgt) ** 2).mean(1)
                f = geometry.check(phys)
                best.append(e.min()), mean.append(e.mean()), spec_b.append(pred[e.argmin()])
                valid.append(np.mean(f["in_bounds"] & f["aspect_ok"] & f["gap_ok"]))
            res[(mname, method)] = tuple(map(np.array, (best, mean, spec_b, valid)))
            print(f"{mname:4s} {method:6s} mean best-of-5 {np.mean(best):.5f}  median {np.median(best):.5f}", flush=True)

    lk = np.array([np.sort(((Rtr - t) ** 2).mean(1))[:5] for t in targets])
    lookup_best = lk[:, 0]

    with open(out / "scores.csv", "w", newline="") as f:
        w = csv.writer(f)
        keys = [f"{m}_{k}_{s}" for (m, k) in res for s in ("best", "mean", "valid")]
        w.writerow(["test_idx", "dataset_row", "elongation", *keys, "lookup_best"])
        for t in range(len(pos)):
            w.writerow([pos[t], rows_ds[t], el_test[pos[t]],
                        *[v for key in res for v in (res[key][0][t], res[key][1][t], res[key][3][t])], lookup_best[t]])

    # ---- summary
    lines = [f"# Elongated test targets (elongation > {MIN_ELONGATION:g}): old vs aspect-ratio model\n",
             f"{len(pos)} targets. Best-of-5 whole-spectrum MSE judged by surrogate_resmlp_v1. "
             "'AR wins' = AR best-of-5 lower than old on the same target.\n",
             "| Method | old mean | AR mean | old median | AR median | AR wins | old valid | AR valid |",
             "|---|---|---|---|---|---|---|---|"]
    for method in ("plain", "guided"):
        o, r = res[("old", method)], res[("AR", method)]
        lines.append(f"| {method} | {o[0].mean():.5f} | {r[0].mean():.5f} | {np.median(o[0]):.5f} | {np.median(r[0]):.5f} | "
                     f"{int((r[0] < o[0]).sum())}/{len(pos)} | {o[3].mean():.0%} | {r[3].mean():.0%} |")
    lines.append(f"| lookup (true COMSOL) | {lookup_best.mean():.5f} | | {np.median(lookup_best):.5f} | | | | |")
    bands = [(2, 2.5), (2.5, 3), (3, 4.1)]
    lines += ["\nGuided, by elongation band:\n", "| Elongation | n | old mean | AR mean | AR wins |", "|---|---|---|---|---|"]
    el = el_test[pos]
    for lo, hi in bands:
        m = (el >= lo) & (el < hi)
        o, r = res[("old", "guided")][0][m], res[("AR", "guided")][0][m]
        lines.append(f"| {lo}–{hi} | {m.sum()} | {o.mean():.5f} | {r.mean():.5f} | {int((r < o).sum())}/{m.sum()} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ---- examples: 3 best, 3 middle, 3 worst by AR guided best-of-5
    ar = res[("AR", "guided")][0]
    order = np.argsort(ar)
    mid = len(order) // 2
    picks = [("best", i) for i in order[:3]] + [("middle", i) for i in order[mid - 1:mid + 2]] + [("worst", i) for i in order[-3:]]
    fig, axes = plt.subplots(3, 3, figsize=(14, 10.5), sharex=True, sharey=True)
    for ax, (tag, t) in zip(axes.flat, picks):
        for key, col, lab in ((("old", "guided"), C["blue"], "old guided"), (("AR", "guided"), C["green"], "AR guided")):
            ax.plot(ds.freq, res[key][2][t], color=col, lw=1.7, label=f"{lab} ({res[key][0][t]:.4f})", zorder=3)
        ax.plot(ds.freq, targets[t], color=INK, lw=1.5, ls="--", label=f"target (lookup {lookup_best[t]:.4f})", zorder=4)
        g = ds.geo[rows_ds[t]]
        ax.set_title(f"{tag}: test #{pos[t]}  elong {el[t]:.2f}  (d {g[1]:.2f}, w {g[2]:.2f} µm)", loc="left", fontsize=9.5)
        ax.legend(loc="lower right", fontsize=7.5)
        ax.set_ylim(0, 1.02)
    for ax in axes[-1]:
        ax.set_xlabel("frequency (THz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("reflectance (surrogate)")
    fig.suptitle("Elongated test targets: guided design, best / middle / worst rows by the AR model's best-of-5 "
                 "(surrogate predictions, judge ≠ chooser)", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out / "examples.png")


if __name__ == "__main__":
    main()
