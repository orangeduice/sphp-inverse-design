"""Compare the aspect-ratio model's guided designs with the 2026-11-23 guided designs (figures 8 and 9 layout).

    python figures/ar_compare_report.py --runs ../runs --data ../data/2026_04_15_full_pisa_data.h5

Old: runs/final_eval_2026-11-23/{test_guided, ood_guided_local}   (chosen raw model, COMSOL re-simulated)
New: runs/final_eval_2026-12-01_ar/{test_guided, ood_guided_local} (reparam + reweight model, same designer settings)

Until the new designs are re-simulated (no <ID>_dataout.csv yet), their spectra are surrogate predictions by
surrogate_resmlp_v1, the judge that did not choose the designs. The old designs are scored by that same judge, so
"predicted old vs predicted new" is like-for-like; the old COMSOL curve is drawn for reference. Once
dataout files exist, the new curves switch to COMSOL automatically.

Writes to runs/final_eval_2026-12-01_ar/: comparison.csv, comparison.md, 8b_compare_test.png, 9b_compare_ood.png.
Scoring windows as in final_eval_report.py: whole spectrum (test), centre +/- 0.5 THz (OOD).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from training_report import C, GRID, INK  # noqa: E402
from final_eval_report import F, comsol_spectra, score  # noqa: E402

from sphp_inverse.surrogate import load_surrogate, predict_physical  # noqa: E402


def designs(run_dir):
    rid = run_dir.name[4:]
    return np.loadtxt(run_dir / f"{rid}_suggested_designs_physical.csv", delimiter=",", ndmin=2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="../runs")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    runs = Path(a.runs).resolve()
    old, new = runs / "final_eval_2026-11-23", runs / "final_eval_2026-12-01_ar"
    judge = load_surrogate(runs / "surrogate_resmlp_v1")

    rows, curves = [], {}
    for kind, folder in (("test", "test_guided"), ("ood", "ood_guided_local")):
        for d_new in sorted((new / folder).glob("run_*"), key=lambda d: int(d.name[-3:])):
            idx = int(d_new.name[-3:])
            d_old = next((old / folder).glob(f"run_*{idx:03d}"))
            tgt = np.loadtxt(d_new / f"{d_new.name[4:]}_target_spectra.csv", delimiter=",")[:, 1]
            meta = json.load(open(d_new / f"{d_new.name[4:]}_metadata.json"))
            centre = meta.get("centre_THz", float(F[np.argmin(tgt)]))
            m = np.ones_like(F, bool) if kind == "test" else np.abs(F - centre) <= 0.5 + 1e-4
            label = f"test #{idx}" if kind == "test" else f"FIG3 #{idx} ({centre:.3f} THz)"

            _, old_comsol = comsol_spectra(d_old)
            old_pred = predict_physical(*judge, designs(d_old))
            new_has_comsol = (d_new / f"{d_new.name[4:]}_dataout.csv").exists()
            new_spec = comsol_spectra(d_new)[1] if new_has_comsol else predict_physical(*judge, designs(d_new))
            new_src = "COMSOL" if new_has_comsol else "surrogate"
            for name, spec, src in (("old guided", old_comsol, "COMSOL"), ("old guided", old_pred, "surrogate"),
                                    ("AR guided", new_spec, new_src)):
                rows.append({"set": kind, "target": label, "method": name, "source": src, **score(spec, tgt, m, centre)})
            curves[(kind, idx)] = (tgt, centre, m, old_comsol, new_spec, new_src)

    with open(new / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def get(kind, label, method, src):
        return next(r for r in rows if r["set"] == kind and r["target"] == label and r["method"] == method and r["source"] == src)

    new_src = rows[-1]["source"]
    lines = ["# Guided design: aspect-ratio model vs 2026-11-23 model\n",
             f"Best-of-5 MSE (test: whole spectrum; OOD: centre ± 0.5 THz). AR designs: **{new_src}**. "
             "'surrogate' = surrogate_resmlp_v1 (not the one that chose the designs).\n",
             "| Target | old: COMSOL | old: surrogate | AR: " + new_src + " | old centre err (cm⁻¹, COMSOL) | AR centre err (cm⁻¹) | AR isolated designs |",
             "|---|---|---|---|---|---|---|"]
    for kind in ("test", "ood"):
        labels = list(dict.fromkeys(r["target"] for r in rows if r["set"] == kind))
        for lab in labels:
            oc, op, nw = get(kind, lab, "old guided", "COMSOL"), get(kind, lab, "old guided", "surrogate"), get(kind, lab, "AR guided", new_src)
            lines.append(f"| {lab} | {oc['best_mse']:.4f} | {op['best_mse']:.4f} | {nw['best_mse']:.4f} | "
                         f"{oc['centre_err_cm']:.1f} | {nw['centre_err_cm']:.1f} | {nw['n_isolated_designs']} |")
        mean = lambda meth, src: np.mean([get(kind, lab, meth, src)["best_mse"] for lab in labels])
        lines.append(f"| **mean ({kind})** | {mean('old guided', 'COMSOL'):.4f} | {mean('old guided', 'surrogate'):.4f} | "
                     f"{mean('AR guided', new_src):.4f} | | | |")
    (new / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    for kind, fname in (("test", "8b_compare_test.png"), ("ood", "9b_compare_ood.png")):
        idxs = sorted(k[1] for k in curves if k[0] == kind)
        nrows = int(np.ceil(len(idxs) / 3))
        fig, axes = plt.subplots(nrows, 3, figsize=(14, 3.3 * nrows + 0.6), sharex=True, sharey=True, squeeze=False)
        for ax, idx in zip(axes.flat, idxs):
            tgt, centre, m, oc, ns, src = curves[(kind, idx)]
            for spec, col, lab in ((oc, C["blue"], "old guided, COMSOL"), (ns, C["green"], f"AR guided, {src}")):
                e = ((spec[:, m] - tgt[m]) ** 2).mean(1)
                ax.plot(F, spec[np.argmin(e)], color=col, lw=1.7, label=f"{lab} ({e.min():.4f})", zorder=3)
            ax.plot(F, tgt, color=INK, lw=1.5, ls="--", label="target", zorder=4)
            if kind == "ood":
                ax.axvspan(centre - 0.5, centre + 0.5, color=GRID, alpha=0.8, zorder=0)
                ax.set_title(f"Gaussian dip FIG3 #{idx} ({centre:.3f} THz)", loc="left", fontsize=10)
            else:
                ax.set_title(f"Test spectrum #{idx}", loc="left", fontsize=10)
            ax.legend(loc="lower right", fontsize=7.5)
            ax.set_ylim(0, 1.02)
        for ax in axes[-1]:
            ax.set_xlabel("frequency (THz)")
        for ax in axes[:, 0]:
            ax.set_ylabel("reflectance")
        what = "test spectra (MSE over the whole spectrum)" if kind == "test" else "Gaussian dips (MSE within ± 0.5 THz, shaded)"
        note = "" if src == "COMSOL" else " — AR curves are surrogate predictions until re-simulated"
        fig.suptitle(f"Guided design, old model vs aspect-ratio model, {what}{note}", x=0.01, ha="left", fontsize=11, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(new / fname)
        plt.close(fig)


if __name__ == "__main__":
    main()
