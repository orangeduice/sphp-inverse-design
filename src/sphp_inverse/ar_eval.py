"""Score trained cVAEs per in-plane elongation band (the aspect-ratio study, LOG.md 2026-12-01).

    python -m sphp_inverse.ar_eval --data <h5> --judge <surrogate dir> [--judge2 <dir>] --runs <run dir> ... --out <csv>

Uses ALL validation-split rows (2793), so the sparse high-elongation bands still have enough targets.
For each target spectrum, 5 designs are sampled (z ~ N(0, I), same draws for every model) and judged by a forward
surrogate trained on the train split. Per band of the target geometry's elongation max(d/w, w/d):
  best_mse / mean_mse  best-of-5 and mean-of-5 spectrum MSE (surrogate prediction vs target)
  dip_err              |deepest-dip frequency of the best design - target's|, THz
  valid                fraction of designs in bounds, aspect <= 2 and gap >= 0.5 um
  ar_err_zmu           |log(d/w)| reconstruction error with z = encoder mean (does the model keep the aspect ratio?)
The selection.py metrics (300 val rows + 12 OOD-validation dips) are added per run for the overall comparison.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import geometry
from .data import load_dataset, reference_split
from .geo_param import elongation
from .inference import load_model
from .selection import evaluate_model
from .surrogate import load_surrogate, predict_physical

BANDS = [(1.0, 1.25), (1.25, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 4.1)]
N = 5


@torch.no_grad()
def score_run(run_dir, ds, split, judges, seed=0, batch=512):
    model, scaler = load_model(run_dir)
    model = model.float().eval()
    rows = split.val
    R, geo = ds.R[rows], ds.geo[rows]
    eps = np.random.default_rng(seed).standard_normal((len(rows), N, model.cfg.latent_dim)).astype(np.float32)
    designs, recon = [], []
    for i in range(0, len(rows), batch):
        y = torch.as_tensor(R[i:i + batch])
        z = torch.as_tensor(eps[i:i + batch]).reshape(-1, model.cfg.latent_dim)
        designs.append(model.decoder(z, y.repeat_interleave(N, 0)).numpy())
        mu, _ = model.encoder(torch.as_tensor(scaler.transform(geo[i:i + batch]).astype(np.float32)), y)
        recon.append(model.decoder(mu, y).numpy())
    phys = scaler.inverse_transform(np.concatenate(designs))
    rec = scaler.inverse_transform(np.concatenate(recon))
    ar_err = np.abs(np.log(rec[:, 1] / rec[:, 2]) - np.log(geo[:, 1] / geo[:, 2]))
    flags = geometry.check(phys)
    valid = (flags["in_bounds"] & flags["aspect_ok"] & flags["gap_ok"]).reshape(len(rows), N)

    out = {}
    for jname, (surr, m, s) in judges.items():
        pred = predict_physical(surr, m, s, phys).reshape(len(rows), N, -1)
        mse = ((pred - R[:, None]) ** 2).mean(-1)
        best = mse.argmin(1)
        dip_pred = ds.freq[pred[np.arange(len(rows)), best].argmin(-1)]
        dip_err = np.abs(dip_pred - ds.freq[R.argmin(-1)])
        out[jname] = dict(best=mse.min(1), mean=mse.mean(1), dip=dip_err)
    return out, valid.mean(1), ar_err, elongation(geo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--judge", required=True, help="surrogate run dir (primary judge)")
    ap.add_argument("--judge2", default=None, help="second surrogate, to check the ranking is not judge-specific")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = load_dataset(a.data)
    split = reference_split(len(ds.geo))
    judges = {"j1": load_surrogate(a.judge)}
    if a.judge2:
        judges["j2"] = load_surrogate(a.judge2)
    records = []
    for r in a.runs:
        sc, valid, ar_err, el = score_run(r, ds, split, judges)
        sel = evaluate_model(r, judges["j1"], ds, split)
        for band in [(1.0, 99.0)] + BANDS:
            m = (el >= band[0]) & (el < band[1])
            rec = {"run": Path(r).name, "band": "all" if band[1] == 99.0 else f"{band[0]}-{band[1]}", "n": int(m.sum()),
                   "valid": float(valid[m].mean()), "ar_err_zmu": float(ar_err[m].mean())}
            for j, v in sc.items():
                rec[f"{j}_best_mse"] = float(v["best"][m].mean())
                rec[f"{j}_mean_mse"] = float(v["mean"][m].mean())
                rec[f"{j}_dip_err"] = float(v["dip"][m].mean())
            if band[1] == 99.0:
                rec.update({k: sel[k] for k in ("val_normal_best_mse", "ood_val_normal_best_mse",
                                                 "ood_val_aggregate_best_mse", "test_recon_zmu")})
            records.append(rec)
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
    keys = list(dict.fromkeys(k for rec in records for k in rec))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    main()
