"""Field maps at the dip frequency for the pillars of comsol/local/run_fieldmaps.py (mode identification after
Ellis et al., Sci. Rep. 6, 32959 (2016)).

    .venv/Scripts/python.exe figures/fieldmap_report.py --runs ../runs

Reads runs/fieldmaps/{picks.csv, <name>_nodes.txt, <name>_dataout.csv}. The node export is E and H (complex) at the
mesh vertices; the unit cell is: substrate z < 0, pillar 0 < z < h (w along x, d along y, rotated by `angle` about z),
air above, PMLs at the top and bottom. Fields are linearly interpolated from the vertices onto slices, so they are
qualitative (vertex density is ~0.1-0.2 um).

Per band (A 26.6-26.85, B 26.93-27.45, C 27.53-27.68 THz) one figure, a row per pillar:
  |E| on the vertical slice along the pillar's long axis, |E| on the vertical slice across it,
  |E| in the plane z = h/2 (mid-height), and Re(Ez) just above the top face (z = h + 0.05 um), phase-aligned.
Writes runs/fieldmaps/12_fieldmaps_<band>.png, mode_metrics.csv (node-averaged field fractions, biased by mesh
density but comparable between pillars) and band_geometry.md: for every dataset dip in each band (runs/resonance_map/
dips.csv), the correlation of dip frequency with each geometry quantity and the medians for all vs deep (R < 0.3) dips.
x is the in-plane direction of the incident E field (p-polarised, 15 deg in the x-z plane); x/y extent are the
rotated pillar's projections, x/y gap = w_sep/d_sep.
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
from matplotlib.colors import LogNorm
from scipy.interpolate import LinearNDInterpolator

sys.path.insert(0, str(Path(__file__).parent))
from training_report import INK  # noqa: E402

BANDS = {"A": "26.60–26.85 THz", "B": "26.93–27.45 THz", "C": "27.53–27.68 THz"}
BAND_LIMITS = {"A": (26.600, 26.850), "B": (26.925, 27.450), "C": (27.525, 27.675)}


def band_geometry(dips_csv, out):
    r = list(csv.DictReader(open(dips_csv)))
    A = {k: np.array([float(x[k]) for x in r]) for k in ("h_pill", "d_pill", "w_pill", "d_sep", "w_sep", "angle", "dip_THz", "min_R")}
    a = A["angle"]
    q = {"h": A["h_pill"], "d": A["d_pill"], "w": A["w_pill"], "angle": a,
         "x extent": A["w_pill"] * np.cos(a) + A["d_pill"] * np.sin(a), "y extent": A["w_pill"] * np.sin(a) + A["d_pill"] * np.cos(a),
         "x gap": A["w_sep"], "y gap": A["d_sep"], "h/√(dw)": A["h_pill"] / np.sqrt(A["d_pill"] * A["w_pill"])}
    lines = ["# Which geometry sets each dip band (all dataset dips, prominence > 0.1)", "",
             "corr = Pearson correlation with the dip frequency inside the band; medians in µm (angle in rad).",
             "x is the in-plane direction of the incident E field."]
    for b, (lo, hi) in BAND_LIMITS.items():
        m = (A["dip_THz"] >= lo - 1e-6) & (A["dip_THz"] <= hi + 1e-6)
        deep = m & (A["min_R"] < 0.3)
        lines += ["", f"## Band {b} ({BANDS[b]}): {m.sum()} dips, {deep.sum()} with R < 0.3", "",
                  "| quantity | corr | median, all dips | median, R < 0.3 | median, whole dataset |", "|---|---|---|---|---|"]
        for k, v in q.items():
            lines.append(f"| {k} | {np.corrcoef(v[m], A['dip_THz'][m])[0, 1]:+.2f} | {np.median(v[m]):.2f} | "
                         f"{np.median(v[deep]):.2f} | {np.median(v):.2f} |")
    (out / "band_geometry.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_nodes(path):
    xyz, F = [], []
    for line in open(path, encoding="utf-8", errors="replace"):
        if line.startswith("%"):
            continue
        p = line.split()
        xyz.append([float(v) for v in p[:3]])
        F.append([complex(v.replace("i", "j")) for v in p[10:16]])
    return np.array(xyz), np.array(F)  # F: Ex Ey Ez Hx Hy Hz


def outline(p, ang_sign=1):
    a = ang_sign * p["angle"]
    hw, hd = p["w_pill"] / 2, p["d_pill"] / 2
    c = np.array([[-hw, -hd], [hw, -hd], [hw, hd], [-hw, hd], [-hw, -hd]])
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return c @ R.T


def rotation_sign(xyz, p):
    """Which sense of rotation puts mesh vertices on the pillar's top-face corners."""
    top = xyz[np.abs(xyz[:, 2] - p["h_pill"]) < 1e-6][:, :2]
    err = [np.mean([np.min(np.hypot(*(top - c).T)) for c in outline(p, s)[:4]]) for s in (1, -1)]
    return 1 if err[0] <= err[1] else -1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="../runs")
    a = ap.parse_args()
    base = Path(a.runs).resolve() / "fieldmaps"
    picks = list(csv.DictReader(open(base / "picks.csv")))
    for p in picks:
        for k in ("h_pill", "d_pill", "w_pill", "d_sep", "w_sep", "angle", "dip_THz", "min_R", "size_um"):
            p[k] = float(p[k])
    metrics = []
    for band, label in BANDS.items():
        rows = [p for p in picks if p["band"] == band and (base / f"{p['name']}_nodes.txt").exists()]
        if not rows:
            continue
        fig, axes = plt.subplots(len(rows), 4, figsize=(17, 3.6 * len(rows)), squeeze=False)
        for r, p in enumerate(rows):
            xyz, F = load_nodes(base / f"{p['name']}_nodes.txt")
            R_sim = float(open(base / f"{p['name']}_dataout.csv").read().strip().splitlines()[-1].split(",")[-1])
            s = rotation_sign(xyz, p)
            ang = s * p["angle"]
            Emag = np.sqrt((np.abs(F[:, :3]) ** 2).sum(1))
            h = p["h_pill"]
            # pillar-frame coordinates: u along w (long axis if w > d), v along d
            u = xyz[:, 0] * np.cos(ang) + xyz[:, 1] * np.sin(ang)
            v = -xyz[:, 0] * np.sin(ang) + xyz[:, 1] * np.cos(ang)
            long_is_u = p["w_pill"] >= p["d_pill"]
            L, S = (p["w_pill"], p["d_pill"]) if long_is_u else (p["d_pill"], p["w_pill"])
            zlim = (-0.6, h + 0.6)
            sel = (xyz[:, 2] > zlim[0] - 0.3) & (xyz[:, 2] < zlim[1] + 0.3)
            interp_E = LinearNDInterpolator(np.c_[u, v, xyz[:, 2]][sel], Emag[sel])
            vmax = np.nanpercentile(Emag[sel], 99.5)
            norm = LogNorm(vmin=vmax / 100, vmax=vmax)

            # 1-2: vertical slices through the centre, along and across the long axis
            for col, (along, half, other_half) in enumerate(((True, L / 2, S / 2), (False, S / 2, L / 2))):
                ax = axes[r, col]
                t = np.linspace(-half - 0.6, half + 0.6, 220)
                z = np.linspace(*zlim, 160)
                T, Z = np.meshgrid(t, z)
                uu, vv = (T, 0 * T) if along == long_is_u else (0 * T, T)
                E = interp_E(uu, vv, Z)
                ax.pcolormesh(T, Z, np.clip(E, norm.vmin, None), norm=norm, cmap="magma", shading="auto")
                ax.plot([-half, -half, half, half], [0, h, h, 0], color="w", lw=1)
                ax.axhline(0, color="w", lw=0.6, ls="--")
                ax.set_aspect("equal")
                ax.set_title(f"|E|, vertical slice {'along' if col == 0 else 'across'} the pillar", loc="left", fontsize=9)
                ax.set_xlabel("in-plane position (µm)")
                ax.set_ylabel("z (µm)")

            # 3: |E| at mid-height; 4: Re(Ez) just above the top face
            gx = np.linspace(xyz[:, 0].min(), xyz[:, 0].max(), 200)
            gy = np.linspace(xyz[:, 1].min(), xyz[:, 1].max(), 120)
            GX, GY = np.meshgrid(gx, gy)
            ol = outline(p, s)
            ax = axes[r, 2]
            E_mid = interp_E(GX * np.cos(ang) + GY * np.sin(ang), -GX * np.sin(ang) + GY * np.cos(ang), np.full_like(GX, h / 2))
            ax.pcolormesh(GX, GY, np.clip(E_mid, norm.vmin, None), norm=norm, cmap="magma", shading="auto")
            ax.plot(*ol.T, color="w", lw=1)
            ax.set_aspect("equal")
            ax.set_title("|E| at mid-height (z = h/2)", loc="left", fontsize=9)
            ax = axes[r, 3]
            zt = h + 0.05
            near = np.abs(xyz[:, 2] - zt) < 0.35
            Ez = F[near, 2]
            phase = np.angle(Ez[np.argmax(np.abs(Ez))])
            iz = LinearNDInterpolator(xyz[near], (Ez * np.exp(-1j * phase)).real)
            EzT = iz(GX, GY, np.full_like(GX, zt))
            m = np.nanmax(np.abs(EzT))
            ax.pcolormesh(GX, GY, EzT, cmap="RdBu_r", vmin=-m, vmax=m, shading="auto")
            ax.plot(*ol.T, color="k", lw=1)
            ax.set_aspect("equal")
            ax.set_title("Re(Ez) just above the top face", loc="left", fontsize=9)
            axes[r, 0].annotate(
                f"{p['name']}: {p['dip_THz']:.3f} THz, R = {R_sim:.3f} (dataset {p['min_R']:.3f})\n"
                f"h {h:.2f}, d {p['d_pill']:.2f}, w {p['w_pill']:.2f} µm, gaps {p['d_sep']:.2f}/{p['w_sep']:.2f} µm\n"
                f"dips: {p['all_dips_THz']}", (0, 1.28), xycoords="axes fraction", fontsize=8.5, va="bottom", color=INK)

            # node-averaged field fractions
            inside = (xyz[:, 2] > 1e-6) & (xyz[:, 2] < h - 1e-6) & (np.abs(u) < p["w_pill"] / 2) & (np.abs(v) < p["d_pill"] / 2)
            sub = (xyz[:, 2] < 0) & (xyz[:, 2] > -0.3)
            e2 = np.abs(F[:, :3]) ** 2
            frac_z = lambda m: float(e2[m, 2].sum() / e2[m].sum()) if m.any() else np.nan
            metrics.append({"name": p["name"], "band": band, "dip_THz": p["dip_THz"], "R_comsol": R_sim,
                            "Ez_fraction_in_pillar": frac_z(inside), "Ez_fraction_substrate_top": frac_z(sub),
                            "E2_pillar_over_substrate_top": float(e2[inside].sum(1).mean() / e2[sub].sum(1).mean()),
                            "rotation_sign": s})
        fig.suptitle(f"Band {band} ({label}): fields at the dip frequency, local COMSOL (log |E|, 2 decades; "
                     "white: pillar outline and substrate surface)", x=0.01, ha="left", fontsize=11, color=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=4.5)
        fig.savefig(base / f"12_fieldmaps_{band}.png", dpi=110)
        plt.close(fig)
    band_geometry(base.parent / "resonance_map" / "dips.csv", base)
    with open(base / "mode_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metrics[0]))
        w.writeheader()
        w.writerows(metrics)
    for m in metrics:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()})


if __name__ == "__main__":
    main()
