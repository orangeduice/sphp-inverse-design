"""Composite: resonance map of the dataset with the 12 field maps placed around it, each linked to its pillar.

    .venv/Scripts/python.exe figures/fieldmap_composite.py --runs ../runs

Centre: every dataset dip (prominence > 0.1, runs/resonance_map/dips.csv) as dip frequency vs the pillar's extent along
the incident E field (x extent = w cos(angle) + d sin(angle)), the quantity that sets the frequency in all three bands
(runs/fieldmaps/band_geometry.md); colour = reflectance at the dip. Around it: Re(Ez) just above the top face of each
of the 12 field-map pillars (comsol/local/run_fieldmaps.py), phase-aligned, with the pillar outline; band C on top,
band B on the sides, band A at the bottom. Writes runs/fieldmaps/14_fieldmap_composite.png.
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
from matplotlib.patches import ConnectionPatch
from scipy.interpolate import LinearNDInterpolator

sys.path.insert(0, str(Path(__file__).parent))
from fieldmap_report import BAND_LIMITS, load_nodes, outline, rotation_sign  # noqa: E402
from training_report import C, INK, INK2  # noqa: E402

BAND_COL = {"A": C["orange"], "B": C["aqua"], "C": C["magenta"]}
# (row, col) of each inset in a 5 x 6 grid; the map takes rows 1-3, cols 1-4
# (ordered by x extent / frequency so the connector lines do not cross)
SLOTS = {"C1": (0, 1), "C2": (0, 2), "C3": (0, 3), "C4": (0, 4),
         "B1": (1, 0), "B2": (2, 0), "B4": (1, 5), "B3": (2, 5),
         "A2": (4, 1), "A1": (4, 2), "A4": (4, 3), "A3": (4, 4)}


def top_ez(p, base):
    xyz, F = load_nodes(base / f"{p['name']}_nodes.txt")
    s = rotation_sign(xyz, p)
    zt = p["h_pill"] + 0.05
    near = np.abs(xyz[:, 2] - zt) < 0.35
    Ez = F[near, 2]
    Ez = (Ez * np.exp(-1j * np.angle(Ez[np.argmax(np.abs(Ez))]))).real
    gx = np.linspace(xyz[:, 0].min(), xyz[:, 0].max(), 180)
    gy = np.linspace(xyz[:, 1].min(), xyz[:, 1].max(), 180)
    GX, GY = np.meshgrid(gx, gy)
    E = LinearNDInterpolator(xyz[near], Ez)(GX, GY, np.full_like(GX, zt))
    R = float(open(base / f"{p['name']}_dataout.csv").read().strip().splitlines()[-1].split(",")[-1])
    return GX, GY, E / np.nanmax(np.abs(E)), outline(p, s), R


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="../runs")
    a = ap.parse_args()
    runs = Path(a.runs).resolve()
    base = runs / "fieldmaps"
    picks = {r["name"]: r for r in csv.DictReader(open(base / "picks.csv"))}
    for p in picks.values():
        for k in ("h_pill", "d_pill", "w_pill", "d_sep", "w_sep", "angle", "dip_THz", "min_R"):
            p[k] = float(p[k])
        p["x_extent"] = p["w_pill"] * np.cos(p["angle"]) + p["d_pill"] * np.sin(p["angle"])

    dips = list(csv.DictReader(open(runs / "resonance_map/dips.csv")))
    ang = np.array([float(r["angle"]) for r in dips])
    xe = np.array([float(r["w_pill"]) for r in dips]) * np.cos(ang) + np.array([float(r["d_pill"]) for r in dips]) * np.sin(ang)
    f = np.array([float(r["dip_THz"]) for r in dips])
    R = np.array([float(r["min_R"]) for r in dips])

    fig = plt.figure(figsize=(18, 15))
    gs = fig.add_gridspec(5, 6, hspace=0.42, wspace=0.28, height_ratios=[1, 1, 1, 0.12, 1])
    ax = fig.add_subplot(gs[1:4, 1:5])
    keep = (f > 26.2) & (f < 27.95)
    o = np.argsort(-R[keep])
    sc = ax.scatter(xe[keep][o], f[keep][o], c=R[keep][o], s=2.5, cmap="viridis", vmin=0, vmax=0.9, lw=0, rasterized=True)
    for b, (lo, hi) in BAND_LIMITS.items():
        ax.axhspan(lo, hi, color=BAND_COL[b], alpha=0.10, zorder=0)
        ax.text(0.99, (hi - 26.2) / (27.95 - 26.2), f"band {b}", transform=ax.transAxes, ha="right", va="top",
                fontsize=10, color=BAND_COL[b], fontweight="bold")
    for name, p in picks.items():
        ax.scatter(p["x_extent"], p["dip_THz"], s=110, facecolor="none", edgecolor="w", lw=2.6, zorder=5)
        ax.scatter(p["x_extent"], p["dip_THz"], s=110, facecolor="none", edgecolor=BAND_COL[p["band"]], lw=1.6, zorder=6)
        ax.annotate(name, (p["x_extent"], p["dip_THz"]), textcoords="offset points", xytext=(7, 5), fontsize=9,
                    fontweight="bold", color=INK, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.15", fc="w", ec="none", alpha=0.8))
    ax.set_ylim(26.2, 27.95)
    ax.set_xlim(xe[keep].min() - 0.05, xe[keep].max() + 0.05)
    ax.set_xlabel("pillar extent along the incident E field,  w·cos(angle) + d·sin(angle)  (µm)")
    ax.set_ylabel("dip frequency (THz)")
    ax.set_title("Resonance map: every dataset dip (prominence > 0.1), coloured by reflectance at the dip", loc="left")
    cax = ax.inset_axes([0.03, 0.07, 0.25, 0.025])  # lower left of the map is nearly empty
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label("R at dip", fontsize=8.5)
    cax.tick_params(labelsize=8)

    for name, (r, c) in SLOTS.items():
        if name not in picks or not (base / f"{name}_nodes.txt").exists():
            continue
        p = picks[name]
        GX, GY, E, ol, Rs = top_ez(p, base)
        ia = fig.add_subplot(gs[r, c])
        ia.pcolormesh(GX, GY, E, cmap="RdBu_r", vmin=-1, vmax=1, shading="auto", rasterized=True)
        ia.plot(*ol.T, color="k", lw=1)
        ia.set_aspect("equal")
        ia.set_xticks([])
        ia.set_yticks([])
        for sp in ia.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(BAND_COL[p["band"]])
            sp.set_linewidth(2)
        ia.set_title(f"{name}  {p['dip_THz']:.3f} THz  R {Rs:.2f}", fontsize=9, color=INK)
        ia.set_xlabel(f"h {p['h_pill']:.2f}  d {p['d_pill']:.2f}  w {p['w_pill']:.2f} µm", fontsize=7.5, color=INK2)
        ia.annotate("", xy=(0.95, 0.07), xytext=(0.70, 0.07), xycoords="axes fraction",
                    arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
        ia.text(0.68, 0.07, "E", transform=ia.transAxes, ha="right", va="center", fontsize=8, color=INK)
        con = ConnectionPatch(xyA=(0.5, 0.0 if r == 0 else 1.0) if r in (0, 4) else ((1.0 if c == 0 else 0.0), 0.5),
                              coordsA="axes fraction", axesA=ia,
                              xyB=(p["x_extent"], p["dip_THz"]), coordsB="data", axesB=ax,
                              color=BAND_COL[p["band"]], lw=1.0, alpha=0.8, zorder=10)
        fig.add_artist(con)

    fig.suptitle("Where the field maps sit on the resonance map. Insets: Re(Ez) just above the pillar's top face at its "
                 "dip frequency (local COMSOL, phase-aligned, red/blue = opposite sign; arrow = in-plane incident E)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.savefig(base / "14_fieldmap_composite.png", dpi=110, bbox_inches="tight")
    print(base / "14_fieldmap_composite.png")


if __name__ == "__main__":
    main()
