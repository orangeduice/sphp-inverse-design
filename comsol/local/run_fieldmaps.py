"""Field maps at the dip frequency for pillars from the three main dip bands (Ellis et al. 2016-style mode identification).

    .venv/Scripts/python.exe comsol/local/run_fieldmaps.py --runs ../runs [--pick-only | --build-only]

Bands (from runs/resonance_map/dips.csv): A 26.600-26.850, B 26.925-27.450, C 27.525-27.675 THz. Per band, the pillars
are split into quartiles of pillar size sqrt(d*w) and the sample with the deepest dip in the band is taken from each
quartile (4 per band). Each pillar is solved with the local runner (LocalResim.class) at its dataset dip frequency only,
with the E/H node export. Outputs go to runs/fieldmaps/: picks.csv and, per pillar, <band><k>_dataout.csv and
<band><k>_nodes.txt. Pillars whose outputs already exist are skipped.

The runner is built first (build()): COMSOL's security preferences block reading the home folder from Java, so the
COMSOL user file folder (WORK) is written into a copy of LocalResim.java in build/ (git-ignored) and compiled there.
"""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COMSOL = Path(r"C:\Program Files\COMSOL\COMSOL64\Multiphysics\bin\win64\comsolbatch.exe")
WORK = Path.home() / ".comsol/v64/applications/files/user/minas"   # the only place COMSOL's 'limited' file access allows
MPH = "2026_03_02_micropillar_resim_v64.mph"
BUILD = HERE / "build"
BANDS = {"A": (26.600, 26.850), "B": (26.925, 27.450), "C": (27.525, 27.675)}
GEO = ("h_pill", "d_pill", "w_pill", "d_sep", "w_sep", "angle")


def build():
    """Compile LocalResim.java into build/ with @WORK@ replaced by WORK; rebuilt when the source is newer."""
    src, cls = HERE / "LocalResim.java", BUILD / "LocalResim.class"
    if cls.exists() and cls.stat().st_mtime >= src.stat().st_mtime:
        return cls
    BUILD.mkdir(exist_ok=True)
    (BUILD / "LocalResim.java").write_text(src.read_text(encoding="utf-8").replace("@WORK@", WORK.as_posix()),
                                           encoding="utf-8")
    cls.unlink(missing_ok=True)
    r = subprocess.run([str(COMSOL.with_name("comsolcompile.exe")), "LocalResim.java"], cwd=BUILD,
                       capture_output=True, text=True)
    if not cls.exists():
        raise RuntimeError(f"comsolcompile failed:\n{r.stdout}\n{r.stderr}")
    print(f"built {cls}", flush=True)
    return cls


def pick(dips_csv):
    rows = list(csv.DictReader(open(dips_csv)))
    out = []
    for band, (lo, hi) in BANDS.items():
        rb = [r for r in rows if lo - 1e-6 <= float(r["dip_THz"]) <= hi + 1e-6]
        size = np.array([np.sqrt(float(r["d_pill"]) * float(r["w_pill"])) for r in rb])
        q = np.quantile(size, [0, 0.25, 0.5, 0.75, 1.0])
        for k in range(4):
            sel = [r for r, s in zip(rb, size) if q[k] <= s <= q[k + 1]]
            best = min(sel, key=lambda r: float(r["min_R"]))
            others = sorted(float(r["dip_THz"]) for r in rows if r["sample"] == best["sample"])
            out.append({"name": f"{band}{k + 1}", "band": band, **{g: float(best[g]) for g in GEO},
                        "size_um": float(np.sqrt(float(best["d_pill"]) * float(best["w_pill"]))),
                        "sample": int(best["sample"]), "dip_THz": float(best["dip_THz"]), "min_R": float(best["min_R"]),
                        "isolated": int(best["isolated"]), "all_dips_THz": " ".join(f"{x:.3f}" for x in others)})
    return out


def run_one(p, out_dir):
    name = p["name"]
    if (out_dir / f"{name}_nodes.txt").exists():
        print(f"{name}: exists, skipped", flush=True)
        return
    params = WORK / f"{name}_params.csv"
    params.write_text(", ".join(GEO) + "\num, um, um, um, um, rad\n" + ",".join(f"{p[g]:.6e}" for g in GEO) + "\n")
    w = WORK.as_posix()
    (WORK / "LocalResim.properties").write_text(
        f"MPH={w}/{MPH}\nPARAMS={w}/{name}_params.csv\nOUT={w}/{name}_dataout.csv\nNODES={w}/{name}_nodes.txt\n"
        f"FREQS={p['dip_THz']:.3f}\n")
    t0 = time.time()
    log = out_dir / f"{name}_comsol.log"
    with open(log, "w") as f:
        rc = subprocess.run([str(COMSOL), "-nosplash", "-autosave", "off", "-inputfile", "LocalResim.class"],
                            cwd=BUILD, stdout=f, stderr=subprocess.STDOUT).returncode
    for suffix in ("_dataout.csv", "_nodes.txt"):
        src = WORK / f"{name}{suffix}"
        if src.exists():
            shutil.move(str(src), out_dir / src.name)
    (BUILD / "LocalResim_m.mph").unlink(missing_ok=True)
    ok = (out_dir / f"{name}_nodes.txt").exists()  # comsolbatch exits 0 even when the class fails (e.g. licence error)
    print(f"{name}: {p['dip_THz']:.3f} THz, rc {rc}, {'ok' if ok else 'FAILED, see ' + log.name}, "
          f"{time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="../runs")
    ap.add_argument("--pick-only", action="store_true")
    ap.add_argument("--build-only", action="store_true", help="only compile the runner into build/")
    a = ap.parse_args()
    if a.build_only:
        build()
        return
    out_dir = Path(a.runs).resolve() / "fieldmaps"
    out_dir.mkdir(exist_ok=True)
    picks = pick(Path(a.runs) / "resonance_map/dips.csv")
    with open(out_dir / "picks.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(picks[0]))
        wr.writeheader()
        wr.writerows(picks)
    for p in picks:
        print(f"{p['name']}  sample {p['sample']:5d}  size {p['size_um']:.2f}  h {p['h_pill']:.2f}  d {p['d_pill']:.2f} "
              f"w {p['w_pill']:.2f}  dip {p['dip_THz']:.3f} R {p['min_R']:.2f} iso {p['isolated']}  dips: {p['all_dips_THz']}")
    if a.pick_only:
        return
    shutil.copy(HERE.parent / MPH, WORK / MPH) if not (WORK / MPH).exists() else None
    build()
    for p in picks:
        run_one(p, out_dir)


if __name__ == "__main__":
    main()
