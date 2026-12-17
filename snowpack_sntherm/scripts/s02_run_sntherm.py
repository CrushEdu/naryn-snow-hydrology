"""Step 2. Run SNTHERM89.rev4 for every snow season (1 Sep - 31 Aug) and elevation zone.

usage: s02_run_sntherm.py <tag> [dT] [pfac] [albedo]
  tag    : experiment name (output folder work/runs/<tag>)
  dT     : additive air-temperature perturbation (K)       default 0
  pfac   : multiplicative precipitation perturbation       default 1
  albedo : snow albedo; >1 = grain-size dependent scheme   default 2
"""
import numpy as np, pandas as pd, pathlib, subprocess, sys, shutil, os, time
from concurrent.futures import ThreadPoolExecutor

W = pathlib.Path("/home/claude/work")
EXE = W / "build/sntherm_x"
tag = sys.argv[1]
dT = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
pfac = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
ALB = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
RUN = W / "runs" / tag; RUN.mkdir(parents=True, exist_ok=True)
LAT, LON = 49.2, 84.9
SIGMA = 5.670374e-8
magnus = lambda x: 6.112 * np.exp(17.62 * x / (243.12 + x))


def perturb(h):
    """Delta-change scenario: warmer air at constant relative humidity; longwave scaled with
    the clear-sky emission of the warmer air; rain/snow split re-diagnosed from the new temperature."""
    h = h.copy()
    if dT != 0:
        T0 = h["T"].copy()
        h["T"] = T0 + dT
        h["lw"] = h.lw * ((T0 + dT) / T0) ** 4
        # snowfall fraction: shift using a linear ramp between 0 and 2 degC on the perturbed temperature
        fr0 = (h.sf / h.tp.where(h.tp > 0)).fillna(0).clip(0, 1)
        ramp = lambda t: np.clip((275.15 - t) / 2.0, 0, 1)
        fr = np.clip(fr0 - (ramp(T0) - ramp(T0 + dT)), 0, 1)
        h["sf"] = h.tp * fr
    if pfac != 1:
        h["tp"] *= pfac; h["sf"] *= pfac
    return h


def write_inputs(d, h, bp, tsoil_deep):
    # --- met file (cloud branch format; reflected solar 9999 -> albedo from model)
    yy = h.index.year % 100; jd = h.index.dayofyear; hr = h.index.hour
    ipt = np.where(h.sf.values >= 0.5 * h.tp.values, 2, 1)
    prcp = h.tp.values.copy()
    prcp[0] = 0.0                              # SNTHERM forbids precipitation in the first step
    with open(d / "met.in", "w") as f:
        for i in range(len(h)):
            f.write(f"{yy[i]:2d} {jd[i]:3d} {hr[i]:2d}  0 {h['T'].values[i]:8.3f} {h.RH.values[i]:7.2f} {h.W.values[i]:6.2f} "
                    f"{h.sw.values[i]:8.2f} 9999.0 {h.lw.values[i]:8.2f} {prcp[i]:.6e} {ipt[i]:d} 1.0e-4 "
                    f"{h.cloud.values[i]:.2f} 3 0.0 0 0.0 0\n")
    # --- layer file: no initial snow, 1.5 m of soil (9 nodes)
    dz = [0.40, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.03, 0.02]          # bottom -> top
    tsurf = float(h["T"].iloc[:72].mean())
    zc = np.cumsum(dz[::-1])[::-1]
    with open(d / "layer.in", "w") as f:
        f.write(f"2,24,0,{bp:.1f},0,0,1,0,400.,0,0,3600.,0,{ALB:.2f},0.04,999.,100.,2,2,0.9d6\n")
        f.write("2.0,10.0,2.0\n")
        f.write("9,3,0.40,.001,999,1.0,1.,1.00,1.00,0.98\n")
        f.write("0,1,0.0,0.002,999,1.0,1.0,0.00,2.00,1.0\n")
        f.write("2,5.,1.,900.,900.,.01,.05\n")
        f.write(f"{LAT},{-LON},0.0,0.0,0\n")
        for i, z in enumerate(dz):
            frac = zc[i] / zc[0]
            t = tsurf + (tsoil_deep - tsurf) * frac
            f.write(f"{max(t, 273.6):10.2f} {z:10.4f} {250.0:10.1f} {0.001:10.4f}\n")
    with open(d / "FILENAME", "w") as f:
        f.write("'layer.in'\n'met.in'\n'none'\n'/dev/null'\n'/dev/null'\n'/dev/null'\n'/dev/null'\n'/dev/null'\n")


def run_one(job):
    zn, season, h, bp, tdeep = job
    d = RUN / f"{zn}_{season}"; d.mkdir(exist_ok=True)
    write_inputs(d, h, bp, tdeep)
    t0 = time.time()
    try:
        p = subprocess.run([str(EXE)], cwd=d, capture_output=True, text=True, timeout=3600)
        msg = (p.stdout + p.stderr).strip().splitlines()[-1][:80]
    except subprocess.TimeoutExpired:
        msg = "TIMEOUT"
    n = sum(1 for _ in open(d / "hourly.out")) if (d / "hourly.out").exists() else 0
    os.remove(d / "met.in")
    return zn, season, len(h), n, round(time.time() - t0, 1), msg


jobs = []
for zn in ["zone1", "zone2", "zone3"]:
    h = perturb(pd.read_pickle(W / f"forcing/hourly_{zn}.pkl"))
    tdeep = float(h["T"].mean()) + 2.0
    for y in range(2010, 2023):
        s = h.loc[f"{y}-09-01 00:00":f"{y+1}-08-31 23:00"]
        jobs.append((zn, y + 1, s, float(s.P.mean()), max(tdeep, 274.5)))
only = os.environ.get("ONLY")
if only:
    jobs = [j for j in jobs if f"{j[0]}_{j[1]}" in only.split(",")]
with ThreadPoolExecutor(2) as ex:
    res = list(ex.map(run_one, jobs))
log = pd.DataFrame(res, columns=["zone", "season", "n_in", "n_out", "sec", "msg"])
log.to_csv(RUN / "runlog.csv", index=False)
print(log.to_string())
