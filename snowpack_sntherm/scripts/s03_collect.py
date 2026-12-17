"""Step 3. Collect SNTHERM hourly output into daily series per zone and experiment.

Output: work/daily/sntherm_<tag>.csv with columns
  date, zone, depth_m, swe_mm, rho, liq_mm, outflow_mm, ts_C, qsw, qlw, qh, qe
"""
import numpy as np, pandas as pd, pathlib, sys

W = pathlib.Path("/home/claude/work")
OUT = W / "daily"; OUT.mkdir(exist_ok=True)
cols = ["yy", "jd", "hr", "depth", "swe", "liq", "out", "ts", "ta", "qsw", "qlw", "qh", "qe", "nn"]

for tag in sys.argv[1:]:
    rows = []
    for zn in ["zone1", "zone2", "zone3"]:
        for y in range(2011, 2024):
            f = W / "runs" / tag / f"{zn}_{y}" / "hourly.out"
            d = pd.read_csv(f, sep=r"\s+", names=cols)
            t = pd.date_range(f"{y-1}-09-01 00:00", periods=len(d), freq="1h")
            d.index = t
            snow = d.nn > 0
            d["out_snow"] = d.out.where(snow | snow.shift(1, fill_value=False), 0.0).clip(lower=0)
            for c in ["qsw", "qlw", "qh", "qe"]:
                d[c] = d[c].where(snow)
            d["ts"] = d.ts.where(snow) - 273.15
            g = d.resample("1D").agg({"depth": "mean", "swe": "mean", "liq": "mean", "out_snow": "sum", "ts": "mean",
                                      "qsw": "mean", "qlw": "mean", "qh": "mean", "qe": "mean"})
            g["zone"] = zn; g["season"] = y
            rows.append(g)
    a = pd.concat(rows).rename_axis("date").reset_index()
    a = a.rename(columns={"depth": "depth_m", "swe": "swe_mm", "liq": "liq_mm", "out_snow": "outflow_mm", "ts": "ts_C"})
    a["rho"] = (a.swe_mm / a.depth_m.where(a.depth_m > 0.02)).clip(upper=917)
    a.to_csv(OUT / f"sntherm_{tag}.csv", index=False)
    s = a.groupby(["zone", "season"]).agg(peak=("swe_mm", "max"), dmax=("depth_m", "max"), out=("outflow_mm", "sum"))
    print(tag); print(s.groupby("zone").mean().round(1).to_string())
