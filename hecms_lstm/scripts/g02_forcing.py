"""G02. ERA5-Land forcing for every response unit (sub-basin x elevation zone).

Area-weighted means of the 0.1 deg ERA5-Land cells (weights = unit area inside each cell).
Outputs (work2/forcing): unit_daily.csv (long), dss_feed/*.csv for the HEC-DSS writer, pet_monthly.csv
"""
import numpy as np, pandas as pd, xarray as xr, json, pathlib

UP = pathlib.Path("/mnt/user-data/uploads/nirm2")
G = pathlib.Path("/home/claude/work2/gis"); OUT = pathlib.Path("/home/claude/work2/forcing"); (OUT / "dss_feed").mkdir(parents=True, exist_ok=True)
units = pd.read_csv(G / "units.csv"); topo = json.load(open(G / "topology.json"))
uid = np.load(G / "unit_id.npy")
a, _, x0, _, e, y0 = topo["transform"]
ny, nx = uid.shape
lat = y0 + (np.arange(ny) + 0.5) * e; lon = x0 + (np.arange(nx) + 0.5) * a
ds = xr.open_dataset(UP / "naryn_v2/data/era5land_daily_grid_v2.nc").load()
glat, glon = ds.latitude.values, ds.longitude.values
ilat = np.abs(lat[:, None] - glat[None, :]).argmin(1); ilon = np.abs(lon[:, None] - glon[None, :]).argmin(1)
cellarea = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, nx))
VARS = ["T_mean_C", "T_max_C", "T_min_C", "precip_mm", "snowfall_mm", "snowmelt_mm", "SWE_mm", "runoff_mm", "solar_rad_MJm2", "RH_pct"]
rows = []
for k, u in units.iterrows():
    m = uid == k
    r, c = np.where(m)
    w = pd.DataFrame({"i": ilat[r], "j": ilon[c], "w": cellarea[r, c]}).groupby(["i", "j"]).w.sum().reset_index()
    w["w"] /= w.w.sum()
    d = {v: sum(ds[v].values[:, i, j] * ww for i, j, ww in zip(w.i, w.j, w.w)) for v in VARS}
    f = pd.DataFrame(d, index=pd.DatetimeIndex(ds.time.values)); f["unit"] = u.unit
    rows.append(f)
    print(u.unit, "cells", len(w), "T %.2f P %.0f" % (f.T_mean_C.mean(), f.precip_mm.sum() / 14))
F = pd.concat(rows).rename_axis("date").reset_index()
F = F[F.date <= "2023-12-30"]
F.to_csv(OUT / "unit_daily.csv", index=False)

# potential evapotranspiration (Oudin et al., 2005), monthly climatology per unit, mm/month
phi = np.deg2rad(49.2)
def ra(doy):
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365); dl = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(-np.tan(phi) * np.tan(dl))
    return 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(phi) * np.sin(dl) + np.cos(phi) * np.cos(dl) * np.sin(ws))      # MJ/m2/d
F["pet"] = (ra(F.date.dt.dayofyear.values) / 2.45 * (F.T_mean_C + 5) / 100).clip(lower=0)
pet = F.groupby(["unit", F.date.dt.year, F.date.dt.month]).pet.sum().groupby(level=[0, 2]).mean().unstack()
pet.to_csv(OUT / "pet_monthly.csv")
print("annual PET by unit (mm):", pet.sum(1).round(0).to_dict())

# feed for the DSS writer: daily precipitation and 6-hourly temperature (Tmin, mid, Tmax, mid; daily mean preserved)
for u, g in F.groupby("unit"):
    g = g.sort_values("date")
    g[["date", "precip_mm"]].to_csv(OUT / "dss_feed" / f"P_{u}.csv", index=False, header=False, date_format="%d%b%Y")
    mid = (4 * g.T_mean_C - g.T_min_C - g.T_max_C) / 2
    t6 = np.c_[g.T_min_C, mid, g.T_max_C, mid].ravel()
    pd.DataFrame({"v": t6}).to_csv(OUT / "dss_feed" / f"T_{u}.csv", index=False, header=False, float_format="%.3f")
print("start", F.date.min(), "end", F.date.max(), "n days", F.date.nunique())
