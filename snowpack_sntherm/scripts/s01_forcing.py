"""Step 1. Hourly SNTHERM forcing for three elevation zones from ERA5-Land.

6-hourly ERA5-Land point series (raw, accumulated since 00 UTC) are de-accumulated,
rescaled to the area-weighted zone means of the corrected daily data set (v2) and
disaggregated to hourly resolution.
Output: work/forcing/hourly_<zone>.parquet (UTC).
"""
import numpy as np, pandas as pd, pathlib, sys

UP = pathlib.Path("/mnt/user-data/uploads/nirm2")
OUT = pathlib.Path("/home/claude/work/forcing"); OUT.mkdir(parents=True, exist_ok=True)
LAT = 49.2; LON = 84.9

raw = pd.read_csv(UP / "naryn_dataset/naryn_raw_6hourly.csv", parse_dates=["time"])
raw["zone"] = raw.zone.str.extract(r"(zone\d)")[0]
zd = pd.read_csv(UP / "naryn_v2/data/era5land_zones_daily_v2.csv", parse_dates=["date"])
ACC = ["tp", "sf", "ssrd", "strd", "smlt", "ro"]
magnus = lambda x: 6.112 * np.exp(17.62 * x / (243.12 + x))


def cosz(t):
    doy = t.dayofyear.values; hr = t.hour.values + t.minute.values / 60
    g = 2 * np.pi * (doy - 1) / 365.0
    dec = 0.006918 - 0.399912*np.cos(g) + 0.070257*np.sin(g) - 0.006758*np.cos(2*g) + 0.000907*np.sin(2*g)
    eot = 229.18 * (0.000075 + 0.001868*np.cos(g) - 0.032077*np.sin(g) - 0.014615*np.cos(2*g) - 0.040849*np.sin(2*g))
    ha = np.deg2rad(15 * (hr + LON / 15 + eot / 60 - 12))
    la = np.deg2rad(LAT)
    return np.sin(la)*np.sin(dec) + np.cos(la)*np.cos(dec)*np.cos(ha)


summary = []
for zn in ["zone1", "zone2", "zone3"]:
    r = raw[raw.zone == zn].set_index("time").sort_index()
    assert (np.diff(r.index.values) == np.timedelta64(6, "h")).all()
    # --- de-accumulate: value at hh = sum since 00 UTC; value at 00 = full previous day
    inc = pd.DataFrame(index=r.index)
    for v in ACC:
        x = r[v].values.astype(float); d = np.empty_like(x)
        h = r.index.hour.values
        prev = np.r_[np.nan, x[:-1]]
        d = np.where(h == 6, x, x - prev)
        d[0] = np.nan
        inc[v] = np.clip(d, 0, None)
    # day D owns the 6-h slots ending 06,12,18 of D and 00 of D+1
    inc["day"] = (inc.index - pd.Timedelta(hours=1)).normalize()
    r["day"] = r.index.normalize()
    z = zd[zd.zone == zn].set_index("date")
    # --- scale fluxes to zone daily totals
    psum = inc.groupby("day")[["tp", "sf", "ssrd", "strd"]].transform("sum")
    tgt = {"tp": z.precip_mm / 1000, "sf": z.snowfall_mm / 1000, "ssrd": z.solar_rad_MJm2 * 1e6, "strd": z.thermal_rad_MJm2 * 1e6}
    for v in ["tp", "sf", "ssrd", "strd"]:
        t = inc.day.map(tgt[v]).values
        f = np.where(psum[v].values > 0, t / np.where(psum[v].values > 0, psum[v].values, 1), np.nan)
        scaled = inc[v].values * f
        scaled = np.where(np.isnan(f), t / 4.0, scaled)       # point dry, zone wet -> uniform
        inc[v] = scaled
    inc["sf"] = np.minimum(inc.sf, inc.tp)
    # --- instantaneous variables: additive daily offset to the zone mean
    pm = r.groupby("day")[["t2m", "d2m", "sp"]].transform("mean")
    r["T"] = r.t2m - pm.t2m + r.day.map(z.T_mean_C + 273.15)
    r["Td"] = r.d2m - pm.d2m + r.day.map(z.Td_C + 273.15)
    r["Td"] = np.minimum(r.Td, r["T"])
    r["P"] = r.sp / 100 - pm.sp / 100 + r.day.map(z.pressure_hPa)
    w = np.hypot(r.u10, r.v10)
    r["W"] = w * (r.day.map(z.wind_speed_ms) / w.groupby(r.day).transform("mean")).clip(0.2, 5)
    # --- hourly
    hi = pd.date_range(r.index[0], r.index[-1], freq="1h")
    h = pd.DataFrame(index=hi)
    for v in ["T", "Td", "P", "W"]:
        h[v] = r[v].reindex(hi).interpolate("time")
    h["RH"] = (100 * magnus(h.Td - 273.15) / magnus(h["T"] - 273.15)).clip(5, 100)
    slot = hi.ceil("6h")                                   # slot end time owning each hour
    for v in ["tp", "sf", "strd"]:
        h[v] = pd.Series(slot.map(inc[v]).values / 6.0, index=hi)   # m (or J/m2) per hour
    cz = np.clip(cosz(hi), 0, None)
    czs = pd.Series(cz, index=hi).groupby(slot).transform("sum")
    e = slot.map(inc["ssrd"]).values
    h["sw"] = np.where(czs > 0, e * cz / np.where(czs > 0, czs, 1), e / 6.0) / 3600.0   # W/m2
    h["lw"] = h.strd / 3600.0
    # clear-sky index -> crude cloud fraction (only used for the direct/diffuse split and albedo band weights)
    toa = 1361 * cz
    dsum = pd.Series(h.sw.values, index=hi).groupby(hi.normalize()).transform("sum")
    tsum = pd.Series(toa, index=hi).groupby(hi.normalize()).transform("sum")
    kt = (dsum / tsum.where(tsum > 0)).fillna(0.5).clip(0, 0.8)
    h["cloud"] = (1 - (kt - 0.2) / 0.55).clip(0, 1).values
    h = h.iloc[1:].dropna(subset=["tp"])
    h.to_parquet(OUT / f"hourly_{zn}.parquet")
    # --- checks against zone daily data
    d = h.resample("1D").agg({"T": "mean", "tp": "sum", "sf": "sum", "sw": "sum", "lw": "mean", "RH": "mean", "W": "mean"})
    chk = d.join(z[["T_mean_C", "precip_mm", "snowfall_mm", "solar_rad_MJm2"]]).loc["2010-01-02":"2023-12-29"]
    summary.append(dict(zone=zn, T_h=chk["T"].mean() - 273.15, T_zone=chk.T_mean_C.mean(),
                        P_h=chk.tp.sum() * 1000 / 14, P_zone=chk.precip_mm.sum() / 14,
                        SF_h=chk.sf.sum() * 1000 / 14, SF_zone=chk.snowfall_mm.sum() / 14,
                        SW_h=chk.sw.mean() * 3600 / 1e6, SW_zone=chk.solar_rad_MJm2.mean(),
                        LW=chk.lw.mean(), RH=chk.RH.mean(), W=chk.W.mean(), swmax=h.sw.max()))
print(pd.DataFrame(summary).round(2).T.to_string())
