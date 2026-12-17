import numpy as np, pandas as pd, pathlib

W = pathlib.Path("/home/claude/work")
UP = pathlib.Path("/mnt/user-data/uploads/nirm2")
ZONES = ["zone1", "zone2", "zone3"]
ELEV = {"zone1": 589.0, "zone2": 1073.0, "zone3": 1935.0}
magnus = lambda x: 6.112 * np.exp(17.62 * x / (243.12 + x))


def nse(o, p):
    o = np.asarray(o, float); p = np.asarray(p, float)
    return 1 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2)


def kge(o, p):
    o = np.asarray(o, float); p = np.asarray(p, float)
    r = np.corrcoef(o, p)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (p.std() / o.std() - 1) ** 2 + (p.mean() / o.mean() - 1) ** 2)


def rmse(o, p):
    return float(np.sqrt(np.mean((np.asarray(o, float) - np.asarray(p, float)) ** 2)))


def pbias(o, p):
    return float(100 * (np.sum(p) - np.sum(o)) / np.sum(o))


def metrics(o, p):
    return dict(NSE=nse(o, p), KGE=kge(o, p), RMSE=rmse(o, p), PBIAS=pbias(o, p))


def perturb(h, dT=0.0, pfac=1.0):
    """Same delta-change perturbation as in s02_run_sntherm.py."""
    h = h.copy()
    if dT != 0:
        T0 = h["T"].copy()
        h["T"] = T0 + dT
        h["lw"] = h.lw * ((T0 + dT) / T0) ** 4
        fr0 = (h.sf / h.tp.where(h.tp > 0)).fillna(0).clip(0, 1)
        ramp = lambda t: np.clip((275.15 - t) / 2.0, 0, 1)
        fr = np.clip(fr0 - (ramp(T0) - ramp(T0 + dT)), 0, 1)
        h["sf"] = h.tp * fr
    if pfac != 1:
        h["tp"] *= pfac; h["sf"] *= pfac
    return h


def daily_met(zn, dT=0.0, pfac=1.0):
    """Daily meteorological predictors derived from the hourly SNTHERM forcing."""
    h = perturb(pd.read_pickle(W / f"forcing/hourly_{zn}.pkl"), dT, pfac)
    d = pd.DataFrame({
        "T": h["T"].resample("1D").mean() - 273.15,
        "Tmax": h["T"].resample("1D").max() - 273.15,
        "Tmin": h["T"].resample("1D").min() - 273.15,
        "P": h.tp.resample("1D").sum() * 1000,
        "SF": h.sf.resample("1D").sum() * 1000,
        "SW": h.sw.resample("1D").mean(),
        "LW": h.lw.resample("1D").mean(),
        "RH": h.RH.resample("1D").mean(),
        "WS": h.W.resample("1D").mean(),
    })
    d["RAIN"] = (d.P - d.SF).clip(lower=0)
    doy = d.index.dayofyear
    d["sin"] = np.sin(2 * np.pi * doy / 365.25); d["cos"] = np.cos(2 * np.pi * doy / 365.25)
    d["elev"] = ELEV[zn] / 1000.0
    d["zone"] = zn
    d["season"] = d.index.year + (d.index.month >= 9)
    return d.rename_axis("date").reset_index()


MET = ["T", "Tmax", "Tmin", "P", "SF", "RAIN", "SW", "LW", "RH", "WS", "sin", "cos", "elev"]


def add_engineered(d):
    """Season-to-date and rolling predictors for the tabular learners (computed per zone and season)."""
    d = d.sort_values(["zone", "date"]).copy()
    g = d.groupby(["zone", "season"])
    d["cSF"] = g.SF.cumsum()
    d["cPDD"] = g["T"].transform(lambda x: x.clip(lower=0).cumsum())
    d["cRAIN"] = g.RAIN.cumsum()
    d["cSW_melt"] = (d.SW * (d["T"] > 0)).groupby([d.zone, d.season]).cumsum() / 100.0
    for w in (7, 30):
        d[f"T{w}"] = d.groupby("zone")["T"].transform(lambda x: x.rolling(w, min_periods=1).mean())
        d[f"SF{w}"] = d.groupby("zone").SF.transform(lambda x: x.rolling(w, min_periods=1).sum())
    d["PDD7"] = d.groupby("zone")["T"].transform(lambda x: x.clip(lower=0).rolling(7, min_periods=1).sum())
    d["dos"] = g.cumcount()
    return d


ENG = ["cSF", "cPDD", "cRAIN", "cSW_melt", "T7", "T30", "SF7", "SF30", "PDD7", "dos"]


def season_stats(df, col, thr=10.0):
    """Peak value, date of peak and melt-out day (last day with value > thr) per season, as day of water year."""
    out = {}
    for s, g in df.groupby("season"):
        g = g.sort_values("date")
        v = g[col].values
        ip = int(np.argmax(v))
        above = np.where(v > thr)[0]
        out[s] = dict(peak=float(v[ip]), peak_day=ip, meltout=int(above[-1]) if len(above) else np.nan)
    return pd.DataFrame(out).T
