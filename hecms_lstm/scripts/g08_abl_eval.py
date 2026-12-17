"""Evaluation of the M1-M4 ablation (Sailaubayeva article): metrics, seed statistics, factorial effects, per-season errors,
HEC-HMS evaluation and water balance."""
import json, pathlib, sys
import numpy as np, pandas as pd

sys.path.insert(0, "/home/claude/scripts")
from common import nse, kge

A = pathlib.Path("/home/claude/work2/results_abl"); RES = pathlib.Path("/home/claude/work2/results"); G = pathlib.Path("/home/claude/work2/gis")
B = pd.read_csv(A / "base.csv", parse_dates=["date"]).set_index("date")
idx = B.index; obs = B.obs.values; has = ~np.isnan(obs)
TE = (idx >= "2021-01-01") & (idx <= "2023-05-19") & has
VA = (idx >= "2020-01-01") & (idx <= "2020-12-31") & has
NAMES = ["M1", "M2", "M3", "M4"]
L = {n: np.load(A / f"lstm_{n}.npy") for n in NAMES}
X = {n: np.load(A / f"xgb_{n}.npy") for n in NAMES}


def season_err(o, p, ix):
    s = pd.DataFrame({"o": o, "p": p}, index=ix)
    fl = s[s.index.month.isin([3, 4, 5, 6, 7])]
    out = []
    for y, g in fl.groupby(fl.index.year):
        if len(g) < 60:
            continue
        out.append(dict(year=y, peak_err=100 * (g.p.max() - g.o.max()) / g.o.max(),
                        peak_time=(g.p.idxmax() - g.o.idxmax()).days, vol_err=100 * (g.p.sum() - g.o.sum()) / g.o.sum()))
    return pd.DataFrame(out)


def allm(o, p, ix):
    e = p - o; se = season_err(o, p, ix)
    return dict(NSE=nse(o, p), KGE=kge(o, p), RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))),
                PBIAS=float(100 * e.sum() / o.sum()), PeakE=float(se.peak_err.abs().mean()),
                PeakT=float(se.peak_time.abs().mean()), VolE=float(se.vol_err.abs().mean()))


def ev(p, mask=TE):
    return allm(obs[mask], p[mask], idx[mask])


rows = []
rows.append(dict(model="Climatology", **ev(B.climatology.values)))
rows.append(dict(model="HEC-HMS", **ev(B.HMS.values)))
seed = []
for n in NAMES:
    rows.append(dict(model=f"XGBoost-{n}", **ev(X[n].mean(0))))
    for i, p in enumerate(X[n]):
        seed.append(dict(model="XGBoost", set=n, seed=i, **ev(p)))
for n in NAMES:
    rows.append(dict(model=f"LSTM-{n}", **ev(L[n].mean(0))))
    for i, p in enumerate(L[n]):
        seed.append(dict(model="LSTM", set=n, seed=i, **ev(p)))
        seed.append(dict(model="LSTM-val2020", set=n, seed=i, **ev(p, VA)))
T = pd.DataFrame(rows); S = pd.DataFrame(seed)
T.to_csv(A / "tab_ensemble.csv", index=False); S.to_csv(A / "tab_seeds.csv", index=False)
K = ["NSE", "KGE", "RMSE", "MAE", "PBIAS", "PeakE", "PeakT", "VolE"]
ms = S.groupby(["model", "set"])[K].agg(["mean", "std"])
ms.to_csv(A / "tab_seed_meansd.csv")
pd.set_option("display.width", 250)
print(T.round(3).to_string()); print(ms.round(3).to_string())

# factorial decomposition, paired by seed (LSTM, test)
s = S[S.model == "LSTM"].pivot(index="seed", columns="set")
fac = {}
for k in K:
    m1, m2, m3, m4 = (s[(k, n)] for n in NAMES)
    eff = {"SWE": ((m2 - m1) + (m4 - m3)) / 2, "Q": ((m3 - m1) + (m4 - m2)) / 2, "interaction": (m4 - m3 - m2 + m1) / 2,
           "M2-M1": m2 - m1, "M3-M1": m3 - m1, "M4-M1": m4 - m1, "M4-M3": m4 - m3}
    fac[k] = {e: dict(mean=float(v.mean()), sd=float(v.std()), better=int(((v > 0) if k in ("NSE", "KGE") else (v < 0)).sum()))
              for e, v in eff.items()}
json.dump(fac, open(A / "factorial.json", "w"), indent=1)
for k in ("NSE", "KGE", "RMSE", "PeakE", "PeakT", "VolE"):
    print(k, {e: f"{d['mean']:+.3f}±{d['sd']:.3f} ({d['better']}/10)" for e, d in fac[k].items()})

# per-season errors of ensemble means
ps = []
for lab, p in [("HEC-HMS", B.HMS.values), ("XGBoost-M4", X["M4"].mean(0))] + [(f"LSTM-{n}", L[n].mean(0)) for n in NAMES]:
    d = season_err(obs[TE], p[TE], idx[TE]); d["model"] = lab; ps.append(d)
    d = season_err(obs[VA], p[VA], idx[VA]); d["model"] = lab; ps.append(d)
PS = pd.concat(ps); PS.to_csv(A / "tab_seasons.csv", index=False); print(PS.round(1).to_string())
# observed seasonal peaks
o = pd.Series(obs, idx); fl = o[o.index.month.isin([3, 4, 5, 6, 7])]
print("obs peaks", fl.groupby(fl.index.year).agg(["max", "idxmax"]).loc[2020:].to_string())
# annual NSE per year (robustness)
yr = []
for y in (2020, 2021, 2022):
    m = (idx.year == y) & has
    yr.append(dict(year=y, HMS=nse(obs[m], B.HMS.values[m]), **{n: nse(obs[m], L[n].mean(0)[m]) for n in NAMES}))
print(pd.DataFrame(yr).round(3).to_string()); pd.DataFrame(yr).to_csv(A / "tab_years.csv", index=False)

# ---------------------------------------------------------------- HEC-HMS evaluation and water balance
hm = pd.read_csv(RES / "hms_daily_cal.csv", parse_dates=["date"]).set_index("date")
units = pd.read_csv(G / "units.csv"); subs = pd.read_csv(G / "subbasins.csv")
yu = units[units["sub"].isin(subs[subs.in_yub]["sub"])]; w = yu.set_index("unit").area_km2 / yu.area_km2.sum()
ud = pd.read_csv("/home/claude/work2/forcing/unit_daily.csv", parse_dates=["date"])
pf = json.load(open(RES / "hms_params.json"))["best"]["pf"]
Pu = ud.pivot(index="date", columns="unit", values="precip_mm")
P = pf * sum(Pu[u] * w[u] for u in w.index)
ET = sum((hm[f"{u}|ET-SURFACE"] + hm[f"{u}|ET-CANOPY"]) * w[u] for u in w.index)
SWE = sum(hm[f"{u}|SWE"] * w[u] for u in w.index)
area = yu.area_km2.sum()
Qs = hm["J_SB03|FLOW"] * 86400 / (area * 1e3); Qo = B.obs * 86400 / (area * 1e3)
wb = pd.DataFrame({"P": P, "ET": ET, "Qsim": Qs, "Qobs": Qo}).loc["2011-09-01":"2022-08-31"]
hy = wb.index.year + (wb.index.month >= 9)
WB = wb.groupby(hy).sum(min_count=300)
WB["dS"] = WB.P - WB.ET - WB.Qsim
print("area", round(area), "pf", pf); print(WB.round(0).to_string()); print(WB.mean().round(0).to_string())
WB.to_csv(A / "tab_waterbalance.csv")
per = {"Pre-shift 2011-09..2015-08": ("2011-09-01", "2015-08-31"), "Calibration 2015-09..2019": ("2015-09-01", "2019-12-31"),
       "Validation 2020": ("2020-01-01", "2020-12-31"), "Test 2021..2023-05": ("2021-01-01", "2023-05-19")}
hr = []
for lab, (a, b) in per.items():
    m = (idx >= a) & (idx <= b) & has
    hr.append(dict(period=lab, n=int(m.sum()), **allm(obs[m], B.HMS.values[m], idx[m])))
H = pd.DataFrame(hr); H.to_csv(A / "tab_hms.csv", index=False); print(H.round(3).to_string())
pd.DataFrame({"SWE": SWE}).to_csv(A / "hms_swe_basin.csv")
