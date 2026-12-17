"""G06. Machine-learning prediction of observed discharge at Yubileynoe and hybridisation with HEC-HMS.

Predictor sets
  L    : lumped (basin-mean) ERA5-Land meteorology                      -> no terrain information
  Z    : ERA5-Land meteorology of the three DEM-derived elevation zones
  H    : HEC-HMS outputs only (simulated discharge, basin SWE)          -> ML as post-processor
  Z+H  : zonal meteorology + HEC-HMS outputs                            -> hybrid
Models: ridge regression, XGBoost, LSTM (180-day sequences, 5 seeds).
Split : train 2011-06-01..2019-12-31, validation 2020, test 2021-01-01..2023-05-19 (HEC-HMS calibrated on 2015-09..2019-12 only).
"""
import numpy as np, pandas as pd, json, time, warnings, sys
import torch, torch.nn as nn, xgboost as xgb, shap
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, "/home/claude/scripts")
from common import *

warnings.filterwarnings("ignore")
torch.set_num_threads(1)
import pathlib
RES = pathlib.Path("/home/claude/work2/results"); OUTR = pathlib.Path("/home/claude/work2/results_corr"); OUTR.mkdir(exist_ok=True)
LOOK = 180; SEEDS = list(range(10))
G = pathlib.Path("/home/claude/work2/gis")
areas = json.load(open(UP / "naryn_v2/data/basin_areas_v2.json"))
A_YUB = areas["yub"]["area_km2"]

# ------------------------------------------------------------------ data
ez = pd.read_csv(UP / "naryn_v2/data/era5land_zones_daily_yub_v2.csv", parse_dates=["date"])
frames = []
for zn, k in [("zone1", "1"), ("zone2", "2"), ("zone3", "3"), ("basin_yub", "B")]:
    e = ez[ez.zone == zn].set_index("date").sort_index()
    f = pd.DataFrame(index=e.index)
    f[f"T{k}"] = e.T_mean_C; f[f"Tx{k}"] = e.T_max_C; f[f"P{k}"] = e.precip_mm; f[f"SF{k}"] = e.snowfall_mm; f[f"SW{k}"] = e.solar_rad_MJm2
    frames.append(f)
D = pd.concat(frames, axis=1)
doy = D.index.dayofyear
D["sin"] = np.sin(2 * np.pi * doy / 365.25); D["cos"] = np.cos(2 * np.pi * doy / 365.25)
hm = pd.read_csv(RES / "hms_daily_cal.csv", parse_dates=["date"]).set_index("date")
units = pd.read_csv(G / "units.csv"); subs = pd.read_csv(G / "subbasins.csv")
yu = units[units["sub"].isin(subs[subs.in_yub]["sub"])]
D["H_q"] = hm["J_SB03|FLOW"]
D["H_swe"] = sum(hm[f"{u}|SWE"] * a for u, a in zip(yu.unit, yu.area_km2)) / yu.area_km2.sum()
D["H_qulk"] = hm["J_SB01|FLOW"]
q = pd.read_csv(UP / "naryn_v2/data/discharge_clean.csv", parse_dates=["date"]).set_index("date")
qc = pd.read_csv("/home/claude/grid/discharge_corr.csv", parse_dates=["date"]).set_index("date"); D["Q"] = qc.Q_yub_corr; D["Q_ulk"] = q.Q_ulk
D = D.loc["2010-09-01":"2023-12-29"]
D[["H_q", "H_swe", "H_qulk"]] = D[["H_q", "H_swe", "H_qulk"]].ffill().fillna(0)

LUMP = [f"{v}B" for v in ["T", "Tx", "P", "SF", "SW"]] + ["sin", "cos"]
MET = [f"{v}{k}" for k in "123" for v in ["T", "Tx", "P", "SF", "SW"]] + ["sin", "cos"]
TR = (D.index >= "2011-06-01") & (D.index <= "2019-12-31")
VA = (D.index >= "2020-01-01") & (D.index <= "2020-12-31")
TE = (D.index >= "2021-01-01") & (D.index <= "2023-05-19")
has = D.Q.notna().values
print("n train/val/test:", (TR & has).sum(), (VA & has).sum(), (TE & has).sum())


def tab_features(cols):
    """Rolling means of every dynamic predictor (1, 3, 7, 15, 30, 90 days)."""
    out = {}
    for c in cols:
        if c in ("sin", "cos"):
            out[c] = D[c]; continue
        for w in (1, 3, 7, 15, 30, 90):
            if w > 1 and c.startswith(("Tx", "SW")) and w not in (7, 30):
                continue
            out[f"{c}_m{w}"] = D[c].rolling(w, min_periods=1).mean()
    return pd.DataFrame(out)


def flow_metrics(obs, pred, idx):
    m = metrics(obs, pred)
    s = pd.DataFrame({"o": obs, "p": pred}, index=idx)
    fl = s[s.index.month.isin([3, 4, 5, 6, 7])]
    m["NSE_flood"] = nse(fl.o, fl.p)
    m["NSE_log"] = nse(np.log1p(s.o), np.log1p(s.p))
    pe, pt = [], []
    for y, g in fl.groupby(fl.index.year):
        if len(g) < 60:
            continue
        pe.append(100 * (g.p.max() - g.o.max()) / g.o.max()); pt.append(abs((g.p.idxmax() - g.o.idxmax()).days))
    m["peak_err_pct"] = float(np.mean(pe)); m["peak_time_err_d"] = float(np.mean(pt))
    return m


class LSTMReg(nn.Module):
    def __init__(self, nin, hid=32):
        super().__init__()
        self.l = nn.LSTM(nin, hid, batch_first=True); self.dp = nn.Dropout(0.3); self.o = nn.Linear(hid, 1)

    def forward(self, x):
        y, _ = self.l(x); return self.o(self.dp(y[:, -1])).squeeze(-1)


def lstm_run(cols):
    sx = StandardScaler().fit(D.loc[TR, cols])
    a = sx.transform(D[cols]).astype(np.float32)
    win = np.lib.stride_tricks.sliding_window_view(a, LOOK, axis=0).transpose(0, 2, 1)      # ends at index LOOK-1+i
    end = np.arange(LOOK - 1, len(D))
    y = np.log1p(D.Q.values).astype(np.float32)
    def sel(mask):
        ok = mask[end] & has[end]; return torch.tensor(win[ok]), torch.tensor(y[end][ok]), end[ok]
    Xt, Yt, _ = sel(TR); Xv, Yv, _ = sel(VA); Xe, Ye, ie = sel(TE | VA | TR)
    preds = []
    for sd in SEEDS:
        torch.manual_seed(sd); np.random.seed(sd)
        m = LSTMReg(len(cols)); opt = torch.optim.Adam(m.parameters(), lr=2e-3, weight_decay=1e-5)
        best, bst, bad = 1e9, None, 0
        for ep in range(30):
            m.train(); perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 256):
                b = perm[i:i + 256]; opt.zero_grad()
                loss = nn.functional.mse_loss(m(Xt[b]), Yt[b]); loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            m.eval()
            with torch.no_grad():
                v = float(nn.functional.mse_loss(m(Xv), Yv))
            if v < best - 1e-5:
                best, bad = v, 0; bst = {k: t.clone() for k, t in m.state_dict().items()}
            else:
                bad += 1
                if bad >= 5:
                    break
        m.load_state_dict(bst); m.eval()
        with torch.no_grad():
            p = np.concatenate([m(Xe[i:i + 1024]).numpy() for i in range(0, len(Xe), 1024)])
        full = np.full(len(D), np.nan); full[ie] = np.expm1(p).clip(0)
        preds.append(full)
    return np.stack(preds)


t0 = time.time()
rows, seedrows = [], []
P = pd.DataFrame(index=D.index); P["obs"] = D.Q
te = TE & has
ylog = np.log1p(D.Q.values)

# benchmarks
clim = D.loc[TR & has].groupby(D.index[TR & has].dayofyear).Q.mean()
P["climatology"] = pd.Series(D.index.dayofyear, index=D.index).map(clim).interpolate().values
rows.append(dict(model="Day-of-year climatology", features="-", **flow_metrics(D.Q.values[te], P.climatology.values[te], D.index[te])))
P["HMS"] = D.H_q.values; P["HMS_ulk"] = D.H_qulk.values; P["obs_ulk"] = D.Q_ulk.values

# ---------------------------------------------------------------- ablation M1-M4 (same LSTM, same split)
ABL = {"M1": MET, "M2": MET + ["H_swe"], "M3": MET + ["H_q"], "M4": MET + ["H_q", "H_swe"]}
name = sys.argv[1]; cols = ABL[name]
OUTA = pathlib.Path("/home/claude/work2/results_abl"); OUTA.mkdir(exist_ok=True)
t0 = time.time()
L = lstm_run(cols)
np.save(OUTA / f"lstm_{name}.npy", L)
X = tab_features(cols); Xtr, Xva = X[TR & has], X[VA & has]; ylog = np.log1p(D.Q.values); ps = []
for sd in SEEDS[:5]:
    m = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.02, max_depth=4, subsample=0.7, colsample_bytree=0.6,
                         min_child_weight=5, reg_lambda=2.0, n_jobs=1, random_state=sd, early_stopping_rounds=100)
    m.fit(Xtr, ylog[TR & has], eval_set=[(Xva, ylog[VA & has])], verbose=False)
    ps.append(np.expm1(m.predict(X)).clip(0))
np.save(OUTA / f"xgb_{name}.npy", np.stack(ps))
if name == "M1":
    B = pd.DataFrame(index=D.index); B["obs"] = D.Q; B["HMS"] = D.H_q; B["H_swe"] = D.H_swe
    clim = D.loc[TR & has].groupby(D.index[TR & has].dayofyear).Q.mean()
    B["climatology"] = pd.Series(D.index.dayofyear, index=D.index).map(clim).interpolate().values
    B.to_csv(OUTA / "base.csv")
print(name, "done", round(time.time() - t0), "s", flush=True)
