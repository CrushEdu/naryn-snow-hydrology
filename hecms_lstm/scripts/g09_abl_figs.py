import json, pathlib, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

A = pathlib.Path("/home/claude/work2/results_abl"); RES = pathlib.Path("/home/claude/work2/results"); G = pathlib.Path("/home/claude/work2/gis")
F = pathlib.Path("/home/claude/art3/figs"); F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
B = pd.read_csv(A / "base.csv", parse_dates=["date"]).set_index("date")
NAMES = ["M1", "M2", "M3", "M4"]
L = {n: np.load(A / f"lstm_{n}.npy") for n in NAMES}
X = {n: np.load(A / f"xgb_{n}.npy") for n in NAMES}
S = pd.read_csv(A / "tab_seeds.csv"); T = pd.read_csv(A / "tab_ensemble.csv").set_index("model")
C = {"M1": "#8c8c8c", "M2": "#4a90c2", "M3": "#e07b39", "M4": "#b2182b", "HMS": "#2ca02c", "obs": "k"}

# ---------------- Fig 1 workflow
fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6)
def box(x, y, w, h, t, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=fc, ec="0.3", lw=0.8)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=7.6)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=0.9, color="0.3"))
box(0.1, 3.3, 2.3, 1.0, "ERA5-Land 2010–2023\nT, Tmax, P, snowfall, SW\n(3 elevation zones)", "#e8f1fa")
box(0.1, 1.8, 2.3, 1.0, "Copernicus DEM\n22 response units,\nreaches", "#e8f1fa")
box(0.1, 0.25, 2.3, 1.0, "KazHydromet Q\nYubileynoe (rating-\ncurve-corrected)", "#e8f1fa")
box(3.0, 2.4, 2.3, 1.4, "HEC-HMS 4.13\nTI snow, SMA, Clark,\nMuskingum; calibrated\n2015-09…2019", "#e6f4e6")
box(3.0, 0.55, 2.3, 1.2, "Evaluation:\nQ, water balance,\nMODIS snow cover", "#e6f4e6")
box(5.9, 2.4, 1.6, 1.4, "HEC-HMS\nfeatures:\nSWE (basin)\nQ (outlet)", "#fdf0e2")
box(8.0, 3.1, 1.9, 1.3, "LSTM (32, 180 d)\nM1 met\nM2 met+SWE\nM3 met+Q\nM4 met+SWE+Q", "#fbe3e3")
box(8.0, 1.3, 1.9, 1.2, "Benchmarks:\nHEC-HMS, XGBoost,\nclimatology", "#f2f2f2")
box(5.9, 0.25, 4.0, 0.75, "Test 2021–05.2023: NSE, KGE, RMSE, MAE, PBIAS,\npeak, timing, flood volume; 10 LSTM seeds", "#f7f7f7")
arr(2.4, 3.8, 3.0, 3.3); arr(2.4, 2.3, 3.0, 2.9); arr(2.4, 0.75, 3.0, 1.1); arr(4.15, 2.4, 4.15, 1.75); arr(5.3, 3.1, 5.9, 3.1)
arr(7.5, 3.3, 8.0, 3.6); arr(2.4, 4.1, 8.0, 4.1); arr(8.95, 3.1, 8.95, 2.5); arr(8.95, 1.3, 8.95, 1.0)
fig.savefig(F / "fig1_workflow.png", dpi=300, bbox_inches="tight"); plt.close()

# ---------------- MODIS vs HEC-HMS snow cover
hm = pd.read_csv(RES / "hms_daily_cal.csv", parse_dates=["date"]).set_index("date")
units = pd.read_csv(G / "units.csv"); subs = pd.read_csv(G / "subbasins.csv")
yu = units[units["sub"].isin(subs[subs.in_yub]["sub"])]; w = yu.set_index("unit").area_km2 / yu.area_km2.sum()
sca = sum((hm[f"{u}|SWE"] > 5).astype(float) * w[u] for u in w.index)
md = pd.read_csv("/home/claude/grid/modis_scf_cells.csv", index_col=0, parse_dates=True)
md = md[md.cloud_frac < 0.3].basin
j = pd.concat([sca.rename("h"), md.rename("m")], axis=1).dropna().loc["2010-10-01":"2023-07-31"]
r = j.corr().iloc[0, 1]; mae = (j.h - j.m).abs().mean()
mo = []
for y in range(2011, 2024):
    s = j.loc[f"{y}-02-01":f"{y}-07-31"]
    if len(s) < 30: continue
    def mout(x):
        b = x[x < 0.5]; return b.index[0] if len(b) else pd.NaT
    mo.append(dict(year=y, d=(mout(s.h) - mout(s.m)).days))
mo = pd.DataFrame(mo)
modis = dict(r=round(r, 3), MAE=round(mae, 3), n=len(j), bias_d=round(mo.d.mean(), 1), mae_d=round(mo.d.abs().mean(), 1), years=len(mo))
json.dump(modis, open(A / "modis_hms.json", "w")); print("MODIS", modis)

# ---------------- Fig 3 HEC-HMS evaluation
WB = pd.read_csv(A / "tab_waterbalance.csv", index_col=0)
fig = plt.figure(figsize=(7.2, 6.4)); gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1, 1])
a = fig.add_subplot(gs[0, :])
for (x0, x1, c, t) in [("2011-09-01", "2015-08-31", "0.93", "pre-shift"), ("2015-09-01", "2019-12-31", "#e6f4e6", "calibration"), ("2020-01-01", "2020-12-31", "#fdf0e2", "valid."), ("2021-01-01", "2023-05-19", "#fbe3e3", "test")]:
    a.axvspan(pd.Timestamp(x0), pd.Timestamp(x1), color=c, lw=0); a.text(pd.Timestamp(x0) + pd.Timedelta(days=30), 95, t, fontsize=7.5)
a.plot(B.index, B.obs, "k", lw=0.6, label="observed (corrected)"); a.plot(B.index, B.HMS, color=C["HMS"], lw=0.6, label="HEC-HMS")
a.set_xlim(pd.Timestamp("2011-09-01"), pd.Timestamp("2023-06-01")); a.set_ylim(0, 105); a.set_ylabel("Q, m$^3$ s$^{-1}$"); a.legend(loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=7.5, frameon=False, ncol=2)
a.set_title("(a) Daily discharge at Yubileynoe", loc="left", fontsize=9)
b = fig.add_subplot(gs[1, 0]); yrs = WB.index.values; wd = 0.27
b.bar(yrs - wd, WB.P, wd, color="#4a90c2", label="P (×0.40)"); b.bar(yrs, WB.Qsim, wd, color=C["HMS"], label="Q sim"); b.bar(yrs + wd, WB.Qobs, wd, color="k", label="Q obs")
b.set_ylabel("mm yr$^{-1}$"); b.legend(fontsize=7, frameon=False, ncol=3, loc="upper left"); b.set_ylim(0, 700); b.set_title("(b) Water balance, hydrological years", loc="left", fontsize=9)
c = fig.add_subplot(gs[1, 1]); c.scatter(j.m, j.h, s=3, alpha=0.3, color="0.3"); c.plot([0, 1], [0, 1], "r--", lw=0.8)
c.set_xlabel("MODIS snow-covered fraction"); c.set_ylabel("HEC-HMS snow-covered fraction"); c.set_title(f"(c) Snow cover, r = {r:.2f}, MAE = {mae:.2f}", loc="left", fontsize=9)
d = fig.add_subplot(gs[2, :]); jj = j.loc["2016-10-01":"2018-07-31"]
d.plot(sca.loc["2016-10-01":"2018-07-31"], color=C["HMS"], lw=1, label="HEC-HMS (SWE > 5 mm, area-weighted)"); d.plot(jj.index, jj.m, "k.", ms=2.5, label="MODIS MOD10A1 (cloud < 30 %)")
d.set_ylabel("snow-covered fraction"); d.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.47, 0.8)); d.set_title("(d) Snow-cover dynamics, 2016/17–2017/18", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(F / "fig3_hms_eval.png", dpi=300); plt.close()

# ---------------- Fig 4 test hydrographs
te = B.loc["2020-10-01":"2023-05-19"].index; m = (B.index >= te[0]) & (B.index <= te[-1])
fig, ax = plt.subplots(2, 1, figsize=(7.2, 5.4), gridspec_kw=dict(height_ratios=[1.2, 1]))
a = ax[0]
a.plot(te, B.obs[m], "k", lw=0.9, label="observed"); a.plot(te, B.HMS[m], color=C["HMS"], lw=0.7, label="HEC-HMS")
a.plot(te, L["M1"].mean(0)[m], color=C["M1"], lw=0.9, label="LSTM M1 (meteorology)")
a.fill_between(te, L["M3"].min(0)[m], L["M3"].max(0)[m], color=C["M3"], alpha=0.25, lw=0)
a.plot(te, L["M3"].mean(0)[m], color=C["M3"], lw=0.9, label="LSTM M3 (+HEC-HMS Q), seed range shaded")
a.plot(te, L["M4"].mean(0)[m], color=C["M4"], lw=0.7, ls="--", label="LSTM M4 (+SWE +Q)")
a.axvline(pd.Timestamp("2021-01-01"), color="0.5", lw=0.6, ls=":"); a.text(pd.Timestamp("2021-01-08"), 85, "test period →", fontsize=7.5)
a.set_ylabel("Q, m$^3$ s$^{-1}$"); a.set_ylim(0, 95); a.legend(fontsize=7, frameon=False, ncol=2, loc="upper left"); a.set_title("(a) Yubileynoe, October 2020 – May 2023", loc="left", fontsize=9)
for k, y in enumerate([2021, 2022, 2023]):
    a = ax[1].inset_axes([k / 3 + 0.01, 0, 1 / 3 - 0.03, 1]); s = B.loc[f"{y}-03-01":min(f"{y}-06-30", "2023-05-19")]; mm = (B.index >= s.index[0]) & (B.index <= s.index[-1])
    a.plot(s.index, s.obs, "k", lw=1); a.plot(s.index, s.HMS, color=C["HMS"], lw=0.7)
    for n in NAMES: a.plot(s.index, L[n].mean(0)[mm], color=C[n], lw=0.9, ls="--" if n == "M4" else "-", label=n)
    a.set_title(f"({'bcd'[k]}) flood season {y}", loc="left", fontsize=8.5); a.tick_params(labelsize=7); a.xaxis.set_major_locator(matplotlib.dates.MonthLocator()); a.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    a.set_ylim(0, 95)
    if k == 0: a.set_ylabel("Q, m$^3$ s$^{-1}$"); a.legend(fontsize=7, frameon=False)
ax[1].axis("off"); fig.tight_layout(); fig.savefig(F / "fig4_hydrographs.png", dpi=300); plt.close()

# ---------------- Fig 5 ablation (seed distributions)
ls = S[S.model == "LSTM"]; xs = S[S.model == "XGBoost"]
K = [("NSE", "NSE (–)"), ("KGE", "KGE (–)"), ("RMSE", "RMSE (m$^3$ s$^{-1}$)"), ("PeakE", "|peak error| (%)"), ("PeakT", "|peak timing error| (d)"), ("VolE", "|flood volume error| (%)")]
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.8))
for a, (k, lab) in zip(ax.flat, K):
    data = [ls[ls.set == n][k].values for n in NAMES]
    bp = a.boxplot(data, widths=0.5, patch_artist=True, showfliers=False)
    for p, n in zip(bp["boxes"], NAMES): p.set_facecolor(C[n]); p.set_alpha(0.55)
    for i, d in enumerate(data): a.plot(np.full(len(d), i + 1) + np.random.uniform(-0.12, 0.12, len(d)), d, "k.", ms=2.5)
    a.scatter(np.arange(1, 5) + 0.33, [xs[xs.set == n][k].mean() for n in NAMES], marker="D", s=12, color="0.15", zorder=3, label="XGBoost (same inputs)")
    a.axhline(T.loc["HEC-HMS", k], color=C["HMS"], lw=1, ls="--", label="HEC-HMS"); a.axhline(T.loc["Climatology", k], color="0.5", lw=0.8, ls=":", label="climatology")
    a.set_xticks(range(1, 5)); a.set_xticklabels(NAMES); a.set_title(lab, fontsize=8.5)
ax[0, 0].legend(fontsize=6.5, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(F / "fig5_ablation.png", dpi=300); plt.close()

# ---------------- Fig 6 per-season errors + factorial
PS = pd.read_csv(A / "tab_seasons.csv"); fac = json.load(open(A / "factorial.json"))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.9))
mods = ["HEC-HMS", "LSTM-M1", "LSTM-M2", "LSTM-M3", "LSTM-M4"]; cols = [C["HMS"], C["M1"], C["M2"], C["M3"], C["M4"]]
yrs = [2020, 2021, 2022, 2023]
for a, (k, lab) in zip(ax[:2], [("peak_err", "peak error (%)"), ("vol_err", "Mar–Jul volume error (%)")]):
    for i, (mo_, c) in enumerate(zip(mods, cols)):
        v = PS[PS.model == mo_].set_index("year").reindex(yrs)[k]
        a.bar(np.arange(4) + (i - 2) * 0.16, v, 0.16, color=c, label=mo_.replace("LSTM-", "LSTM "))
    a.axhline(0, color="k", lw=0.6); a.set_xticks(range(4)); a.set_xticklabels(["2020*", "2021", "2022", "2023†"]); a.set_title(lab, fontsize=8.5)
fig.legend(*ax[0].get_legend_handles_labels(), fontsize=7, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(0.5, -0.02))
a = ax[2]; eff = ["SWE", "Q", "interaction"]; ks = [("NSE", 1), ("KGE", 1)]
for i, (k, _) in enumerate(ks):
    mu = [fac[k][e]["mean"] for e in eff]; sd = [fac[k][e]["sd"] for e in eff]
    a.bar(np.arange(3) + (i - 0.5) * 0.35, mu, 0.35, yerr=sd, capsize=2, color=["#4a90c2", "#e07b39"][i] if False else ("0.35" if i == 0 else "0.7"), label=k)
a.axhline(0, color="k", lw=0.6); a.set_xticks(range(3)); a.set_xticklabels(["SWE", "Q", "SWE×Q"]); a.legend(fontsize=7, frameon=False); a.set_title("factorial effects (LSTM, ±SD)", fontsize=8.5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(F / "fig6_seasons.png", dpi=300); plt.close()
print("figs ok")
