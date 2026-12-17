"""G04. Final HEC-HMS run with the calibrated parameter set; export of flows and snow states; evaluation.

Also runs an uncalibrated reference (a-priori parameters, no precipitation correction).
"""
import numpy as np, pandas as pd, sys, json, pathlib, shutil
import hmsbuild as H
sys.path.insert(0, "/home/claude/scripts"); from common import nse, kge, pbias, rmse

W = pathlib.Path("/home/claude/work2/hms"); RES = pathlib.Path("/home/claude/work2/results")
log = pd.read_csv(RES / "calibration_log.csv")
best = log.sort_values("score", ascending=False).iloc[0]
pbest = {k: float(best[k]) for k in H.SPACE}
prior = dict(pf=1.0, px=1.0, mr0=1.5, mr1=4.0, wet=4.0, soil=250, tens=0.6, infil=10, sperc=0.5, gw1=60, gw1perc=0.2, gw1k=100, gw2=150,
             gw2perc=0.01, gw2k=1500, bf1=100, bf2=1500, tcm=1.0, rtc=2.0, etc=1.0, can=2.0, mkm=1.0)
H.PFS = sorted(set(H.PFS + [1.0]))
P = W / "final"; P.mkdir(exist_ok=True)
runs = H.build(P, [pbest, prior])
if not (P / "forcing.dss").exists():
    shutil.copy(W / "test" / "forcing.dss", P / "forcing.dss")
keep, t, txt = H.run(P, runs, elems=(), cparts=("FLOW", "SWE", "FLOW-BASE", "PRECIP-INC", "ET-SOIL", "PRECIP-EXCESS", "TEMPERATURE-AIR", "LIQUID WATER", "FLOW-DIRECT", "ET-POTENTIAL", "ET-CANOPY", "ET-SURFACE"),
                     allparts=("FLOW", "SWE", "FLOW-BASE", "PRECIP-INC", "ET-SOIL", "PRECIP-EXCESS", "LIQUID WATER", "FLOW-DIRECT", "ET-POTENTIAL", "ET-CANOPY", "ET-SURFACE"), cleanup=False)
print([k for k in keep if k.startswith("RUN")], t)
# list of the C-parts that exist (for documentation)
units = H.units; subs = H.subs
q = pd.read_csv("/mnt/user-data/uploads/nirm2/naryn_v2/data/discharge_clean.csv", parse_dates=["date"]).set_index("date")
out = {}
for tag, r in zip(["cal", "prior"], runs):
    s = H.read_csv(P, r)
    print(tag, "exported variables:", sorted({k[1] for k in s}))
    d = pd.DataFrame({f"{el}|{c}": v for (el, c), v in s.items()})
    d.index.name = "date"; d.to_csv(RES / f"hms_daily_{tag}.csv")
    out[tag] = d
per = {"calibration 2011-09..2018": slice("2011-09-01", "2018-12-31"), "validation 2019-2020": slice("2019-01-01", "2020-12-31"),
       "test 2021..2023-05": slice("2021-01-01", "2023-05-19"), "all 2011-09..2023-05": slice("2011-09-01", "2023-05-19")}
rows = []
for tag in out:
    for g, el, obs in [("Yubileynoe", "J_SB03|FLOW", q.Q_yub), ("Ulken Naryn", "J_SB01|FLOW", q.Q_ulk)]:
        for pn, sl in per.items():
            m = pd.concat([obs, out[tag][el]], axis=1, keys=["o", "s"]).loc[sl].dropna()
            if len(m) < 200:
                continue
            fl = m[m.index.month.isin([3, 4, 5, 6, 7])]
            pk = [(100 * (gg.s.max() - gg.o.max()) / gg.o.max(), abs((gg.s.idxmax() - gg.o.idxmax()).days)) for _, gg in fl.groupby(fl.index.year) if len(gg) > 60]
            rows.append(dict(run=tag, gauge=g, period=pn, n=len(m), NSE=nse(m.o, m.s), KGE=kge(m.o, m.s), RMSE=rmse(m.o, m.s), PBIAS=pbias(m.o, m.s),
                             r=m.corr().iloc[0, 1], NSE_log=nse(np.log1p(m.o), np.log1p(m.s)), peak_err=np.mean([a for a, b in pk]), peak_time=np.mean([b for a, b in pk]),
                             Qobs=m.o.mean(), Qsim=m.s.mean()))
tab = pd.DataFrame(rows); tab.to_csv(RES / "hms_metrics.csv", index=False)
pd.set_option("display.width", 250); print(tab.round(3).to_string())
json.dump(dict(best=pbest, prior=prior, score=float(best.score), n_runs=int(len(log))), open(RES / "hms_params.json", "w"), indent=1)
print(json.dumps(pbest, indent=0))
