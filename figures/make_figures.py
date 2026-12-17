import json, numpy as np, pandas as pd, rasterio, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Patch
from matplotlib.colors import ListedColormap
import os
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif"], "font.size": 8, "axes.titlesize": 8,
                     "axes.labelsize": 8, "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600, "mathtext.fontset": "stix"})
W = 6.3
K = "/home/claude/nf/kanat/"; N = "/home/claude/nf/nargiza/"; os.makedirs(K, exist_ok=True); os.makedirs(N, exist_ok=True)
def save(f, p): f.savefig(p, dpi=600, bbox_inches="tight", pil_kwargs={"quality": 95}); plt.close(f)
UP = "/mnt/user-data/uploads/nirm2/"
with rasterio.open(UP + "naryn_dem/naryn_dem.tif") as r: dem, T = r.read(1).astype(float), r.transform
my = np.load(UP + "naryn_v2/data/mask_yub.npy").astype(bool)

def box(ax, x, y, w, h, t, c, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=c, ec="#333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(ax, x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=0.9))

# =============== KANAT fig1 map
rows = np.where(my.any(1))[0]; cols = np.where(my.any(0))[0]; r0, r1, c0, c1 = rows[0] - 60, rows[-1] + 60, cols[0] - 60, cols[-1] + 60
d = dem[r0:r1, c0:c1]; mm = my[r0:r1, c0:c1]; ext = [T.c + c0 * T.a, T.c + c1 * T.a, T.f - r1 * T.a, T.f - r0 * T.a]
c = pd.read_csv("cells.csv"); zy = pd.read_csv("zones_yub.csv"); asp = 1 / np.cos(np.deg2rad(49.25))
X = np.linspace(ext[0], ext[1], d.shape[1]); Y = np.linspace(ext[3], ext[2], d.shape[0])
f, ax = plt.subplots(1, 2, figsize=(W, 2.9))
im = ax[0].imshow(np.where(mm, d, np.nan), extent=ext, cmap="terrain", vmin=300, vmax=2900, aspect=asp)
ax[0].imshow(np.where(~mm, d, np.nan), extent=ext, cmap="Greys", alpha=.35, vmin=300, vmax=2900, aspect=asp)
for _, r in c.iterrows():
    ax[0].add_patch(Rectangle((r.lon - .05, r.lat - .05), .1, .1, fill=False, ec="k", lw=.5)); ax[0].text(r.lon, r.lat, r.id[1:], ha="center", va="center", fontsize=6)
for a in ax: a.contour(X, Y, mm.astype(float), [0.5], colors="r", linewidths=0.8)
ax[0].plot(84.658923, 49.209148, "v", c="r", ms=5); ax[0].text(84.66, 48.955, "Yubileynoe gauge (triangle)", color="r", fontsize=7)
plt.colorbar(im, ax=ax[0], shrink=.8, label="Elevation (m a.s.l.)")
ax[0].set_title("(a) Elevation and the 26 ERA5-Land cells"); ax[0].set_xlabel("Longitude (°E)"); ax[0].set_ylabel("Latitude (°N)")
z = np.where(d < 800, 1, np.where(d < 1500, 2, 3)).astype(float); z[~mm] = np.nan
cl = ["#a1d99b", "#41ab5d", "#6a51a3"]
ax[1].imshow(z, extent=ext, cmap=ListedColormap(cl), vmin=.5, vmax=3.5, aspect=asp)
ax[1].legend(handles=[Patch(color=q, label=f"{lb}: {a:.0f} km² ({w * 100:.0f}%)") for q, lb, a, w in zip(cl, ["Below 800 m", "800–1500 m", "Above 1500 m"], zy.area, zy.w)], loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7, ncol=1, frameon=False)
ax[1].set_title("(b) Three elevation zones"); ax[1].set_xlabel("Longitude (°E)")
f.tight_layout(); save(f, K + "Fig1.jpg")

# =============== KANAT fig2 workflow
f, ax = plt.subplots(figsize=(W, 2.9)); ax.set_xlim(0, 12); ax.set_ylim(0, 5.2); ax.axis("off")
b = lambda *a: box(ax, *a, fs=7)
b(0.05, 3.7, 2.4, 1.1, "ERA5-Land\n6-hourly and daily, 0.1°\n2010–2023", "#deebf7"); b(0.05, 2.2, 2.4, 1.1, "Copernicus DEM\nGLO-30", "#deebf7"); b(0.05, 0.6, 2.4, 1.1, "Kazhydromet discharge\n(water balance only)", "#deebf7")
b(3.0, 3.7, 2.6, 1.1, "Hourly forcing\n(daily totals\nconserved)", "#fff2cc"); b(3.0, 2.2, 2.6, 1.1, "Discretization:\n3 zones or 26 cells,\nlapse rate −6.5 K/km", "#fff2cc"); b(3.0, 0.6, 2.6, 1.1, "Precipitation correction\nBudyko–Fu factor 0.68\n(range 0.57–0.79)", "#fff2cc")
b(6.2, 2.2, 2.3, 1.6, "One-dimensional\nSNTHERM in every\nzone or cell:\nC1–C4, sensitivity,\n+1, +2, +3 K", "#e5f5e0")
b(9.1, 3.5, 2.85, 1.2, "Area-weighted aggregation:\nsnow water equivalent,\nsnow-covered fraction,\nmelt-out date", "#fce0d0"); b(9.1, 1.7, 2.85, 1.2, "Evaluation against\nMODIS MOD10A1\n(500 m, 4748 days)", "#fce0d0"); b(9.1, 0.2, 2.85, 1.1, "Factorial analysis:\ndiscretization ×\nprecipitation", "#fce0d0")
b(6.2, 0.4, 2.3, 1.1, "C0: ERA5-Land snow\nwater equivalent\n(benchmark)", "#f0f0f0")
for a_ in [(2.45, 4.25, 3.0, 4.25), (2.45, 2.75, 3.0, 2.75), (2.45, 1.15, 3.0, 1.15), (5.6, 4.25, 6.2, 3.4), (5.6, 2.75, 6.2, 3.0), (5.6, 1.15, 6.2, 2.5), (8.5, 3.2, 9.1, 4.0), (8.5, 2.9, 9.1, 2.3), (10.5, 1.7, 10.5, 1.3), (8.5, 0.95, 9.1, 2.0)]: arr(ax, *a_)
save(f, K + "Fig2.jpg")

# =============== KANAT fig5 effects
col = {"C0": "#7f7f7f", "C1": "#fdae6b", "C2": "#e6550d", "C3": "#6baed6", "C4": "#08519c"}
R = pd.read_csv("art_metrics.csv", index_col=0); F = pd.read_csv("art_factorial.csv", index_col=0); P = pd.read_csv("art_season_cell_mae.csv", index_col=0)
f, ax = plt.subplots(1, 3, figsize=(W, 2.4)); ks = ["C0", "C1", "C2", "C3", "C4"]
ax[0].bar(ks, R.loc[ks, "mae"], color=[col[k] for k in ks])
for i, k in enumerate(ks): ax[0].text(i, R.loc[k, "mae"] + .4, f"{R.loc[k, 'mae']:.1f}", ha="center", fontsize=7)
ax[0].set_ylabel("Melt-out error (days)"); ax[0].set_xlabel("Configuration"); ax[0].set_title("(a) Mean absolute error")
v = F.loc[["дискретизация", "коррекция осадков", "взаимодействие"], "mae"]
ax[1].bar(["Discre-\ntization", "Precipitation\ncorrection", "Interaction"], v, color=["#e6550d", "#3182bd", "#bdbdbd"])
for i, vv in enumerate(v): ax[1].text(i, vv / 2 if vv < -1 else -0.35, f"{vv:+.1f}" if abs(vv) >= .05 else "≈0", ha="center", fontsize=7, color="w" if vv < -1 else "k")
ax[1].axhline(0, c="k", lw=.6); ax[1].set_ylabel("Change in melt-out error (days)"); ax[1].set_title("(b) Factorial effects")
for k in ks: ax[2].plot(P.index, P[k], "-o", ms=2, lw=.9, c=col[k], label=k)
ax[2].set_ylabel("Melt-out error (days)"); ax[2].set_xlabel("Season (year of melt)"); ax[2].set_title("(c) Error by season"); ax[2].legend(fontsize=6.5, ncol=2, frameon=False); ax[2].set_xticks(P.index[::3])
f.tight_layout(); save(f, K + "Fig5.jpg")

# =============== KANAT fig6 warming
sc = pd.read_csv("v2_scen_cells.csv", index_col=0)
f, ax = plt.subplots(1, 3, figsize=(W, 2.3))
for a, v, cm, t, lab in [(ax[0], "dSWE3_%", "Reds_r", "(a) Peak snow water equivalent", "Change (%)"), (ax[1], "dOff3_d", "Purples_r", "(b) Melt-out date", "Change (days)")]:
    norm = plt.Normalize(sc[v].min(), sc[v].max()); cmap = plt.get_cmap(cm)
    for i, r in sc.iterrows(): a.add_patch(Rectangle((r.lon - .05, r.lat - .05), .1, .1, fc=cmap(norm(r[v])), ec="k", lw=.4))
    a.set_xlim(84.6, 85.3); a.set_ylim(48.93, 49.57); a.set_aspect(asp)
    plt.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=a, shrink=.8, label=lab); a.set_title(t); a.set_xlabel("Longitude (°E)")
ax[0].set_ylabel("Latitude (°N)")
ax[2].scatter(sc.z, sc["dSWE3_%"], s=sc.area * .3, c="#cb181d", edgecolor="k", lw=.3)
ax[2].set_xlabel("Mean cell elevation (m)"); ax[2].set_ylabel("Change in peak snow water\nequivalent at +3 K (%)"); ax[2].set_title("(c) Change versus elevation")
f.tight_layout(); save(f, K + "Fig6.jpg")

# =============== NARGIZA fig1 study area (2 panels)
G = "/home/claude/work2/gis/"
facc = np.load(UP + "naryn_v2/data/facc_d8.npy"); mu = np.load(UP + "naryn_v2/data/mask_ulk_v2.npy").astype(bool)
sub = np.load(G + "sub_id.npy"); subs = pd.read_csv(G + "subbasins.csv"); topo = json.load(open(G + "topology.json"))
A = facc * topo["cell_km2"]; r0, r1, c0, c1 = 1000, 2800, 550, 3700; sl = (slice(r0, r1), slice(c0, c1)); st = 3
cut = lambda a: a[sl][::st, ::st]; ext = [T.c + c0 * T.a, T.c + c1 * T.a, T.f + r1 * T.e, T.f + r0 * T.e]; m = cut(mu)
def streams(thr):
    s = ((A >= thr) & mu)[sl]; out = np.zeros_like(s)
    for dr in (-2, -1, 0, 1, 2):
        for dc in (-2, -1, 0, 1, 2): out |= np.roll(np.roll(s, dr, 0), dc, 1)
    return out[::st, ::st]
s_big, s_small = streams(110), streams(8)
f, ax = plt.subplots(1, 2, figsize=(W, 2.6), constrained_layout=True)
im = ax[0].imshow(np.where(m, cut(dem), np.nan), extent=ext, cmap="terrain", vmin=300, vmax=3000, aspect=asp)
ax[0].imshow(np.where(s_small & m, 1.0, np.nan), extent=ext, cmap=ListedColormap(["#1f4e9c"]), aspect=asp)
plt.colorbar(im, ax=ax[0], shrink=.75, label="Elevation (m a.s.l.)"); ax[0].set_title("(a) Elevation and stream network")
sb = np.where(m, cut(sub), -1).astype(float); sb[sb < 0] = np.nan
ax[1].imshow(sb, extent=ext, cmap="tab10", vmin=-0.5, vmax=9.5, aspect=asp, alpha=.55)
ax[1].imshow(np.where(s_big & m, 1.0, np.nan), extent=ext, cmap=ListedColormap(["#0b2a66"]), aspect=asp)
for _, s in subs.iterrows():
    rr, cc = np.where(sub == int(s["sub"][2:]) - 1)
    ax[1].text(T.c + cc.mean() * T.a, T.f + rr.mean() * T.e, s["sub"], ha="center", va="center", fontsize=6)
    ax[1].plot(s.out_lon, s.out_lat, "o", ms=2.5, mfc="w", mec="k", mew=.6)
ax[1].set_title("(b) Sub-basins of the HEC-HMS model")
for a in ax:
    for nm, (lo, la, mk, sz) in {"Ulken Naryn gauge": (84.518132, 49.206587, "*", 60), "Yubileynoe gauge": (84.658923, 49.209148, "^", 30)}.items():
        a.scatter(lo, la, marker=mk, s=sz, c="yellow", edgecolors="k", zorder=6, label=nm)
    a.contour(cut(my).astype(float), [0.5], extent=ext, origin="upper", colors="crimson", linewidths=.7, linestyles="--")
    a.contour(m.astype(float), [0.5], extent=ext, origin="upper", colors="k", linewidths=.7)
    a.set_xlim(84.45, 85.30); a.set_ylim(48.98, 49.54); a.set_xlabel("Longitude (°E)")
ax[0].set_ylabel("Latitude (°N)"); ax[0].legend(loc="upper left", fontsize=6.5, framealpha=.9)
save(f, N + "Fig1.jpg")

# =============== NARGIZA fig2 workflow
f, ax = plt.subplots(figsize=(W, 2.9)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 4.6)
b = lambda *a: box(ax, *a, fs=7)
b(0.05, 3.3, 2.35, 1.0, "ERA5-Land 2010–2023\nT, Tmax, P, snowfall,\nradiation (3 zones)", "#e8f1fa")
b(0.05, 1.8, 2.35, 1.0, "Copernicus DEM\n22 response units,\nreaches", "#e8f1fa")
b(0.05, 0.25, 2.35, 1.0, "Kazhydromet discharge\nYubileynoe\n(reconstructed)", "#e8f1fa")
b(3.0, 2.4, 2.3, 1.4, "HEC-HMS 4.13\ntemperature index,\nsoil moisture accounting,\nClark, Muskingum", "#e6f4e6")
b(3.0, 0.55, 2.3, 1.2, "Evaluation:\ndischarge, water\nbalance, MODIS", "#e6f4e6")
b(5.9, 2.4, 1.6, 1.4, "HEC-HMS\nfeatures:\nsnow water\nequivalent,\ndischarge", "#fdf0e2")
b(8.0, 3.0, 1.95, 1.45, "LSTM (32, 180 d)\nM1 meteorology\nM2 + snow\nM3 + discharge\nM4 + both", "#fbe3e3")
b(8.0, 1.3, 1.95, 1.2, "Benchmarks:\nHEC-HMS, XGBoost,\nclimatology", "#f2f2f2")
b(5.9, 0.2, 4.05, 0.8, "Test 2021 – May 2023: NSE, KGE, RMSE, MAE,\nPBIAS, peak, timing, volume; 10 seeds", "#f7f7f7")
for a_ in [(2.4, 3.8, 3.0, 3.3), (2.4, 2.3, 3.0, 2.9), (2.4, 0.75, 3.0, 1.1), (4.15, 2.4, 4.15, 1.75), (5.3, 3.1, 5.9, 3.1), (7.5, 3.3, 8.0, 3.6), (2.4, 4.1, 8.0, 4.1), (8.95, 3.0, 8.95, 2.5), (8.95, 1.3, 8.95, 1.0)]: arr(ax, *a_)
save(f, N + "Fig2.jpg")

# =============== NARGIZA fig5 ablation and fig6 seasons
Rb = "work2/results_abl/"; S = pd.read_csv(Rb + "tab_seeds.csv"); Te = pd.read_csv(Rb + "tab_ensemble.csv").set_index("model")
C = {"M1": "#8c8c8c", "M2": "#4a90c2", "M3": "#e07b39", "M4": "#b2182b", "HMS": "#2ca02c"}; NM = ["M1", "M2", "M3", "M4"]
ls = S[S.model == "LSTM"]; xs = S[S.model == "XGBoost"]; rng = np.random.default_rng(0)
Kk = [("NSE", "Nash–Sutcliffe efficiency"), ("KGE", "Kling–Gupta efficiency"), ("RMSE", "Root-mean-square error (m³/s)"),
      ("PeakE", "Absolute peak error (%)"), ("PeakT", "Absolute peak timing error (days)"), ("VolE", "Absolute flood volume error (%)")]
f, ax = plt.subplots(2, 3, figsize=(W, 4.0))
for a, (k, lab) in zip(ax.flat, Kk):
    data = [ls[ls.set == n][k].values for n in NM]
    bp = a.boxplot(data, widths=.5, patch_artist=True, showfliers=False, medianprops=dict(color="k", lw=.8))
    for p, n in zip(bp["boxes"], NM): p.set_facecolor(C[n]); p.set_alpha(.55)
    for i, dd in enumerate(data): a.plot(np.full(len(dd), i + 1) + rng.uniform(-.12, .12, len(dd)), dd, "k.", ms=2)
    a.scatter(np.arange(1, 5) + .33, [xs[xs.set == n][k].mean() for n in NM], marker="D", s=8, color="0.15", zorder=3, label="XGBoost")
    a.axhline(Te.loc["HEC-HMS", k], color=C["HMS"], lw=.9, ls="--", label="HEC-HMS"); a.axhline(Te.loc["Climatology", k], color="0.5", lw=.8, ls=":", label="Climatology")
    a.set_xticks(range(1, 5)); a.set_xticklabels(NM); a.set_ylabel(lab, fontsize=7.5); a.set_xlabel("Configuration")
ax[0, 0].legend(fontsize=6.5, frameon=False, loc="lower right")
f.tight_layout(); save(f, N + "Fig5.jpg")

PS = pd.read_csv(Rb + "tab_seasons.csv"); fac = json.load(open(Rb + "factorial.json"))
f, ax = plt.subplots(1, 3, figsize=(W, 2.5))
mods = ["HEC-HMS", "LSTM-M1", "LSTM-M2", "LSTM-M3", "LSTM-M4"]; cols = [C["HMS"], C["M1"], C["M2"], C["M3"], C["M4"]]; yrs = [2020, 2021, 2022, 2023]
for a, (k, lab, t) in zip(ax[:2], [("peak_err", "Peak error (%)", "(a) Flood peak"), ("vol_err", "March–July volume error (%)", "(b) Flood volume")]):
    for i, (mo, cc) in enumerate(zip(mods, cols)):
        v = PS[PS.model == mo].set_index("year").reindex(yrs)[k]; a.bar(np.arange(4) + (i - 2) * .16, v, .16, color=cc, label=mo.replace("LSTM-", "LSTM "))
    a.axhline(0, color="k", lw=.5); a.set_xticks(range(4)); a.set_xticklabels(["2020*", "2021", "2022", "2023†"]); a.set_ylabel(lab); a.set_xlabel("Flood season"); a.set_title(t)
a = ax[2]; eff = ["SWE", "Q", "interaction"]
for i, k in enumerate(["NSE", "KGE"]):
    a.bar(np.arange(3) + (i - .5) * .35, [fac[k][e]["mean"] for e in eff], .35, yerr=[fac[k][e]["sd"] for e in eff], capsize=2, color="0.35" if i == 0 else "0.7", label=k, error_kw=dict(lw=.7))
a.axhline(0, color="k", lw=.5); a.set_xticks(range(3)); a.set_xticklabels(["Snow", "Discharge", "Interaction"]); a.set_ylabel("Change in efficiency (–)"); a.set_xlabel("Factorial effect"); a.set_title("(c) Factorial effects"); a.legend(frameon=False, fontsize=7)
f.legend(*ax[0].get_legend_handles_labels(), fontsize=7, frameon=False, ncol=5, loc="lower center", bbox_to_anchor=(.5, -.03))
f.tight_layout(rect=(0, .08, 1, 1)); save(f, N + "Fig6.jpg")
print("ok")
