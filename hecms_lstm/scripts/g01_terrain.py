"""G01. DEM-based runoff pathways for the Naryn sub-basin (Bukhtarma system).

From the 1-arcsec Copernicus DEM and its D8 flow directions:
  stream network, sub-basins at major confluences and gauges, flow length and travel time to the outlet,
  longest flow paths, slopes, time of concentration, reach properties, elevation-zone response units.
Outputs (work2/gis): rasters (.npy), subbasins.csv, units.csv, reaches.csv, topology.json
"""
import numpy as np, pandas as pd, rasterio, json, pathlib, time
from numba import njit

UP = pathlib.Path("/mnt/user-data/uploads/nirm2")
OUT = pathlib.Path("/home/claude/work2/gis"); OUT.mkdir(parents=True, exist_ok=True)
with rasterio.open(UP / "naryn_dem/naryn_dem.tif") as r:
    dem = r.read(1).astype(np.float32); tr = r.transform
fdir = np.load(UP / "naryn_v2/data/fdir_d8.npy")
facc = np.load(UP / "naryn_v2/data/facc_d8.npy")
m_ulk = np.load(UP / "naryn_v2/data/mask_ulk_v2.npy").astype(bool)
m_yub = np.load(UP / "naryn_v2/data/mask_yub.npy").astype(bool)
ny, nx = dem.shape
res = tr.a
lat = tr.f - (np.arange(ny) + 0.5) * res
lon = tr.c + (np.arange(nx) + 0.5) * res
dy = res * 111195.0
dxr = res * 111195.0 * np.cos(np.deg2rad(lat))            # per row
cell_km2 = (dy * dxr / 1e6).astype(np.float64)              # per row
area_up = None

# D8 offsets for dirmap (64,128,1,2,4,8,16,32) = N,NE,E,SE,S,SW,W,NW
DR = np.zeros(256, np.int8); DC = np.zeros(256, np.int8)
for code, (a, b) in {64: (-1, 0), 128: (-1, 1), 1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1), 16: (0, -1), 32: (-1, -1)}.items():
    DR[code] = a; DC[code] = b

# upstream contributing area in km2 (accumulation counts cells; rows differ slightly in area -> use mean cell area of basin)
cm = float((cell_km2[:, None] * m_ulk).sum() / m_ulk.sum())
A = facc * cm
print("cell area km2 (basin mean):", cm, "| basin area:", (cell_km2[:, None] * m_ulk).sum())

rows, cols = np.where(m_ulk)
order = np.argsort(-facc[rows, cols])                       # downstream first
rows, cols = rows[order].astype(np.int32), cols[order].astype(np.int32)
out_ulk = (int(rows[0]), int(cols[0]))
ry, cy = np.where(m_yub); k = np.argmax(facc[ry, cy]); out_yub = (int(ry[k]), int(cy[k]))
print("outlets:", out_ulk, A[out_ulk], out_yub, A[out_yub])


@njit(cache=True)
def route(rows, cols, fdir, dem, mask, DR, DC, dy, dxr, A, ch_thr):
    n = rows.size
    L = np.zeros(fdir.shape, np.float32)       # flow length to outlet (m)
    T = np.zeros(fdir.shape, np.float32)       # travel time to outlet (h)
    S = np.zeros(fdir.shape, np.float32)       # local slope along flow path
    for i in range(n):
        r, c = rows[i], cols[i]
        d = fdir[r, c]
        r2, c2 = r + DR[d], c + DC[d]
        if (DR[d] == 0 and DC[d] == 0) or r2 < 0 or c2 < 0 or r2 >= fdir.shape[0] or c2 >= fdir.shape[1] or not mask[r2, c2]:
            continue
        step = np.sqrt((DR[d] * dy) ** 2 + (DC[d] * dxr[r]) ** 2)
        s = max((dem[r, c] - dem[r2, c2]) / step, 0.002)
        S[r, c] = s
        a = A[r, c]
        if a >= ch_thr:                          # channel: Manning, n = 0.05, hydraulic radius from drainage area
            R = 0.10 * a ** 0.35
            v = (1.0 / 0.05) * R ** (2.0 / 3.0) * np.sqrt(s)
            v = min(max(v, 0.15), 3.0)
        else:                                    # hillslope / shallow concentrated flow (NRCS, unpaved), damped for forest and grass
            v = 0.5 * 4.918 * np.sqrt(s)
            v = min(max(v, 0.02), 1.5)
        L[r, c] = L[r2, c2] + step
        T[r, c] = T[r2, c2] + step / v / 3600.0
    return L, T, S


CH = 1.0                                                     # km2, channel initiation threshold
t0 = time.time()
L, T, S = route(rows, cols, fdir, dem, m_ulk, DR, DC, dy, dxr.astype(np.float64), A.astype(np.float64), CH)
print("routing done", round(time.time() - t0, 1), "s | max flow length km:", L.max() / 1000, "| max travel time h:", T.max())

# ---------------------------------------------------------------- pour points at major confluences
AMIN = 110.0                                                 # km2: both joining branches must exceed this
stream = m_ulk & (A >= AMIN)
sr, sc = np.where(stream)
# count stream donors for every stream cell
don = np.zeros(dem.shape, np.int8)
for r, c in zip(sr, sc):
    d = fdir[r, c]; r2, c2 = r + DR[d], c + DC[d]
    if stream[r2, c2]:
        don[r2, c2] += 1
conf = np.where(don >= 2)
pours = {}                                                   # (r,c) -> name
for r, c in zip(*conf):                                      # the two (or more) upstream stream cells of each confluence
    for code in (64, 128, 1, 2, 4, 8, 16, 32):
        r1, c1 = r - DR[code], c - DC[code]
        if stream[r1, c1] and fdir[r1, c1] == code:
            pours[(int(r1), int(c1))] = None
pours[out_ulk] = None; pours[out_yub] = None
plist = sorted(pours, key=lambda p: -A[p])
print("pour points:", len(plist), [round(float(A[p]), 0) for p in plist])

pid = np.full(dem.shape, -1, np.int32)
for i, p in enumerate(plist):
    pid[p] = i


@njit(cache=True)
def label(rows, cols, fdir, DR, DC, pid, mask):
    lab = np.full(fdir.shape, -1, np.int32)
    for i in range(rows.size):
        r, c = rows[i], cols[i]
        if pid[r, c] >= 0:
            lab[r, c] = pid[r, c]
        else:
            d = fdir[r, c]; r2, c2 = r + DR[d], c + DC[d]
            if mask[r2, c2]:
                lab[r, c] = lab[r2, c2]
    return lab


lab = label(rows, cols, fdir, DR, DC, pid, m_ulk)
# downstream pour point of each pour point
down = {}
for i, p in enumerate(plist):
    d = fdir[p]; q = (p[0] + DR[d], p[1] + DC[d])
    down[i] = int(lab[q]) if m_ulk[q] and p != out_ulk else -1
# merge very small inter-confluence areas into their downstream neighbour
areas = np.array([(cell_km2[:, None] * (lab == i)).sum() for i in range(len(plist))])
print("raw sub-basin areas:", areas.round(0))
keep = [i for i in range(len(plist)) if areas[i] >= 25 or plist[i] in (out_ulk, out_yub)]
remap = {}
for i in range(len(plist)):
    j = i
    while j not in keep:
        j = down[j]
    remap[i] = j
lab2 = np.full(dem.shape, -1, np.int32)
for i, j in remap.items():
    lab2[lab == i] = keep.index(j)
pl2 = [plist[i] for i in keep]
down2 = {}
for n_, i in enumerate(keep):
    j = down[i]
    while j != -1 and j not in keep:
        j = down[j]
    down2[n_] = keep.index(j) if j != -1 else -1
nsub = len(keep)
names = [f"SB{n_ + 1:02d}" for n_ in range(nsub)]
# ---------------------------------------------------------------- sub-basin table
zone = np.where(dem < 800, 1, np.where(dem < 1500, 2, 3)).astype(np.int8)
ca = np.repeat(cell_km2[:, None], nx, axis=1)
sub_rows, unit_rows, reach_rows = [], [], []
for n_ in range(nsub):
    m = lab2 == n_
    p = pl2[n_]
    Tl = T[m] - T[p]; Ll = L[m] - L[p]
    k = np.argmax(Ll); rr, cc = np.where(m)
    lfp = float(Ll[k]); hmax = float(dem[rr[k], cc[k]]); hout = float(dem[p])
    s_lfp = max((hmax - hout) / lfp, 0.002)
    kirpich = 0.0195 * lfp ** 0.77 * s_lfp ** -0.385 / 60.0          # h
    sub_rows.append(dict(sub=names[n_], area_km2=float(ca[m].sum()), elev_mean=float(dem[m].mean()), elev_min=float(dem[m].min()),
                         elev_max=float(dem[m].max()), slope_mean=float(np.tan(np.arctan(S[m])).mean()), lfp_km=lfp / 1000, lfp_slope=s_lfp,
                         tc_velocity_h=float(np.percentile(Tl, 99)), tc_mean_h=float(Tl.mean()), tc_kirpich_h=float(kirpich),
                         out_row=p[0], out_col=p[1], out_lat=float(lat[p[0]]), out_lon=float(lon[p[1]]), area_up_km2=float(A[p]),
                         down=names[down2[n_]] if down2[n_] >= 0 else "OUTLET", in_yub=bool(m_yub[p]),
                         is_gauge="ULK" if p == out_ulk else ("YUB" if p == out_yub else "")))
    for z in (1, 2, 3):
        mz = m & (zone == z)
        a = float(ca[mz].sum())
        if a > 0:
            unit_rows.append(dict(unit=f"{names[n_]}_Z{z}", sub=names[n_], zone=z, area_km2=a, elev_mean=float(dem[mz].mean()),
                                  tc_h=float(np.percentile(T[mz] - T[p], 95)), tmean_h=float((T[mz] - T[p]).mean())))
    if down2[n_] >= 0:
        q = pl2[down2[n_]]
        rl = float(L[p] - L[q]); rt = float(T[p] - T[q])
        reach_rows.append(dict(reach=f"R_{names[n_]}", frm=names[n_], to=names[down2[n_]], length_km=rl / 1000, travel_h=rt,
                               slope=max(float(dem[p] - dem[q]) / max(rl, 1.0), 0.0005), celerity_ms=rl / max(rt, 1e-6) / 3600 * 5 / 3))
subs = pd.DataFrame(sub_rows); units = pd.DataFrame(unit_rows); reaches = pd.DataFrame(reach_rows)
# merge tiny units (<3 km2) into the nearest zone of the same sub-basin
fix = []
for sb, g in units.groupby("sub"):
    g = g.copy()
    while (g.area_km2 < 3).any() and len(g) > 1:
        i = g.area_km2.idxmin(); others = g.drop(i); j = (others.zone - g.zone[i]).abs().idxmin()
        w = g.area_km2[[i, j]]
        for col in ["elev_mean", "tc_h", "tmean_h"]:
            g.loc[j, col] = np.average(g.loc[[i, j], col], weights=w)
        g.loc[j, "area_km2"] = w.sum(); g.loc[i, "merged_into"] = g.unit[j]; fix.append((g.unit[i], g.unit[j])); g = g.drop(i)
    units.loc[g.index, g.columns] = g; units = units.drop([k for k in units.index[units["sub"] == sb] if k not in g.index])
units = units.reset_index(drop=True)
unit_id = np.full(dem.shape, -1, np.int16)
mergemap = dict(fix)
for n_ in range(nsub):
    for z in (1, 2, 3):
        u = f"{names[n_]}_Z{z}"; u = mergemap.get(u, u); u = mergemap.get(u, u)
        if u in set(units.unit):
            unit_id[(lab2 == n_) & (zone == z)] = int(units.index[units.unit == u][0])
pd.set_option("display.width", 250)
print(subs.round(2).drop(columns=["out_row", "out_col"]).to_string())
print(units.round(1).to_string())
print(reaches.round(3).to_string())
print("area check:", subs.area_km2.sum(), units.area_km2.sum(), "| Yub:", subs[subs.in_yub].area_km2.sum())

subs.to_csv(OUT / "subbasins.csv", index=False); units.to_csv(OUT / "units.csv", index=False); reaches.to_csv(OUT / "reaches.csv", index=False)
np.save(OUT / "sub_id.npy", lab2.astype(np.int16)); np.save(OUT / "unit_id.npy", unit_id)
np.save(OUT / "flowlen_m.npy", L); np.save(OUT / "travel_h.npy", T); np.save(OUT / "slope.npy", S)
json.dump(dict(names=names, out_ulk=out_ulk, out_yub=out_yub, transform=[tr.a, tr.b, tr.c, tr.d, tr.e, tr.f], cell_km2=cm,
               channel_threshold_km2=CH, confluence_threshold_km2=AMIN), open(OUT / "topology.json", "w"), indent=1)
# time-area curve of the whole basin (for the paper)
tt = T[m_ulk]; h = np.histogram(tt, bins=np.arange(0, np.ceil(tt.max()) + 1, 1.0), weights=ca[m_ulk])
pd.DataFrame({"t_h": h[1][1:], "area_km2": h[0]}).to_csv(OUT / "time_area_basin.csv", index=False)
print("travel time to outlet: median %.1f h, p90 %.1f h, max %.1f h" % (np.median(tt), np.percentile(tt, 90), tt.max()))
print("travel time to Yubileynoe outlet within Yub catchment: p99 %.1f h" % np.percentile(T[m_yub] - T[out_yub], 99))
