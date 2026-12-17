"""Generator and runner for the HEC-HMS 4.13 project of the Naryn sub-basin.

build(variants) writes a complete project (basin models = parameter variants, meteorologic models = precipitation
correction levels, control, gages, paired data), run() executes all simulation runs headless through the HEC-HMS
Jython interface and exports the requested time series to CSV.
"""
import numpy as np, pandas as pd, json, pathlib, subprocess, shutil, os, time

G = pathlib.Path("/home/claude/work2/gis"); FO = pathlib.Path("/home/claude/work2/forcing")
HMS = pathlib.Path("/home/claude/hms/HEC-HMS-4.13")
units = pd.read_csv(G / "units.csv"); subs = pd.read_csv(G / "subbasins.csv"); reaches = pd.read_csv(G / "reaches.csv")
pet = pd.read_csv(FO / "pet_monthly.csv", index_col=0)
PFS = [round(x, 2) for x in np.arange(0.40, 1.001, 0.05)]
START, END = "1 September 2010", "30 December 2023"
DT_MIN = 60
STAMP = "     Last Modified Date: 11 November 2026\n     Last Modified Time: 12:00:00\n"

# parameter space: name -> (low, high, log-scale?)
SPACE = {
    "pf": (0.40, 1.00, False),          # precipitation correction factor (snapped to 0.05)
    "px": (0.0, 2.5, False),            # rain/snow threshold temperature, degC
    "mr0": (0.8, 3.0, False),           # dry melt rate at ATI = 0, mm/degC/day
    "mr1": (2.5, 7.0, False),           # dry melt rate at ATI >= 150 degC-day
    "wet": (2.0, 6.0, False),           # wet melt rate, mm/degC/day
    "soil": (80, 600, True),            # soil storage capacity, mm
    "tens": (0.3, 0.95, False),         # tension storage as a fraction of soil storage
    "infil": (1.0, 30.0, True),         # maximum infiltration, mm/h
    "sperc": (0.05, 3.0, True),         # soil percolation, mm/h
    "gw1": (10, 200, True),             # groundwater-1 storage, mm
    "gw1perc": (0.02, 1.5, True),       # groundwater-1 percolation, mm/h
    "gw1k": (20, 400, True),            # groundwater-1 storage coefficient, h
    "gw2": (30, 400, True),             # groundwater-2 storage, mm
    "gw2perc": (0.001, 0.3, True),      # deep percolation (loss), mm/h
    "gw2k": (300, 4000, True),          # groundwater-2 storage coefficient, h
    "bf1": (24, 400, True),             # baseflow linear reservoir 1, h
    "bf2": (400, 5000, True),           # baseflow linear reservoir 2, h
    "tcm": (0.7, 4.0, True),            # multiplier of DEM-derived time of concentration
    "rtc": (1.0, 8.0, True),            # Clark storage coefficient / time of concentration
    "etc": (0.6, 1.3, False),           # evapotranspiration coefficient
    "can": (0.5, 5.0, False),           # canopy storage, mm
    "mkm": (0.7, 3.0, True),            # multiplier of DEM-derived reach travel time (Muskingum K)
}


def sample(n, rng, center=None, shrink=1.0):
    """Random parameter sets; with `center`, sample in a box of relative width `shrink` around it."""
    out = []
    for _ in range(n):
        p = {}
        for k, (lo, hi, lg) in SPACE.items():
            a, b = (np.log(lo), np.log(hi)) if lg else (lo, hi)
            if center is None:
                v = rng.uniform(a, b)
            else:
                c = np.log(center[k]) if lg else center[k]
                h = shrink * (b - a) / 2
                v = rng.uniform(max(a, c - h), min(b, c + h))
            p[k] = float(np.exp(v) if lg else v)
        p["pf"] = float(min(PFS, key=lambda x: abs(x - p["pf"])))
        p["mr1"] = max(p["mr1"], p["mr0"])
        out.append(p)
    return out


def basin_text(name, p):
    xs = dict(zip(subs["sub"], subs.out_lon)); ys = dict(zip(subs["sub"], subs.out_lat))
    t = [f"Basin: {name}\n{STAMP}     Version: 4.13\n     Filepath Separator: \\\n     Unit System: Metric\n     Missing Flow To Zero: No\n"
         "     Enable Flow Ratio: No\n     Compute Local Flow At Junctions: No\n     Unregulated Output Required: No\n\n     Enable Sediment Routing: No\nEnd:\n"]
    for i, u in units.iterrows():
        tc = max(u.tc_h * p["tcm"], 1.0)
        t.append(f"""
Subbasin: {u.unit}
{STAMP}     Canvas X: {xs[u['sub']] + 0.01 * (u.zone - 2):.5f}
     Canvas Y: {ys[u['sub']] + 0.02:.5f}
     Area: {u.area_km2:.4f}
     Downstream: J_{u['sub']}

     Discretization: None

     Canopy: Simple
     Allow Simultaneous Precip Et: No
     Plant Uptake Method: Default Tension-Factor
     Initial Canopy Storage Percent: 0
     Canopy Storage Capacity: {p['can']:.3f}
     Crop Coefficient: 1.0
     End Canopy:

     Begin Snow: Temperature Index

     Elevation Band: Band 1
     Band Elevation: {u.elev_mean:.1f}
     Percent of Subbasin: 100
     Cumulative Interception: 0
     Initial Cold Content: 0
     Cold Content ATI: 0
     Liquid Water Content: 0
     Melt Rate ATI: 0
     Snow Water Equivalent: 0
     Tree Line Elevation: 5000
     Interception Capacity: 0.0
     Ground Melt Method: Fixed Value

     End Elevation Band:

     Base Temperature: 0.0
     Snow vs Rain Temperature: {p['px']:.3f}
     Dry Melt Rain Rate Limit: 2.5
     Cold Content ATI Snow Rate Limit: 5.0
     Cold Content ATI Decay Factor: 0.5
     Melt Rate ATI Decay Factor: 0.98
     Tree Line Elevation: 5000
     Interception Capacity: 0.0
     Liquid Water Holding Capacity: 5
     Ground Melt Method: Fixed Value
     Ground Melt Rate: 0
     Dry Melt Rate Method: ATI Function
     Wet Melt Method: Fixed Value
     Rain Melt Rate: {p['wet']:.3f}

     Melt Rate ATI-Cold Rate Table Name: ATI-Coldrate
     Melt Rate ATI-Melt Rate Table Name: MR_{name}
     End Snow:

     Surface: Simple
     Initial Surface Storage Percent: 0
     Surface Storage Capacity: 2.0
     Surface Albedo: 0.20
     End Surface:

     LossRate: Soil Moisture Account
     Percent Impervious Area: 0.0
     Initial Soil Storage Percent: 50
     Initial Gw1 Storage Percent: 30
     Initial Gw2 Storage Percent: 30
     Soil Maximum Infiltration: {p['infil']:.4f}
     Soil Storage Capacity: {p['soil']:.2f}
     Soil Tension Capacity: {p['soil'] * p['tens']:.2f}
     Soil Maximum Percolation: {p['sperc']:.5f}
     Groundwater 1 Storage Capacity: {p['gw1']:.2f}
     Groundwater 1 Routing Coefficient: {p['gw1k']:.2f}
     Groundwater 1 Maximum Percolation: {p['gw1perc']:.5f}
     Groundwater 2 Storage Capacity: {p['gw2']:.2f}
     Groundwater 2 Routing Coefficient: {p['gw2k']:.2f}
     Groundwater 2 Maximum Percolation: {p['gw2perc']:.5f}

     Transform: Clark
     Clark Method: Specified
     Time of Concentration: {tc:.3f}
     Storage Coefficient: {tc * p['rtc']:.3f}
     Time Area Method: Default

     Baseflow: Linear Reservoir
     Groundwater Layer: 1
     GW-1 Number Reservoirs: 1
     GW-1 Routing Coefficient: {p['bf1']:.2f}
     GW-1 Initial Baseflow: 0.0
     Groundwater Layer: 2
     GW-2 Number Reservoirs: 1
     GW-2 Routing Coefficient: {p['bf2']:.2f}
     GW-2 Initial Baseflow: 0.0
End:
""")
    for _, s in subs.iterrows():
        dn = f"     Downstream: R_{s['sub']}\n" if s.down != "OUTLET" else ""
        t.append(f"\nJunction: J_{s['sub']}\n{STAMP}     Canvas X: {s.out_lon:.5f}\n     Canvas Y: {s.out_lat:.5f}\n{dn}End:\n")
    for _, r in reaches.iterrows():
        k = max(r.travel_h * p["mkm"], 0.2)
        nst = int(np.clip(round(k / (DT_MIN / 60.0)), 1, 30))
        t.append(f"\nReach: {r.reach}\n{STAMP}     Canvas X: {xs[r.to]:.5f}\n     Canvas Y: {ys[r.to]:.5f}\n     From Canvas X: {xs[r.frm]:.5f}\n"
                 f"     From Canvas Y: {ys[r.frm]:.5f}\n     Downstream: J_{r.to}\n\n     Route: Muskingum\n     Initial Variable: Combined Inflow\n"
                 f"     Muskingum K: {k:.3f}\n     Muskingum x: 0.2\n     Muskingum Steps: {nst}\n     Channel Loss: None\nEnd:\n")
    t.append("\nBasin Schematic Properties:\n     Extent Method: Elements\n     Buffer: 0\n     Draw Icons: Yes\n     Draw Icon Labels: Name\nEnd:\n")
    return "".join(t)


def met_text(name, pf, basins, etc):
    t = [f"Meteorology: {name}\n{STAMP}     Version: 4.13\n     Unit System: Metric\n     Set Missing Data to Default: Yes\n"
         "     Precipitation Method: Specified Average\n     Air Temperature Method: Gage\n     Atmospheric Pressure Method: None\n"
         "     Dew Point Method: None\n     Wind Speed Method: None\n     Shortwave Radiation Method: None\n     Longwave Radiation Method: None\n"
         "     Snowmelt Method: None\n     Evapotranspiration Method: Monthly Evaporation\n"]
    t += [f"     Use Basin Model: {b}\n" for b in basins]
    t.append(f"End:\n\nPrecip Method Parameters: Specified Average\n{STAMP}     Allow Depth Override: No\nEnd:\n\n"
             f"Air Temperature Method Parameters: Gage\n{STAMP}End:\n\nEvapotranspiration Method Parameters: Monthly Evaporation\n{STAMP}End:\n")
    for _, u in units.iterrows():
        pe = "".join(f"     Pan Evaporation: {pet.loc[u.unit].iloc[m]:.2f}\n" for m in range(12))
        co = "".join(f"     Evapotranspiration Coefficient: {etc:.3f}\n" for m in range(12))
        t.append(f"\nSubbasin: {u.unit}\n{STAMP}     Gage: P_{u.unit}_F{int(round(pf * 100)):03d}\n\n     Begin Air Temperature: Gage\n     Lapse Rate Method: None\n"
                 f"     End Lapse Rate Method:\n     Temperature Gage Name: T_{u.unit}\n     End Air Temperature: \n\n     Begin Et: Monthly Evaporation\n{pe}{co}     End Et:\nEnd:\n")
    return "".join(t)


def gage_text(proj):
    t = [f"Gage Manager: {proj}\n     Gage Manager: {proj}\n     Version: 4.13\n     Filepath Separator: \\\nEnd: \n"]
    var = "     Variant: Variant-1\n       Start Time: 1 January 2010, 00:00\n       End Time: 30 December 2023, 24:00\n     End Variant: Variant-1\nEnd: \n"
    for _, u in units.iterrows():
        for pf in PFS:
            f = f"F{int(round(pf * 100)):03d}"
            t.append(f"\nGage: P_{u.unit}_{f}\n     Gage: P_{u.unit}_{f}\n     Gage Type: Precipitation\n{STAMP}     Data Source Type: External DSS\n"
                     f"     Filename: forcing.dss\n     Pathname: /NARYN/{u.unit}/PRECIP-INC//1DAY/{f}/\n{var}")
        t.append(f"\nGage: T_{u.unit}\n     Gage: T_{u.unit}\n     Gage Type: Temperature\n{STAMP}     Elevation Units: Meters\n     Elevation: {u.elev_mean:.1f}\n"
                 f"     Data Source Type: External DSS\n     Filename: forcing.dss\n     Pathname: /NARYN/{u.unit}/TEMPERATURE//6HOUR/ERA5L/\n{var}")
    return "".join(t)


def build(P, variants, proj="naryn"):
    """variants: list of parameter dicts. Returns the list of run names."""
    P = pathlib.Path(P); P.mkdir(parents=True, exist_ok=True)
    for f in list(P.glob("*.basin")) + list(P.glob("*.met")) + list(P.glob("RUN_*.dss")) + list(P.glob("*.log")) + list(P.glob("*.out")):
        f.unlink()
    hms = [f"Project: {proj}\n     Description: Naryn sub-basin of the Bukhtarma system\n     Version: 4.13\n     Filepath Separator: \\\n     DSS File Name: {proj}.dss\nEnd:\n"]
    run = []; pd_ = [f"Paired Data Manager: {proj}\n     Version: 4.13\n     Filepath Separator: \\\nEnd:\n"]
    pd_.append(f"\nTable: ATI-Coldrate\n     Table Type: ATI-Cold Rate\n{STAMP}     X-Units: DEGC-D\n     Y-Units: MM/DEG-D\n     Use External DSS File: NO\n"
               f"     DSS File: {proj}.dss\n     Pathname: //ATI-Coldrate/ATI-COLDRATE///TABLE/\n     Interpolation: Linear Interpolation\nEnd:\n")
    tables = [("ATI-Coldrate", "ATI-COLDRATE", [0.0, 300.0], [0.5, 0.9])]
    names = []; mets = {}
    for i, p in enumerate(variants):
        b = f"V{i:03d}"; names.append(b)
        (P / f"{b}.basin").write_text(basin_text(b, p).replace("\n", "\r\n"))
        hms.append(f"\nBasin: {b}\n     Filename: {b}.basin\n     Description: \n{STAMP[:-9]}\nEnd:\n")
        pd_.append(f"\nTable: MR_{b}\n     Table Type: ATI-Melt Rate\n{STAMP}     X-Units: DEGC-D\n     Y-Units: MM/DEG-D\n     Use External DSS File: NO\n"
                   f"     DSS File: {proj}.dss\n     Pathname: //MR_{b}/ATI-MELTRATE///TABLE/\n     Interpolation: Linear Interpolation\nEnd:\n")
        tables.append((f"MR_{b}", "ATI-MELTRATE", [0.0, 50.0, 150.0, 1000.0], [p["mr0"], p["mr0"] + 0.5 * (p["mr1"] - p["mr0"]), p["mr1"], p["mr1"]]))
        m = f"M{i:03d}"
        (P / f"{m}.met").write_text(met_text(m, p["pf"], [b], p["etc"]).replace("\n", "\r\n"))
        hms.append(f"\nPrecipitation: {m}\n     Filename: {m}.met\n     Description: \n{STAMP[:-9]}\nEnd:\n")
        run.append(f"Run: RUN_{b}\n     Default Description: Yes\n     Log File: RUN_{b}.log\n     DSS File: RUN_{b}.dss\n     Is Save Spatial Results: No\n{STAMP}"
                   f"     Basin: {b}\n     Precip: {m}\n     Control: C1\n     Time-Series Output: Save All\n     Time Series Results Manager Start:\n     Time Series Results Manager End:\nEnd:\n\n")
    hms.append("\nControl: C1\n     FileName: C1.control\n     Description: \nEnd:\n")
    (P / f"{proj}.hms").write_text("".join(hms).replace("\n", "\r\n"))
    (P / f"{proj}.run").write_text("".join(run).replace("\n", "\r\n"))
    (P / f"{proj}.pdata").write_text("".join(pd_).replace("\n", "\r\n"))
    (P / f"{proj}.gage").write_text(gage_text(proj).replace("\n", "\r\n"))
    sd, ed = START, END
    (P / "C1.control").write_text(f"Control: C1\n{STAMP}     Version: 4.13\n     Start Date: {sd}\n     Start Time: 00:00\n     End Date: {ed}\n     End Time: 00:00\n     Time Interval: {DT_MIN}\nEnd:\n".replace("\n", "\r\n"))
    json.dump(tables, open(P / "tables.json", "w"))
    return [f"RUN_{b}" for b in names]


FORCING_SCRIPT = r'''
from hec.heclib.dss import HecDss
from hec.io import TimeSeriesContainer
from hec.heclib.util import HecTime
import os
feed = "%(feed)s"; pfs = %(pfs)s
d = HecDss.open("%(proj)s/forcing.dss", 7)
def put(path, t0, step, vals, units, typ):
    t = TimeSeriesContainer(); t.fullName = path
    st = HecTime(t0[0], t0[1]); n = len(vals)
    t.times = [st.value() + i * step for i in range(n)]; t.values = vals; t.numberValues = n
    t.interval = step; t.units = units; t.type = typ; t.startTime = t.times[0]; t.endTime = t.times[-1]
    d.put(t)
for f in sorted(os.listdir(feed)):
    u = f[2:-4]
    if f.startswith("P_"):
        v = [float(l.strip().split(",")[1]) for l in open(os.path.join(feed, f)) if l.strip()]
        for pf in pfs:
            put("/NARYN/%%s/PRECIP-INC/01JAN2010/1DAY/F%%03d/" %% (u, int(round(pf * 100))), ("01Jan2010", "2400"), 1440, [x * pf for x in v], "MM", "PER-CUM")
    else:
        v = [float(l.strip()) for l in open(os.path.join(feed, f)) if l.strip()]
        put("/NARYN/%%s/TEMPERATURE/01JAN2010/6HOUR/ERA5L/" %% u, ("01Jan2010", "0600"), 360, v, "DEG C", "PER-AVER")
d.done()
print "FORCING_OK"
'''

RUN_SCRIPT = r'''
from hms.model.JythonHms import *
from hec.heclib.dss import HecDss
from hec.io import PairedDataContainer
import json, os
proj = "%(proj)s"; name = "%(name)s"; runs = %(runs)s; elems = %(elems)s; cparts = %(cparts)s
tabs = json.load(open(proj + "/tables.json"))
d = HecDss.open(proj + "/" + name + ".dss", 7)
for tn, c, x, y in tabs:
    p = PairedDataContainer(); p.fullName = "//%%s/%%s///TABLE/" %% (tn, c)
    p.xOrdinates = x; p.yOrdinates = [y]; p.numberCurves = 1; p.numberOrdinates = len(x)
    p.xunits = "DEGC-D"; p.yunits = "MM/DEG-D"; p.xtype = "Linear"; p.ytype = "Linear"
    d.put(p)
d.done()
OpenProject(name, proj)
for r in runs:
    try:
        ComputeRun(r)
    except:
        print "RUN_FAILED", r
        continue
    f = proj + "/" + r + ".dss"
    if not os.path.exists(f):
        print "NO_DSS", r; continue
    d = HecDss.open(f)
    out = open(proj + "/" + r + ".csv", "w")
    for pth in d.getCatalogedPathnames(True):
        parts = pth.split("/")
        if parts[3] in cparts and (parts[2] in elems or parts[3] in %(allparts)s):
            ts = d.get(pth, True)
            out.write("%%s,%%s,%%d,%%d,%%s\n" %% (parts[2], parts[3], ts.times[0], ts.interval, " ".join(["%%.4g" %% v for v in ts.values])))
    out.close(); d.done()
    if %(cleanup)s:
        os.remove(f)
    print "RUN_DONE", r
Exit(0)
'''


def jython(script_text, tag, timeout=3000):
    sp = pathlib.Path(f"/home/claude/work2/hms/{tag}.script"); sp.write_text(script_text)
    t0 = time.time()
    p = subprocess.run(["xvfb-run", "-a", "bash", "./hec-hms.sh", "-script", str(sp)], cwd=HMS, capture_output=True, text=True, timeout=timeout)
    txt = p.stdout + p.stderr
    keep = [l for l in txt.splitlines() if l.startswith(("RUN_", "NO_DSS", "FORCING_OK", "ERROR", "WARNING 4", "NOTE 4")) or "rror" in l[:60]]
    return keep, round(time.time() - t0, 1), txt


def write_forcing(P):
    return jython(FORCING_SCRIPT % dict(feed=str(FO / "dss_feed"), pfs=PFS, proj=str(P)), "forcing")


def run(P, runs, elems=("J_SB03", "J_SB01"), cparts=("FLOW",), allparts=(), cleanup=True, proj="naryn", timeout=3000):
    return jython(RUN_SCRIPT % dict(proj=str(P), name=proj, runs=list(runs), elems=list(elems), cparts=list(cparts), allparts=list(allparts),
                                    cleanup="True" if cleanup else "False"), "run", timeout)


def read_csv(P, run_name):
    """Exported series -> dict[(element, cpart)] = daily-mean pandas Series."""
    out = {}
    f = pathlib.Path(P) / f"{run_name}.csv"
    if not f.exists():
        return out
    for line in open(f):
        el, c, t0, itv, vals = line.rstrip("\n").split(",", 4)
        v = np.array(vals.split(), float); v[np.abs(v) > 1e30] = np.nan
        t = pd.Timestamp("1899-12-31") + pd.to_timedelta(int(t0) + np.arange(len(v)) * int(itv), unit="m")
        s = pd.Series(v, index=t - pd.Timedelta(minutes=int(itv)))          # label by start of interval
        key = (el, c)
        out[key] = pd.concat([out[key], s]) if key in out else s
    return {k: s.sort_index().resample("1D").mean() for k, s in out.items()}
