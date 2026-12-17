import numpy as np, pandas as pd, xarray as xr, pathlib
c=pd.read_csv('cells.csv'); ds=xr.open_dataset('/mnt/user-data/uploads/nirm2/naryn_v2/data/era5land_daily_grid_v2.nc')
O=pathlib.Path('forcing'); O.mkdir(exist_ok=True)
Z={z:pd.read_pickle(f'/home/claude/work/forcing/hourly_{z}.pkl') for z in ['zone1','zone2','zone3']}
rows=[]
for _,r in c.iterrows():
    h=Z[r.zone].copy(); day=h.index.normalize()
    p=ds.sel(latitude=r.lat,longitude=r.lon,method='nearest').to_dataframe()
    dz=r.z_bas-r.z_cell; dT=-0.0065*dz
    hd=h.groupby(day).agg({'T':'mean','Td':'mean','tp':'sum','sf':'sum','sw':'mean','lw':'mean'})
    tgtT=p.T_mean_C+273.15+dT; tgtTd=p.Td_C+273.15+dT
    h['T']=h['T']+day.map(tgtT-hd['T']).values
    h['Td']=np.minimum(h['Td']+day.map(tgtTd-hd['Td']).values,h['T'])
    h['P']=h['P']*np.exp(-dz/8000)
    for v,t in [('tp',p.precip_mm/1000),('sf',p.snowfall_mm/1000)]:
        f=(t/hd[v].where(hd[v]>0)).reindex(hd.index)
        fx=day.map(f).values; uni=day.map(t/24).values
        h[v]=np.where(np.isfinite(fx),h[v].values*fx,uni)
    h['sf']=np.minimum(h.sf,h.tp)
    # rain/snow re-split if lapse shifts temperature: colder cell gets more snow (ramp 0..2 C)
    h['sw']=h.sw*day.map((p.solar_rad_MJm2*1e6/86400)/hd.sw.where(hd.sw>0)).fillna(1).values
    h['lw']=h.lw*day.map((p.thermal_rad_MJm2*1e6/86400)/hd.lw).fillna(1).values
    mag=lambda x:6.112*np.exp(17.62*x/(243.12+x))
    h['RH']=(100*mag(h.Td-273.15)/mag(h['T']-273.15)).clip(5,100)
    h=h.dropna(subset=['T','tp']); h.to_pickle(O/f"hourly_{r.id}.pkl")
    rows.append((r.id,round(h['T'].mean()-273.15,2),round(h.tp.sum()*1000/14,0),round(h.sf.sum()*1000/14,0),round(dT,2)))
print(pd.DataFrame(rows,columns=['id','T','P_mm_yr','SF','dT_lapse']).to_string())
