import numpy as np, pandas as pd, xarray as xr, os
s=pd.read_csv('modis_scf_cells.csv',index_col=0,parse_dates=True)
c=pd.read_csv('cells.csv').set_index('id')
ds=xr.open_dataset('/mnt/user-data/uploads/nirm2/naryn_v2/data/era5land_daily_grid_v2.nc')
era=pd.DataFrame({i:ds.SWE_mm.sel(latitude=r.lat,longitude=r.lon,method='nearest').to_series() for i,r in c.iterrows()})
z=pd.read_csv('/home/claude/work/daily/sntherm_base.csv',parse_dates=['date']).pivot(index='date',columns='zone',values='swe_mm')
zon=pd.DataFrame({i:z[r.zone] for i,r in c.iterrows()})
M={'ERA5-Land SWE':era,'SNTHERM 3 зоны':zon}
for tag,nm in [('','SNTHERM сетка (осадки ERA5)'),('_grid_p068','SNTHERM сетка (осадки ×0,68)')]:
    f=f'daily_cells{tag}.csv'
    if os.path.exists(f): M[nm]=pd.read_csv(f,parse_dates=['date']).pivot(index='date',columns='cell',values='swe')
def offdate(x,thr):
    # first day after 1 Feb when the 7-day mean drops below thr and stays below for 14 days
    out={}
    for y in range(2011,2024):
        v=x[f'{y}-02-01':f'{y}-07-31'].rolling(7,center=True,min_periods=3).mean()
        below=(v<thr).astype(int); run=below[::-1].rolling(14,min_periods=1).min()[::-1]
        d=run[run==1].index
        out[y]=d[0].dayofyear if len(d) else np.nan
    return pd.Series(out)
cells=[i for i in c.index if i in s.columns]
mod=pd.DataFrame({i:offdate(s[i],0.5) for i in cells})
rows=[];maps={}
for nm,X in M.items():
    sim=pd.DataFrame({i:offdate(X[i],5) for i in cells})
    d=(sim-mod).stack().dropna()
    # daily basin snow-cover agreement, Nov-Jun, cloud<30%
    w=c.loc[cells,'w']/c.loc[cells,'w'].sum()
    sca_sim=(X[cells].reindex(s.index)>5).astype(float).mul(w).sum(axis=1)
    sca_mod=s[cells].mul(w).sum(axis=1)
    ok=(s.cloud_frac<0.3)&s.index.month.isin([11,12,1,2,3,4,5,6])&X[cells].reindex(s.index).notna().all(axis=1)
    r=np.corrcoef(sca_sim[ok],sca_mod[ok])[0,1]; mae=(sca_sim[ok]-sca_mod[ok]).abs().mean()
    # spatial: does the model get the order of melt-out across cells right (mean over years)
    rs=np.corrcoef(sim.mean(),mod.mean())[0,1]
    rows.append((nm,round(d.mean(),1),round(d.abs().mean(),1),round(rs,2),round(r,2),round(mae,2),int(ok.sum())))
    maps[nm]=sim.mean()
R=pd.DataFrame(rows,columns=['модель','смещение даты схода, сут','ср. абс. ошибка, сут','r по ячейкам (пространство)','r доли снега в бассейне','MAE доли снега','дней без облаков'])
print(R.to_string(index=False)); R.to_csv('v2_modis.csv',index=False)
pd.DataFrame(maps).assign(MODIS=mod.mean()).to_csv('v2_meltout_cells.csv')
print('MODIS mean melt-out DOY by cell', mod.mean().round(0).describe())
