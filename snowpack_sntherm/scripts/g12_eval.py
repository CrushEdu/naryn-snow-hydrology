import numpy as np, pandas as pd, xarray as xr, os, json
c=pd.read_csv('cells.csv').set_index('id'); w=c.w/c.w.sum()
zw=pd.read_csv('zones_yub.csv').set_index('zone').w
ds=xr.open_dataset('/mnt/user-data/uploads/nirm2/naryn_v2/data/era5land_daily_grid_v2.nc')
def grid(tag): return pd.read_csv(f'daily_cells{tag}.csv',parse_dates=['date']).pivot(index='date',columns='cell',values='swe')
def zones(tag):
    z=pd.read_csv(f'daily_cells{tag}.csv',parse_dates=['date']).pivot(index='date',columns='cell',values='swe')
    return pd.DataFrame({i:z['y'+r.zone] for i,r in c.iterrows()})
C={'C0':pd.DataFrame({i:ds.SWE_mm.sel(latitude=r.lat,longitude=r.lon,method='nearest').to_series() for i,r in c.iterrows()}),
   'C1':zones('_zones_p100'),'C2':grid(''),'C3':zones('_zones_p068'),'C4':grid('_grid_p068')}
for t,k in [('_grid_p055','C4 (×0,55)'),('_grid_p080','C4 (×0,80)')]:
    if os.path.exists(f'daily_cells{t}.csv'): C[k]=grid(t)
def offdate(x,thr):
    out={}
    for y in range(2011,2024):
        v=x[f'{y}-02-01':f'{y}-07-31'].rolling(7,center=True,min_periods=3).mean()
        b=(v<thr).astype(int); run=b[::-1].rolling(14,min_periods=1).min()[::-1]; d=run[run==1].index
        out[y]=d[0].dayofyear if len(d) else np.nan
    return pd.Series(out)
def evaluate(S,X,swe_thr=5,scf_thr=0.5,mask=None):
    cells=list(c.index); mod=pd.DataFrame({i:offdate(S[i],scf_thr) for i in cells})
    sim=pd.DataFrame({i:offdate(X[i],swe_thr) for i in cells})
    if mask is not None: sim=sim.where(~mask)
    d=(sim-mod)
    sca_s=(X[cells].reindex(S.index)>swe_thr).astype(float).mul(w).sum(axis=1); sca_m=S[cells].mul(w).sum(axis=1)
    ok=(S.cloud_frac<0.3)&S.index.month.isin([11,12,1,2,3,4,5,6])&X[cells].reindex(S.index).notna().all(axis=1)
    bm=offdate(sca_m,0.5); bs=offdate(sca_s,0.5)
    return dict(bias=d.stack().mean(),mae=d.stack().abs().mean(),rmse=np.sqrt((d.stack()**2).mean()),r_space=np.corrcoef(sim.mean(),mod.mean())[0,1],
                r_sca=np.corrcoef(sca_s[ok],sca_m[ok])[0,1],mae_sca=(sca_s[ok]-sca_m[ok]).abs().mean(),bias_sca=(sca_s[ok]-sca_m[ok]).mean(),n=int(ok.sum())), (bs-bm), d
S=pd.read_csv('modis_scf_cells.csv',index_col=0,parse_dates=True)
res={};season={};cellerr={}
for k,X in C.items():
    m,bs,d=evaluate(S,X); res[k]=m; season[k]=bs; cellerr[k]=d
R=pd.DataFrame(res).T; R.to_csv('art_metrics.csv'); print(R.round(3).to_string())
pd.DataFrame(season).to_csv('art_season_basin_meltout_err.csv'); print(pd.DataFrame(season).round(0).to_string())
# factorial decomposition on each metric
f={m:{'дискретизация':((R.loc['C2',m]-R.loc['C1',m])+(R.loc['C4',m]-R.loc['C3',m]))/2,
      'коррекция осадков':((R.loc['C3',m]-R.loc['C1',m])+(R.loc['C4',m]-R.loc['C2',m]))/2,
      'взаимодействие':((R.loc['C4',m]-R.loc['C3',m])-(R.loc['C2',m]-R.loc['C1',m]))/2} for m in ['bias','mae','r_sca','mae_sca','r_space']}
F=pd.DataFrame(f); F.to_csv('art_factorial.csv'); print(F.round(3).to_string())
# per-season MAE across cells for C1..C4
ps=pd.DataFrame({k:cellerr[k].abs().mean(axis=1) for k in ['C0','C1','C2','C3','C4']}); ps.to_csv('art_season_cell_mae.csv'); print(ps.round(1).to_string())
# sensitivity of C4 bias to evaluation thresholds
sens=[]
S40=pd.read_csv('modis_scf_cells_ndsi40.csv',index_col=0,parse_dates=True)
for nm,SS,st,ct in [('base: SWE>5, SCF<0,5, NDSI≥0,1',S,5,.5),('SWE>1 мм',S,1,.5),('SWE>20 мм',S,20,.5),('SCF<0,3',S,5,.3),('SCF<0,7',S,5,.7),('NDSI≥0,4',S40,5,.5)]:
    for k in ['C0','C2','C4']:
        m,_,_=evaluate(SS,C[k],st,ct); sens.append((nm,k,round(m['bias'],1),round(m['mae'],1),round(m['r_sca'],3)))
SE=pd.DataFrame(sens,columns=['порог','конф','bias','mae','r_sca']); SE.to_csv('art_threshold_sens.csv',index=False); print(SE.pivot(index='порог',columns='конф',values='bias').to_string())
# substitution influence on C4
l=pd.read_csv('/home/claude/work/runs/grid_p068/runlog.csv'); bad=l[l.n_in!=l.n_out]
mask=pd.DataFrame(False,index=range(2011,2024),columns=c.index)
for _,b in bad.iterrows(): mask.loc[int(b.season),b.cell]=True
m2,_,_=evaluate(S,C['C4'],mask=mask); print('C4 without substituted:',{k:round(v,3) for k,v in m2.items()},'n substituted',len(bad))
json.dump({'C4_nosub':m2,'n_sub':len(bad)},open('art_sub.json','w'),default=float)
