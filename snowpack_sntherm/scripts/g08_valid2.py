import numpy as np, pandas as pd, xarray as xr
from xgboost import XGBRegressor
nse=lambda o,s:1-((np.asarray(o)-np.asarray(s))**2).sum()/((np.asarray(o)-np.mean(o))**2).sum()
def kge(o,s):
    o,s=np.asarray(o),np.asarray(s); r=np.corrcoef(o,s)[0,1]; return 1-np.sqrt((r-1)**2+(s.std()/o.std()-1)**2+(s.mean()/o.mean()-1)**2)
A=1349.6
q=pd.read_csv('discharge_corr.csv',index_col=0,parse_dates=True)
Q={'исходный':q.Q_yub*86400/(A*1e3),'исправленный':q.Q_yub_corr*86400/(A*1e3)}
B={'сетка, осадки ERA5':pd.read_csv('basin_daily.csv',index_col=0,parse_dates=True),
   'сетка, осадки ×0,68':pd.read_csv('basin_daily_grid_p068.csv',index_col=0,parse_dates=True)}
z=pd.read_csv('/home/claude/work/daily/sntherm_base.csv',parse_dates=['date']); zw={'zone1':0.2606,'zone2':0.5451,'zone3':0.1943}
zs=z.assign(sw=z.swe_mm*z.zone.map(zw)).groupby('date').sw.sum()
T=pd.read_csv('/mnt/user-data/uploads/nirm2/naryn_v2/data/era5land_zones_daily_yub_v2.csv',parse_dates=['date'])
era=T.assign(sw=T.SWE_mm*T.zone.map(zw)).groupby('date').sw.sum()
src={'ERA5-Land SWE':era,'SNTHERM 3 зоны':zs,**{k:v.swe for k,v in B.items()}}
# ---- seasonal volume (Apr-Jun) from SWE on 1 Apr, LOYO 2011-2022
rows=[];tab=[]
for qn,qq in Q.items():
    for sn,s in src.items():
        V=pd.DataFrame([(y,qq[f'{y}-04-01':f'{y}-06-30'].mean()*91,s.get(pd.Timestamp(f'{y}-04-01'))) for y in range(2011,2023)],columns=['y','vol','swe']).set_index('y').dropna()
        pr=np.array([np.polyval(np.polyfit(V.drop(y).swe,V.drop(y).vol,1),V.loc[y,'swe']) for y in V.index])
        rows.append((qn,sn,round(np.corrcoef(V.swe,V.vol)[0,1],2),round(nse(V.vol,pr),2),round(np.mean(abs(pr-V.vol)/V.vol)*100)))
        if qn=='исправленный': tab.append(V.swe.rename(sn))
    tab.append(V.vol.rename('сток_апр_июн_'+qn))
R=pd.DataFrame(rows,columns=['сток','снег 1 апреля','r','NSE_LOYO','MAPE%']); print(R.to_string(index=False)); R.to_csv('v2_volume.csv',index=False)
pd.concat(tab,axis=1).round(1).to_csv('v2_volume_table.csv')
# ---- lead-time daily forecasts, train 2011-06..2018, test 2019..2023-05 (corrected Q)
qq=Q['исправленный']; b=B['сетка, осадки ×0,68']
met=T.assign(w=T.zone.map(zw)); M=met.assign(**{k:met[k]*met.w for k in ['T_mean_C','precip_mm','snowfall_mm']}).groupby('date')[['T_mean_C','precip_mm','snowfall_mm']].sum()
X0=M.reindex(b.index).copy(); doy=b.index.dayofyear
for v in ['T_mean_C','precip_mm']:
    for k in [7,30,90]: X0[f'{v}_{k}']=X0[v].rolling(k).mean()
X0['ds']=np.sin(2*np.pi*doy/365.25); X0['dc']=np.cos(2*np.pi*doy/365.25)
X0['q0']=qq.reindex(b.index); X0['q7']=X0.q0.rolling(7).mean()
sets={'метео + Q сегодня':X0,
      '+ ERA5-Land SWE':X0.assign(swe=era.reindex(b.index)),
      '+ SNTHERM 3 зоны':X0.assign(swe=zs.reindex(b.index)),
      '+ SNTHERM сетка':X0.assign(swe=b.swe,melt7=b['melt'].rolling(7).mean(),inp30=b.input.rolling(30).mean())}
out=[]
for L in [1,7,14,30]:
    y=qq.shift(-L).reindex(b.index)
    for nm,X in sets.items():
        d=X.join(y.rename('y')).dropna(); tr=d.loc['2011-06-01':'2018-12-31']; te=d.loc['2019-01-01':'2023-05-19']
        p=np.zeros(len(te))
        for sd in range(3):
            m=XGBRegressor(n_estimators=400,learning_rate=0.03,max_depth=4,subsample=0.8,colsample_bytree=0.8,random_state=sd).fit(tr.drop(columns='y'),np.log1p(tr.y))
            p+=np.expm1(m.predict(te.drop(columns='y')))/3
        mam=te.index.month.isin([3,4,5,6])
        out.append((L,nm,round(nse(te.y,p),2),round(kge(te.y,p),2),round(nse(te.y[mam],p[mam]),2)))
Lt=pd.DataFrame(out,columns=['сут','признаки','NSE','KGE','NSE_мар-июн']); Lt.to_csv('v2_leadtime.csv',index=False)
print(Lt.pivot(index='признаки',columns='сут',values='NSE').to_string()); print(Lt.pivot(index='признаки',columns='сут',values='NSE_мар-июн').to_string())
