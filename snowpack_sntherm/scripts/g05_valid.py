import numpy as np, pandas as pd
from scipy.optimize import minimize
from xgboost import XGBRegressor
nse=lambda o,s:1-((o-s)**2).sum()/((o-o.mean())**2).sum()
def kge(o,s):
    r=np.corrcoef(o,s)[0,1]; return 1-np.sqrt((r-1)**2+(s.std()/o.std()-1)**2+(s.mean()/o.mean()-1)**2)
b=pd.read_csv('basin_daily.csv',index_col=0,parse_dates=True)
q=pd.read_csv('/mnt/user-data/uploads/nirm2/naryn_v2/data/discharge_clean.csv',index_col=0,parse_dates=True).Q_yub
A=1349.6; qmm=q*86400/(A*1e3)              # m3/s -> mm/day
# old 3-zone SNTHERM for comparison
z=pd.read_csv('/home/claude/work/daily/sntherm_base.csv',parse_dates=['date'])
zw={'zone1':0.2606,'zone2':0.5451,'zone3':0.1943}
zs=z.assign(sw=z.swe_mm*z.zone.map(zw)).groupby('date').sw.sum()
import os
if os.environ.get('POST'):
    CAL=slice('2019-09-01','2021-08-31'); VAL=slice('2021-09-01','2022-08-31'); TST=slice('2022-09-01','2023-05-19')
else:
    CAL=slice('2015-09-01','2019-12-31'); VAL=slice('2020-01-01','2020-12-31'); TST=slice('2021-01-01','2023-05-19')
# ---- 1. conceptual link: basin input -> soil bucket with ET -> two linear reservoirs -> Q at Yubileynoe
def sim(p,inp,pet):
    smax,kf,ks,fr,c=p; S=smax*.5; F=Q2=0; out=[]
    for i,e in zip(inp,pet):
        S+=i; ex=max(S-smax,0); S-=ex; et=min(S,e*S/smax); S-=et
        perc=c*S; S-=perc
        F+= (ex+perc)*fr; Q2+=(ex+perc)*(1-fr)
        qf=F/kf; qs=Q2/ks; F-=qf; Q2-=qs; out.append(qf+qs)
    return np.array(out)
ds=__import__('xarray').open_dataset('/mnt/user-data/uploads/nirm2/naryn_v2/data/era5land_zones_daily_yub_v2.csv'.replace('zones_daily_yub_v2.csv','daily_grid_v2.nc'))
T=pd.read_csv('/mnt/user-data/uploads/nirm2/naryn_v2/data/era5land_zones_daily_yub_v2.csv',parse_dates=['date'])
Tm=T.groupby('date').T_mean_C.mean().reindex(b.index).interpolate()
doy=b.index.dayofyear; pet=np.clip(0.408*(Tm+5)/100*(1+0.5*np.sin(2*np.pi*(doy-80)/365)),0,None).values*3  # Oudin-like proxy
inp=b.input.values; idx=b.index
def loss(p):
    if min(p)<=0 or p[3]>=1 or p[4]>=0.5 or p[2]>400 or p[1]>60: return 9
    s=pd.Series(sim(p,inp,pet),idx); o=qmm[CAL].dropna(); ss=s.reindex(o.index)
    return -(0.5*nse(o,ss)+0.5*kge(o,ss))
best=min((minimize(loss,x0,method='Nelder-Mead',options={'maxiter':600}) for x0 in [[150,3,60,.6,.02],[300,8,120,.4,.05],[80,2,30,.7,.01]]),key=lambda r:r.fun)
Qs=pd.Series(sim(best.x,inp,pet),idx)
rows=[]
for nm,sl in [('калибровка 2015-09–2019',CAL),('проверка 2020',VAL),('тест 2021–2023-05',TST)]:
    o=qmm[sl].dropna(); s=Qs.reindex(o.index)
    rows.append(('SNTHERM-сетка → резервуары',nm,round(nse(o,s),2),round(kge(o,s),2),round(np.corrcoef(o,s)[0,1],2),round(100*(s.sum()-o.sum())/o.sum(),0)))
print(pd.DataFrame(rows,columns=['модель','период','NSE','KGE','r','PBIAS%']).to_string()); print('params',best.x.round(3))
Qs.to_csv('qsim_conceptual.csv')
# ---- 2. seasonal volume forecast: SWE on 1 Mar / 1 Apr -> Apr–Jun runoff volume (leave-one-year-out)
yrs=range(2011,2023); V=[]
for y in yrs:
    vol=qmm[f'{y}-04-01':f'{y}-06-30']
    if vol.count()<80: continue
    era=T[T.date==f'{y}-03-01'].assign(w=lambda d:d.zone.map(zw)); 
    V.append(dict(y=y,vol=vol.mean()*91,grid_mar=b.swe.get(pd.Timestamp(f'{y}-03-01')),grid_apr=b.swe.get(pd.Timestamp(f'{y}-04-01')),
                  zone_mar=zs.get(pd.Timestamp(f'{y}-03-01')),era_mar=(era.SWE_mm*era.w).sum()))
V=pd.DataFrame(V).set_index('y'); res={}
for f in ['grid_mar','grid_apr','zone_mar','era_mar']:
    pr=[]
    for y in V.index:
        tr=V.drop(y); k=np.polyfit(tr[f],tr.vol,1); pr.append(np.polyval(k,V.loc[y,f]))
    pr=np.array(pr); res[f]=(round(np.corrcoef(V[f],V.vol)[0,1],2),round(nse(V.vol.values,pr),2),round(np.mean(np.abs(pr-V.vol)/V.vol)*100,0))
for a_,b_ in [(2011,2018),(2019,2022)]:
    v=V.loc[a_:b_]; print(a_,b_,'r grid_apr',round(np.corrcoef(v.grid_apr,v.vol)[0,1],2),'mean vol',round(v.vol.mean()),'mean swe',round(v.grid_apr.mean()))
print('объём апр–июн (мм), LOYO: r, NSE, MAPE%'); print(pd.DataFrame(res,index=['r','NSE_LOYO','MAPE%']).T.to_string()); print(V.round(0).to_string())
V.to_csv('volume_table.csv')
# ---- 3. lead-time forecasts at the station (no future weather): XGBoost
met=T.assign(w=T.zone.map(zw))
M=met.assign(**{k:met[k]*met.w for k in ['T_mean_C','precip_mm','snowfall_mm','solar_rad_MJm2']}).groupby('date')[['T_mean_C','precip_mm','snowfall_mm','solar_rad_MJm2']].sum()
X0=pd.DataFrame(index=b.index); X0=X0.join(M)
for v in ['T_mean_C','precip_mm']:
    for k in [7,30,90]: X0[f'{v}_{k}']=X0[v].rolling(k).mean()
X0['doy_s']=np.sin(2*np.pi*doy/365.25); X0['doy_c']=np.cos(2*np.pi*doy/365.25)
X0['q_now']=qmm.reindex(b.index); X0['q_7']=X0.q_now.rolling(7).mean()
Xg=X0.copy(); Xg['swe']=b.swe; Xg['melt7']=b['melt'].rolling(7).mean(); Xg['inp30']=b.input.rolling(30).mean()
cs=pd.read_csv('daily_cells.csv',parse_dates=['date']).pivot(index='date',columns='cell',values='swe')
Xg['swe_hi']=cs[[k for k in cs.columns if k in ('c00','c01','c03','c04','c05','c06','c07','c25')]].mean(axis=1); Xg['swe_lo']=cs[['c08','c09','c10','c14','c15','c16']].mean(axis=1)
Xz=X0.copy(); Xz['swe']=zs.reindex(b.index)
out=[]
for L in [1,7,14,30]:
    y=qmm.shift(-L).reindex(b.index)
    for nm,X in [('метео + Q сегодня',X0),('+ SNTHERM 3 зоны',Xz),('+ SNTHERM сетка',Xg)]:
        d=X.join(y.rename('y')).dropna()
        tr=d.loc['2011-06-01':'2020-12-31']; te=d.loc[TST]
        m=XGBRegressor(n_estimators=400,learning_rate=0.03,max_depth=4,subsample=0.8,colsample_bytree=0.8,random_state=0).fit(tr.drop(columns='y'),np.log1p(tr.y))
        p=np.expm1(m.predict(te.drop(columns='y')))
        out.append((L,nm,round(nse(te.y,p),2),round(kge(te.y,p),2)))
L=pd.DataFrame(out,columns=['заблаговременность_сут','признаки','NSE','KGE']); print(L.pivot(index='признаки',columns='заблаговременность_сут',values='NSE').to_string()); L.to_csv('leadtime.csv',index=False)
