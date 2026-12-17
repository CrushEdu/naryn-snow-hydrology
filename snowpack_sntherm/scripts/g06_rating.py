import pandas as pd,numpy as np
q=pd.read_csv('/mnt/user-data/uploads/nirm2/naryn_v2/data/discharge_clean.csv',parse_dates=['date']).set_index('date')
d=q.loc['2011':'2019'].dropna(subset=['Q_yub','H_yub']); d=d[d.Q_yub>0]
k=np.polyfit(d.H_yub,np.log(d.Q_yub),2)
pred=np.exp(np.polyval(k,d.H_yub)); print('fit 2011-19: r2 log',round(np.corrcoef(np.log(d.Q_yub),np.log(pred))[0,1]**2,3),'median abs err %',round(np.median(abs(pred/d.Q_yub-1))*100,1))
q['Q_yub_corr']=q.Q_yub
m=(q.index>='2020-01-01')&q.H_yub.notna()
q.loc[m,'Q_yub_corr']=np.exp(np.polyval(k,q.loc[m,'H_yub']))
q[['Q_yub','Q_yub_corr','H_yub','Q_ulk']].to_csv('discharge_corr.csv')
y=q.loc['2011':'2023-05'].resample('YE')[['Q_yub','Q_yub_corr']].mean().round(1); print(y.to_string())
# water balance for precipitation factor (2011-2019, Budyko-Fu w=2.6, PET Oudin 463 mm)
A=1349.6; Qmm=q.loc['2011':'2019'].Q_yub.mean()*86400*365.25/(A*1e3)
b=pd.read_csv('basin_daily.csv',index_col=0,parse_dates=True)
import xarray as xr
c=pd.read_csv('cells.csv'); ds=xr.open_dataset('/mnt/user-data/uploads/nirm2/naryn_v2/data/era5land_daily_grid_v2.nc')
P=sum(r.w*ds.precip_mm.sel(latitude=r.lat,longitude=r.lon,method='nearest').sel(time=slice('2011','2019')).mean().item()*365.25 for _,r in c.iterrows())
PET=463.
from scipy.optimize import brentq
fu=lambda p,w=2.6:p*(1+PET/p-(1+(PET/p)**w)**(1/w))
pc=brentq(lambda p:p-fu(p)-Qmm,50,3000)
print('Q obs mm/yr',round(Qmm),'P ERA5 mm/yr',round(P),'P needed (Budyko)',round(pc),'factor',round(pc/P,2))
