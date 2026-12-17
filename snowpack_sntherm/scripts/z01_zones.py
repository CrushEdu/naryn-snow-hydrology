# 3-zone configuration on the SAME basin (Yubileynoe, 1350 km2): zone daily = area-weighted ERA5-Land over the zone inside the basin
import numpy as np, pandas as pd, rasterio, pathlib
D='/mnt/user-data/uploads/nirm2/naryn_v2/data/'
with rasterio.open('/mnt/user-data/uploads/nirm2/naryn_dem/naryn_dem.tif') as r: dem,T=r.read(1).astype(float),r.transform
m=np.load(D+'mask_yub.npy').astype(bool); res=T.a
lat=T.f-(np.arange(dem.shape[0])+.5)*res; pa=(res*111.32)**2*np.cos(np.deg2rad(lat))
A=np.broadcast_to(pa[:,None],dem.shape)
z=np.where(dem<800,1,np.where(dem<1500,2,3))
w={k:A[m&(z==k)].sum() for k in (1,2,3)}; tot=sum(w.values())
zinfo=pd.DataFrame({'zone':[f'zone{k}' for k in w],'area':[w[k] for k in w],'w':[w[k]/tot for k in w],
                    'z_mean':[np.average(dem[m&(z==k)],weights=A[m&(z==k)]) for k in w]})
print(zinfo.round(3)); zinfo.to_csv('zones_yub.csv',index=False)
zd=pd.read_csv(D+'era5land_zones_daily_yub_v2.csv',parse_dates=['date'])
O=pathlib.Path('forcing'); 
for k in (1,2,3):
    zn=f'zone{k}'; h=pd.read_pickle(f'/home/claude/work/forcing/hourly_{zn}.pkl').copy(); day=h.index.normalize()
    p=zd[zd.zone==zn].set_index('date')
    hd=h.groupby(day).agg({'T':'mean','Td':'mean','tp':'sum','sf':'sum','sw':'mean','lw':'mean'})
    h['T']=h['T']+day.map(p.T_mean_C+273.15-hd['T']).values
    h['Td']=np.minimum(h['Td']+day.map(p.Td_C+273.15-hd['Td']).values,h['T'])
    for v,t in [('tp',p.precip_mm/1000),('sf',p.snowfall_mm/1000)]:
        f=(t/hd[v].where(hd[v]>0)).reindex(hd.index); fx=day.map(f).values; uni=day.map(t/24).values
        h[v]=np.where(np.isfinite(fx),h[v].values*fx,uni)
    h['sf']=np.minimum(h.sf,h.tp)
    h['sw']=h.sw*day.map((p.solar_rad_MJm2*1e6/86400)/hd.sw.where(hd.sw>0)).fillna(1).values
    h['lw']=h.lw*day.map((p.thermal_rad_MJm2*1e6/86400)/hd.lw).fillna(1).values
    mag=lambda x:6.112*np.exp(17.62*x/(243.12+x)); h['RH']=(100*mag(h.Td-273.15)/mag(h['T']-273.15)).clip(5,100)
    h=h.dropna(subset=['T','tp']); h.to_pickle(O/f'hourly_y{zn}.pkl')
    print(zn,round(h['T'].mean()-273.15,2),round(h.tp.sum()*1000/14))
c=pd.DataFrame({'id':['yzone1','yzone2','yzone3'],'z_bas':zinfo.z_mean,'w':zinfo.w}); c.to_csv('cells_zones.csv',index=False)
