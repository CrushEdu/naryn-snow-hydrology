import numpy as np, pandas as pd, xarray as xr, rasterio, json, sys
sys.path.insert(0,'/mnt/user-data/uploads/nirm2/naryn_v2/scripts')
D='/mnt/user-data/uploads/nirm2/naryn_v2/data/'
with rasterio.open('/mnt/user-data/uploads/nirm2/naryn_dem/naryn_dem.tif') as r: dem,T=r.read(1).astype(float),r.transform
m=np.load(D+'mask_yub.npy').astype(bool)
nr,nc=dem.shape; res=T.a
lat=T.f-(np.arange(nr)+.5)*res; lon=T.c+(np.arange(nc)+.5)*res
pa=(res*111.32)*(res*111.32*np.cos(np.deg2rad(lat)))   # km2 per pixel by row
ilat=np.round(lat*10)/10; ilon=np.round(lon*10)/10
LAT,LON=np.meshgrid(ilat,ilon,indexing='ij'); A=np.broadcast_to(pa[:,None],dem.shape)
df=pd.DataFrame({'lat':LAT.ravel(),'lon':LON.ravel(),'a':A.ravel(),'z':dem.ravel(),'m':m.ravel()})
df=df[np.isfinite(df.z)&(df.z>-100)]
full=df.groupby(['lat','lon']).apply(lambda g:np.average(g.z,weights=g.a)).rename('z_cell')
b=df[df.m].groupby(['lat','lon']).apply(lambda g:pd.Series({'area':g.a.sum(),'z_bas':np.average(g.z,weights=g.a)}))
c=b.join(full).reset_index()
c=c[c.area>=3].copy(); c['w']=c.area/c.area.sum()
c['zone']=np.where(c.z_bas<800,'zone1',np.where(c.z_bas<1500,'zone2','zone3'))
c['id']=[f'c{i:02d}' for i in range(len(c))]
c.to_csv('cells.csv',index=False); print(c.round(2).to_string()); print('n',len(c),'area',c.area.sum(), 'yub total', df[df.m].a.sum())
