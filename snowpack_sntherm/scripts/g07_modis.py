import numpy as np, pandas as pd, glob, sys
M='/mnt/user-data/uploads/nirm2/modis/'
g=np.load(M+'grid.npz'); lat,lon=g['lat'],g['lon']
c=pd.read_csv('cells.csv')
# basin mask on MODIS pixels: use DEM mask (yub) sampled at pixel centres
import rasterio
with rasterio.open('/mnt/user-data/uploads/nirm2/naryn_dem/naryn_dem.tif') as r: T=r.transform; sh=r.shape
m=np.load('/mnt/user-data/uploads/nirm2/naryn_v2/data/mask_yub.npy')
rr,cc=rasterio.transform.rowcol(T,lon,lat); rr=np.array(rr); cc=np.array(cc)
ok=(rr>=0)&(rr<sh[0])&(cc>=0)&(cc<sh[1]); inb=np.zeros(len(lat),bool); inb[ok]=m[rr[ok],cc[ok]]>0
cell=np.full(len(lat),'',object)
for _,r in c.iterrows(): cell[inb&(np.round(lat,1)==r.lat)&(np.round(lon,1)==r.lon)]=r.id
D=[];A=[]
for f in sorted(glob.glob(M+'ndsi_*.npz')):
    z=np.load(f); D+=list(z['dates']); A.append(z['ndsi'])
A=np.concatenate(A); dates=pd.to_datetime(D)
import os; NT=int(os.environ.get('NDSI','10')); snow=np.where(A<=100,(A>=NT).astype(float),np.nan)          # 0..100 valid NDSI*100, >100 = cloud/night/fill
S=pd.DataFrame(snow[:,inb],index=dates).sort_index()
S=S[~S.index.duplicated()].asfreq('D')
cloud=S.isna().mean(axis=1)
Sf=S.ffill(limit=6)                                           # gap-fill clouds up to 6 days (persistence)
cid=cell[inb]
scf=Sf.T.groupby(cid).mean().T                                # snow-covered fraction per ERA5 cell
scf['basin']=Sf.mean(axis=1)
scf['cloud_frac']=cloud
scf.to_csv('modis_scf_cells.csv' if NT==10 else f'modis_scf_cells_ndsi{NT}.csv'); print('days',len(scf),'pixels in basin',inb.sum(),'mean cloud',round(cloud.mean(),2))
