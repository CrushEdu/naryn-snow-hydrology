import numpy as np, pandas as pd, rasterio, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.colors import ListedColormap
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans'})
with rasterio.open('/mnt/user-data/uploads/nirm2/naryn_dem/naryn_dem.tif') as r: dem,T=r.read(1).astype(float),r.transform
m=np.load('/mnt/user-data/uploads/nirm2/naryn_v2/data/mask_yub.npy').astype(bool)
rows=np.where(m.any(1))[0]; cols=np.where(m.any(0))[0]; r0,r1,c0,c1=rows[0]-60,rows[-1]+60,cols[0]-60,cols[-1]+60
d=dem[r0:r1,c0:c1]; mm=m[r0:r1,c0:c1]
ext=[T.c+c0*T.a,T.c+c1*T.a,T.f-r1*T.a,T.f-r0*T.a]
c=pd.read_csv('cells.csv'); st=pd.DataFrame({'n':['Yubileynoe (11117)'],'lat':[49.209148],'lon':[84.658923]})
f,ax=plt.subplots(1,2,figsize=(13,5.4))
im=ax[0].imshow(np.where(mm,d,np.nan),extent=ext,cmap='terrain',vmin=300,vmax=2900)
ax[0].imshow(np.where(~mm,d,np.nan),extent=ext,cmap='Greys',alpha=.35,vmin=300,vmax=2900)
for _,r in c.iterrows(): ax[0].add_patch(Rectangle((r.lon-.05,r.lat-.05),.1,.1,fill=False,ec='k',lw=.8))
for _,r in c.iterrows(): ax[0].text(r.lon,r.lat,r.id[1:],ha='center',va='center',fontsize=7)
ax[0].contour(np.linspace(ext[0],ext[1],d.shape[1]),np.linspace(ext[3],ext[2],d.shape[0]),mm.astype(float),[0.5],colors='r',linewidths=1.2)
ax[0].plot(st.lon,st.lat,'v',c='r',ms=9); ax[0].text(st.lon[0]+.005,st.lat[0]-.085,'Yubileynoe\ngauge',color='r',fontsize=8,fontweight='bold')
plt.colorbar(im,ax=ax[0],label='elevation (m a.s.l.)'); ax[0].set_title('(a) DEM, basin boundary and the 26 ERA5-Land 0.1° cells'); ax[0].set_xlabel('longitude (°E)'); ax[0].set_ylabel('latitude (°N)')
z=np.where(d<800,1,np.where(d<1500,2,3)).astype(float); z[~mm]=np.nan
ax[1].imshow(z,extent=ext,cmap=ListedColormap(['#a1d99b','#41ab5d','#6a51a3']),vmin=.5,vmax=3.5)
ax[1].contour(np.linspace(ext[0],ext[1],d.shape[1]),np.linspace(ext[3],ext[2],d.shape[0]),mm.astype(float),[0.5],colors='r',linewidths=1.2)
zy=pd.read_csv('zones_yub.csv')
from matplotlib.patches import Patch
ax[1].legend(handles=[Patch(color=cl,label=f'{lb}: {a:.0f} km² ({w*100:.0f}%)') for cl,lb,a,w in zip(['#a1d99b','#41ab5d','#6a51a3'],['< 800 m','800–1500 m','> 1500 m'],zy.area,zy.w)],loc='lower right',fontsize=8)
ax[1].set_title('(b) Three-zone scheme (same basin boundary)'); ax[1].set_xlabel('longitude (°E)')
f.tight_layout(); f.savefig('art/fig1_map.png',dpi=200)
# Fig 2 methodology
f,ax=plt.subplots(figsize=(12,5.2)); ax.set_xlim(0,12); ax.set_ylim(0,5.2); ax.axis('off')
def box(x,y,w,h,t,c): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04',fc=c,ec='#333',lw=1.2)); ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9)
def arr(x1,y1,x2,y2): ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle='->',lw=1.5))
box(0.1,3.7,2.3,1.1,'ERA5-Land\n6-hourly / daily, 0.1°\n2010–2023','#deebf7'); box(0.1,2.2,2.3,1.1,'Copernicus DEM\nGLO-30','#deebf7'); box(0.1,0.6,2.3,1.1,'Kazhydromet discharge\n(water balance only)','#deebf7')
box(3.0,3.7,2.6,1.1,'Hourly forcing\n(disaggregation,\ndaily totals conserved)','#fff2cc'); box(3.0,2.2,2.6,1.1,'Discretization:\n3 zones | 26 cells\n+ T lapse −6.5 K/km','#fff2cc'); box(3.0,0.6,2.6,1.1,'Precipitation correction\nBudyko–Fu: ×0.68\n(range 0.57–0.79)','#fff2cc')
box(6.2,2.2,2.3,1.6,'1-D SNTHERM\nin every zone / cell\nC1–C4, sensitivity,\n+1, +2, +3 K','#e5f5e0')
box(9.1,3.5,2.8,1.2,'Area-weighted aggregation:\nSWE, snow-cover fraction,\nmelt-out date','#fce0d0'); box(9.1,1.7,2.8,1.2,'Evaluation vs MODIS MOD10A1\n(500 m, 4748 days)','#fce0d0'); box(9.1,0.2,2.8,1.1,'Factorial analysis:\ndiscretization × precipitation','#fce0d0')
arr(2.4,4.25,3.0,4.25); arr(2.4,2.75,3.0,2.75); arr(2.4,1.15,3.0,1.15); arr(5.6,4.25,6.2,3.4); arr(5.6,2.75,6.2,3.0); arr(5.6,1.15,6.2,2.5); arr(8.5,3.2,9.1,4.0); arr(8.5,2.9,9.1,2.3); arr(10.5,1.7,10.5,1.3)
box(6.2,0.4,2.3,1.1,'C0: ERA5-Land SWE\n(benchmark)','#f0f0f0'); arr(8.5,0.95,9.1,2.0)
f.tight_layout(); f.savefig('art/fig2_method.png',dpi=200)
