import numpy as np, pandas as pd, xarray as xr, os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, matplotlib.dates as md
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans'})
exec(open('g12_eval.py').read().split("S=pd.read_csv('modis_scf_cells.csv'")[0])   # reuse loaders C, c, w, offdate
S=pd.read_csv('modis_scf_cells.csv',index_col=0,parse_dates=True); cells=list(c.index)
col={'C0':'#7f7f7f','C1':'#fdae6b','C2':'#e6550d','C3':'#6baed6','C4':'#08519c'}
lab={'C0':'C0 ERA5-Land SWE','C1':'C1 3 zones, raw P','C2':'C2 26 cells, raw P','C3':'C3 3 zones, corrected P','C4':'C4 26 cells, corrected P'}
sca={k:(X[cells].reindex(S.index)>5).astype(float).mul(w).sum(axis=1) for k,X in C.items()}
sm=S[cells].mul(w).sum(axis=1); ok=(S.cloud_frac<0.3)
# ---------- Fig 3: seasonal dynamics of basin snow-cover fraction
f,ax=plt.subplots(1,2,figsize=(14,4.8),gridspec_kw={'width_ratios':[1,1.4]})
doy=lambda s:((s.index-pd.to_datetime((s.index.year-(s.index.month<9)).astype(str)+'-09-01')).days)
for k in ['C0','C1','C2','C3','C4']:
    v=sca[k][ok]; g=v.groupby(doy(v)).mean().rolling(9,center=True,min_periods=3).mean(); ax[0].plot(g.index,g.values,c=col[k],label=lab[k],lw=1.6)
g=sm[ok].groupby(doy(sm[ok])).mean().rolling(9,center=True,min_periods=3).mean(); ax[0].plot(g.index,g.values,'k',lw=2.4,label='MODIS')
ax[0].set_xlim(150,320); ax[0].set_xticks([152,182,212,243,273,304]); ax[0].set_xticklabels(['1 Feb','1 Mar','1 Apr','1 May','1 Jun','1 Jul'])
ax[0].set_ylabel('basin snow-covered fraction'); ax[0].set_title('(a) Mean 2011–2023 depletion curve (cloud < 30%)'); ax[0].legend(fontsize=8)
per=slice('2012-02-01','2016-07-31')
for k in ['C0','C2','C4']: ax[1].plot(sca[k][per],c=col[k],lw=1.2,label=lab[k])
ax[1].scatter(sm[per][ok[per]].index,sm[per][ok[per]],s=5,c='k',label='MODIS',zorder=5)
ax[1].set_ylabel('basin snow-covered fraction'); ax[1].set_title('(b) Daily series, 2012–2016 melt seasons'); ax[1].legend(fontsize=8,loc='lower left',ncol=2)
ax[1].set_xlim(pd.Timestamp('2012-02-01'),pd.Timestamp('2016-07-31'))
f.tight_layout(); f.savefig('art/fig3_sca.png',dpi=200)
# ---------- Fig 4: melt-out dates
mod=pd.DataFrame({i:offdate(S[i],0.5) for i in cells})
sim={k:pd.DataFrame({i:offdate(X[i],5) for i in cells}) for k,X in C.items() if k in col}
f,ax=plt.subplots(1,2,figsize=(14,4.8))
for k in ['C0','C1','C2','C3','C4']:
    ax[0].scatter(mod.mean(),sim[k].mean(),s=c.loc[cells,'area']*0.9,c=col[k],label=lab[k],alpha=.85,edgecolor='k',lw=.3)
ax[0].plot([90,175],[90,175],'k--',lw=1); ax[0].set_xlabel('MODIS melt-out date (day of year)'); ax[0].set_ylabel('simulated melt-out date (day of year)')
ax[0].set_title('(a) Mean melt-out date per cell (marker size = cell area)'); ax[0].legend(fontsize=8)
yrs=range(2011,2024); bm=offdate(sm,0.5); x=np.arange(len(yrs)); wd=0.16
for j,k in enumerate(['C0','C1','C2','C3','C4']):
    bs=offdate(sca[k],0.5); ax[1].bar(x+(j-2)*wd,(bs-bm).values,wd,color=col[k],label=k)
ax[1].axhline(0,c='k',lw=.8); ax[1].set_xticks(x); ax[1].set_xticklabels([str(y) for y in yrs],rotation=45)
ax[1].set_ylabel('basin melt-out error (days, model − MODIS)'); ax[1].set_title('(b) Error by season'); ax[1].legend(fontsize=8,ncol=5)
f.tight_layout(); f.savefig('art/fig4_meltout.png',dpi=200)
# ---------- Fig 5: effects of discretization and precipitation
R=pd.read_csv('art_metrics.csv',index_col=0); F=pd.read_csv('art_factorial.csv',index_col=0); P=pd.read_csv('art_season_cell_mae.csv',index_col=0)
f,ax=plt.subplots(1,3,figsize=(15,4.6))
ks=['C0','C1','C2','C3','C4']; ax[0].bar(ks,R.loc[ks,'mae'],color=[col[k] for k in ks])
for i,k in enumerate(ks): ax[0].text(i,R.loc[k,'mae']+.4,f"{R.loc[k,'mae']:.1f}",ha='center',fontsize=9)
ax[0].set_ylabel('melt-out MAE (days, cells × seasons)'); ax[0].set_title('(a) Melt-out error by configuration')
if 'C4 (×0,55)' in R.index:
    fx=[0.55,0.68,0.80]; ax[0].text(4,R.loc['C4','mae']*0.35,'\n'.join(f'×{a:.2f}: {R.loc[k,"mae"]:.1f}' for a,k in zip(fx,['C4 (×0,55)','C4','C4 (×0,80)'])),ha='center',fontsize=7.5,color='w')
for m_,t,a in [('mae','melt-out MAE (days)',ax[1])]:
    v=F.loc[['дискретизация','коррекция осадков','взаимодействие'],m_]
    a.bar(['spatial\ndiscretization','precipitation\ncorrection','interaction'],v,color=['#e6550d','#3182bd','#bdbdbd'])
    for i,vv in enumerate(v): a.text(i,vv/2 if abs(vv)>1 else -0.3,f'{vv:+.1f}' if abs(vv)>=0.05 else '≈0',ha='center',fontsize=10,color='w' if abs(vv)>1 else 'k',fontweight='bold')
    a.axhline(0,c='k',lw=.8); a.set_ylabel('change in '+t); a.set_title('(b) Factorial effects (2×2 design)')
for k in ['C0','C1','C2','C3','C4']: ax[2].plot(P.index,P[k],'-o',ms=3,c=col[k],label=k)
ax[2].set_ylabel('melt-out MAE (days)'); ax[2].set_title('(c) Melt-out MAE by season'); ax[2].legend(fontsize=8,ncol=3); ax[2].set_xticks(P.index[::2])
f.tight_layout(); f.savefig('art/fig5_effects.png',dpi=200)
# ---------- Fig 6: warming sensitivity
sc=pd.read_csv('v2_scen_cells.csv',index_col=0)
f,ax=plt.subplots(1,3,figsize=(15,4.6))
from matplotlib.patches import Rectangle
for a,v,cm,t in [(ax[0],'dSWE3_%','Reds_r','(a) Change in peak SWE at +3 K (%)'),(ax[1],'dOff3_d','Purples_r','(b) Change in melt-out date at +3 K (days)')]:
    norm=plt.Normalize(sc[v].min(),sc[v].max()); cmap=plt.get_cmap(cm)
    for i,r in sc.iterrows(): a.add_patch(Rectangle((r.lon-.05,r.lat-.05),.1,.1,fc=cmap(norm(r[v])),ec='k',lw=.5))
    a.set_xlim(84.6,85.3); a.set_ylim(48.93,49.57); a.set_aspect(1/np.cos(np.deg2rad(49.25)))
    plt.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=a); a.set_title(t,fontsize=10); a.set_xlabel('longitude (°E)'); a.set_ylabel('latitude (°N)')
ax[2].scatter(sc.z,sc['dSWE3_%'],s=sc.area,c='#cb181d',edgecolor='k',lw=.3)
ax[2].set_xlabel('mean cell elevation inside basin (m)'); ax[2].set_ylabel('change in peak SWE at +3 K (%)'); ax[2].set_title('(c) Sensitivity vs elevation')
f.tight_layout(); f.savefig('art/fig6_warming.png',dpi=200)
print('figs ok')
