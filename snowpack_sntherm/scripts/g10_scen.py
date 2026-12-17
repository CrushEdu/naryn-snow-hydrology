import numpy as np,pandas as pd
c=pd.read_csv('cells.csv').set_index('id')
rows=[];cell={}
for t in [0,1,2,3]:
    f='daily_cells_grid_p068.csv' if t==0 else f'daily_cells_grid_p068_t{t}.csv'
    d=pd.read_csv(f,parse_dates=['date']); d['season']=np.where(d.date.dt.month>=9,d.date.dt.year+1,d.date.dt.year)
    pk=d.groupby(['cell','season']).swe.max()
    off=d[(d.date.dt.month>=2)&(d.date.dt.month<=8)].groupby(['cell','season']).apply(lambda g:g.date[g.swe>5].max().dayofyear if (g.swe>5).any() else np.nan)
    cell[t]=pd.DataFrame({'peak':pk.groupby('cell').mean(),'off':off.groupby('cell').mean()})
    w=c.w; b=cell[t]
    rows.append((f'+{t} K',round((b.peak*w).sum()),round((b.off*w).sum())))
R=pd.DataFrame(rows,columns=['сценарий','пиковый SWE бассейна, мм','дата схода (день года)']).set_index('сценарий')
R['изм. SWE, %']=(R.iloc[:,0]/R.iloc[0,0]*100-100).round(0); R['сдвиг схода, сут']=R.iloc[:,1]-R.iloc[0,1]
print(R.to_string()); R.to_csv('v2_scenarios.csv')
ch=pd.DataFrame({'z':c.z_bas,'area':c.area,'dSWE3_%':(cell[3].peak/cell[0].peak*100-100).round(0),'dOff3_d':(cell[3].off-cell[0].off).round(0),'lat':c.lat,'lon':c.lon})
ch.to_csv('v2_scen_cells.csv'); print(ch.sort_values('z').to_string())
