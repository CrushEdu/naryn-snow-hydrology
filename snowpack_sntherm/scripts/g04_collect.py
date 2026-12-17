import numpy as np, pandas as pd, os
cols=["yy","jd","hr","depth","swe","liq","out","ts","ta","qsw","qlw","qh","qe","nn"]
c=pd.read_csv(os.environ.get('CELLS','cells.csv')); import os; TAG=os.environ.get('TAG','grid'); R=f'/home/claude/work/runs/{TAG}/'; SUF='' if TAG=='grid' else '_'+TAG
rows=[]
for _,r in c.iterrows():
    f=pd.read_pickle(f'forcing/hourly_{r.id}.pkl')
    for y in range(2011,2024):
        sub={'c01':'c00','c06':'c05'}
        fn=f'{R}{r.id}_{y}/hourly.out'; n=len(f.loc[f"{y-1}-09-01":f"{y}-08-31 23:00"])
        d=pd.read_csv(fn,sep=r"\s+",names=cols)
        if len(d)!=n:
            for alt in (c.assign(dz=(c.z_bas-r.z_bas).abs()).sort_values('dz').id[1:]):
                d=pd.read_csv(f'{R}{alt}_{y}/hourly.out',sep=r"\s+",names=cols)
                if len(d)==n: print('sub',r.id,y,'->',alt); break
        d.index=pd.date_range(f"{y-1}-09-01 00:00",periods=len(d),freq="1h")
        snow=d.nn>0; sn=snow|snow.shift(1,fill_value=False)
        rain=(f.tp-f.sf).clip(lower=0).reindex(d.index).fillna(0)*1000
        d['melt']=d.out.where(sn,0).clip(lower=0)
        d['rain_bare']=rain.where(~sn,0)
        g=d.resample('1D').agg({'swe':'mean','depth':'mean','melt':'sum','rain_bare':'sum'})
        g['cell']=r.id; rows.append(g)
a=pd.concat(rows).rename_axis('date').reset_index()
a.to_csv(f'daily_cells{SUF}.csv',index=False)
w=c.set_index('id').w; a['w']=a.cell.map(w)
b=a.assign(**{k:a[k]*a.w for k in ['swe','depth','melt','rain_bare']}).groupby('date')[['swe','depth','melt','rain_bare']].sum()
b['input']=b['melt']+b['rain_bare']; b.to_csv(f'basin_daily{SUF}.csv')
s=a.assign(season=np.where(a.date.str[5:7]>='09',a.date.str[:4].astype(int)+1,a.date.str[:4].astype(int))).groupby(['cell','season']).swe.max().groupby('cell').mean()
print(s.round(0).to_string()); print(b.resample if False else b.describe().round(2).to_string())
