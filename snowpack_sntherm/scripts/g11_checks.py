import numpy as np, pandas as pd, sys
cols=["yy","jd","hr","depth","swe","liq","out","ts","ta","qsw","qlw","qh","qe","nn"]
c=pd.read_csv('cells.csv'); R='/home/claude/work/runs/grid_p068/'
Ls=2.834e6
rows=[]
for _,r in c.iterrows():
    f=pd.read_pickle(f'forcing/hourly_{r.id}.pkl'); f['tp']*=0.68; f['sf']*=0.68
    for y in range(2011,2024):
        s=f.loc[f"{y-1}-09-01":f"{y}-08-31 23:00"]
        try: d=pd.read_csv(f'{R}{r.id}_{y}/hourly.out',sep=r"\s+",names=cols)
        except Exception: continue
        if len(d)!=len(s): continue
        d.index=s.index; sn=(d.nn>0)|(d.nn.shift(1,fill_value=0)>0)
        P_in=(s.tp*1000).sum()   # all precipitation entering the snow+soil column (mm)
        out=d.out.clip(lower=0).sum()
        subl=-(d.qe).sum()*3600/Ls            # mm (qe<0 = loss to atmosphere)
        dS=d.swe.iloc[-1]-d.swe.iloc[0]
        resid=P_in-out-subl-dS
        melt_hours=(d.nn>0)&(d.out>0)
        e=d.loc[melt_hours,['qsw','qlw','qh','qe']].mean()
        rows.append(dict(cell=r.id,season=y,P_in=P_in,out=out,subl=subl,dS=dS,resid=resid,rel=resid/max(P_in,1)*100,
                         qsw=e.qsw,qlw=e.qlw,qh=e.qh,qe=e.qe))
m=pd.DataFrame(rows); m.to_csv('check_massbalance.csv',index=False)
print(m[['P_in','out','subl','dS','resid','rel']].describe().round(2).to_string())
print('energy during melt (W m-2):',m[['qsw','qlw','qh','qe']].mean().round(1).to_dict())
