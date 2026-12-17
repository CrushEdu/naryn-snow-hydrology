import sys, os, pandas as pd
import os; sys.argv=['x',os.environ.get('TAG','grid'),os.environ.get('DT','0'),os.environ.get('PF','1')]
src=open('/home/claude/scripts/s02_run_sntherm.py').read().split('jobs = []')[0]
exec(src)
c=pd.read_csv(os.environ.get('CELLS','/home/claude/grid/cells.csv'))
jobs=[]
for _,r in c.iterrows():
    h=perturb(pd.read_pickle(f'/home/claude/grid/forcing/hourly_{r.id}.pkl'))
    tdeep=max(float(h['T'].mean())+2.0,274.5)
    for y in range(2010,2023):
        s=h.loc[f"{y}-09-01 00:00":f"{y+1}-08-31 23:00"]
        jobs.append((r.id,y+1,s,float(s.P.mean()),tdeep))
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(2) as ex: res=list(ex.map(run_one,jobs))
log=pd.DataFrame(res,columns=["cell","season","n_in","n_out","sec","attempt","msg"]); log.to_csv(RUN/"runlog.csv",index=False)
print('runs',len(log),'ok',int((log.n_in==log.n_out).sum()),'s',log.sec.sum())
