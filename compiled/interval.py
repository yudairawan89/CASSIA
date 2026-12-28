"""Descriptive paired circular moving-block intervals. Frozen paths, fixed conditions.
No refitting or independent-replication interpretation. Positive denotes a reduction."""
from pathlib import Path
import pandas as pd,numpy as np,sys
def analyse(folder):
  rng=np.random.default_rng(6204)
  out=[]
  for run in ['fast']:
    x=pd.read_csv(folder/(run+'_cycles.csv.gz'))
    metrics=['input_bytes','probe_us','decision_us','regret_us']
    for block in [10,20,40]:
      stack=[];names=[]
      for w,z in x.groupby('workload',sort=False):
        a=np.stack([z[z.method==m].sort_values('t')[metrics].to_numpy() for m in ['B','Pareto']],axis=1)
        n=len(a);assert n==400
        cs=np.vstack([np.zeros_like(a[:1]),a,a[:block-1]]).cumsum(axis=0)
        sums=cs[block:]-cs[:-block]
        re=sums[rng.integers(0,n,(10000,n//block))].sum(axis=1)
        stack.append(np.concatenate([a.sum(axis=0)[None],re],axis=0));names.append(w)
      for w,m in zip(names+['all'],stack+[np.sum(stack,axis=0)]):
        assert np.all(m[:,0]>0)
        pct=100*(1-m[:,1]/m[:,0])
        for j,c in enumerate(metrics):
          lo,hi=np.quantile(pct[1:,j],[.025,.975])
          out.append(dict(run=run,workload=w,block=block,metric=c,reduction=pct[0,j],lo=lo,hi=hi))
  q=pd.DataFrame(out);q.to_csv(folder/'blocks.csv',index=False)
  print(q[(q.workload=='all')].round(3).to_string(index=False))
if __name__=='__main__':analyse(Path(sys.argv[1]))
