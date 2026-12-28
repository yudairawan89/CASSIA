"""Post hoc paired check. Substitute ACO for query optimization only.
Hold out the pre-test hyperparameters and quote vector used by the selected policy.
This extra comparison was defined after seeing external results.
"""
from pathlib import Path
import sys
import numpy as np,pandas as pd
from audit import readsite
from cassia_b import A
from teacher import build
from risk import RiskPlan
from redeem import select,prelease
from methods import GRID
import aco
def run(site):
    z,uinfo=readsite(site,False)
    t,e,k=GRID[uinfo.choice]
    D=dict(np.load('cache/'+site+'.npz'));n=int(D['n'])
    g,cx,x,U,pr,eps,ba,bm,bc=build(D,n,len(D['x']),'')
    F=np.load('bank/'+site+'.npz')['free']
    prices=D['price'];caps=(g.bits@prices)[bm]
    worlds=x@2**np.arange(g.d-1,-1,-1)
    Y=D['y'][n:]@A.T
    m=len(Y); Q=np.zeros((3,m,5),int)
    for c in np.unique(cx):
        I=np.flatnonzero(cx==c)
        p=RiskPlan(g,U[c],pr[c],eps,caps[c],prices,bc[c],F[I],kappa=k,eta=e)
        strict=p.solve(np.inf,t)[1]
        tables=aco.prepare(p,caps[c])
        for j,pen in enumerate([np.inf,z.quote_Pareto.to_numpy()[I],0.]):
            code=aco.decide(p,pen,t,tables,strict)
            mass=prelease(p,code,pr[c],caps[c],U[c],eps)
            if j==0:assert (mass==0).all()
            Q[j,I]=p.walk(code,x[I])
    a,fee,r,alt,mask=select(*Q,None,None,0).T
    teacher=U[cx,worlds]
    v=(teacher.max(1)-teacher[np.arange(m),a]>eps).astype(int)
    regret=Y.max(1)-Y[np.arange(m),a]
    assert (fee<=z.fee_B).all() and (v<=r).all()
    assert np.all(np.cumsum(r)<=np.arange(1,m+1)//20)
    dst=Path('matched');dst.mkdir(exist_ok=True)
    z=z[['site','group','date','fee_B','B','Pareto','fee_Pareto','v_Pareto']].copy()
    z['a_MatchedACO']=a;z['mask_MatchedACO']=mask;z['MatchedACO']=regret
    z['fee_MatchedACO']=fee;z['v_MatchedACO']=v;z['rel_MatchedACO']=r
    z.to_csv(dst/(site+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
    print('checked',site,flush=True)
if __name__=='__main__':run(sys.argv[1])
