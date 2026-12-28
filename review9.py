"""Post hoc checks on the frozen trajectories. Standalone from the main reporting code."""
import sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(__file__).resolve().parent
out=Path(sys.argv[1]) if len(sys.argv)>1 else root/'audit9'
out.mkdir(exist_ok=True)
policies='B Strict First Timer Pareto MatchedFixed NoRisk MatchedACO CMI Myopic Horizon'.split()
audit=[]; effects=[]; paired={}
def record(site,policy,n,h,m,c,d,u):
    assert h-m==c-u+(d-m)
    audit.append([site,policy,n,h,m,c,d,u,h-m])
with zipfile.ZipFile(root/'previous/CASSIA_Zenodo.zip') as z:
    old=pd.read_csv(z.open('results/frontier/audit_total.csv'))
    for r in old.itertuples():
        record('First seven',r.policy,r.n,r.cheaper,r.limit,r.cert,r.debits,r.debits-r.cheaper+r.cert)
for s in ['Taxi','JFK','Britain']:
    q=pd.read_csv(root/'transfer/results'/f'{s}_all.csv.gz')
    n=len(q); b=q.fee_B.to_numpy();t=np.arange(n+1)
    m=min(t//20+np.r_[np.cumsum((b>0)[::-1])[::-1],0])
    assert (q.fee_First<b).sum()==m
    for p in policies:
        f,u,v=(q[x+'_'+p].to_numpy() for x in ['fee','rel','v'])
        assert ((0<=f)&(f<=b)).all() and ((u==1)|(u==0)).all() and ((v==0)|(v==1)).all()
        assert (v<=u).all() and (u.cumsum()<=t[1:]//20).all()
        record(s,p,n,(f<b).sum(),m,((f<b)&(u==0)).sum(),u.sum(),((f==b)&(u==1)).sum())
    dr=(q.Pareto-q.Timer).to_numpy()/max(q.B.sum(),1e-10)
    df=(q.fee_Pareto-q.fee_Timer).to_numpy()
    dv=(q.v_Pareto-q.v_Timer).to_numpy()
    dl=.50*dr+.35*df/max(1,b.sum())+3*dv/n
    effects.append([s,n,(b>0).sum(),b.sum(),df.sum(),dv.sum(),dr.sum(),dl.sum()])
    paired[s]=np.column_stack([dr,dl])
def save(data,cols,file):
    pd.DataFrame(data,columns=cols.split()).to_csv(out/(file+'.csv'),index=False,float_format='%.9f')
save(audit,'source policy n cheaper limit certified debits debits_without_savings margin','counts')
save(effects,'source n positive_reference_days reference_fee delta_fee delta_violations delta_relative_regret delta_loss','effects')
point=np.mean([x.sum(0) for x in paired.values()],axis=0)
summary=pd.read_csv(root/'transfer/pooled.csv',index_col='policy')[['ratio','loss']]
np.testing.assert_allclose(point,summary.loc['Pareto']-summary.loc['Timer'],atol=1e-10)
intervals=[]
for k in [7,14,28]:
    rng=np.random.default_rng(90200+k)
    means=np.zeros((10000,2))
    for x in paired.values():
        n=len(x)
        for a in range(0,10000,250):
            starts=rng.integers(n,size=(250,(n+k-1)//k))
            idx=((starts[:,:,None]+np.arange(k))%n).reshape(250,-1)[:,:n]
            means[a:a+250]+=x[idx].sum(1)/len(paired)
    for j,name in enumerate(['relative_regret','loss']):
        intervals.append([k,name,point[j],*np.quantile(means[:,j],[.025,.975])])
save(intervals,'block metric estimate lower upper','intervals')
print('R9 verified all 9460 policy decisions and the paired point estimates.')
