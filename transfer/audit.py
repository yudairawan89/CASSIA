"""Independent checks on public decision logs. Does not require raw or fitted features."""
from pathlib import Path
import numpy as np,pandas as pd
from heapq import heappush,heappop
from hashlib import sha256
r=Path('results')
sites=Path('sites.txt').read_text().split()
def check(name):
    for line in Path(name).read_text().splitlines():
        dig,f=line.split()
        assert sha256(Path(f).read_bytes()).hexdigest()==dig,f
def readsite(s,stress):
    base=s+('_stress' if stress else '')
    a=pd.read_csv(r/(base+'.csv.gz'))
    u=pd.read_csv(r/(base+'.info')).iloc[0]
    return a,u
def audit():
    check('LOCK.sha256')
    for stress in [False,True]:
        active=0; tot=0; prefixes=0
        for s in sites:
            a,u=readsite(s,stress)
            val=pd.read_csv(r/(s+'_val.csv'),index_col='policy')
            vinfo=pd.read_csv(r/(s+'_val.info')).iloc[0]
            assert vinfo['last']<u['first'] and vinfo.n_train+vinfo.n==u.n_train
            assert a.date.is_monotonic_increasing and a.date.is_unique and len(a)==u.n
            assert a.site.eq(s).all() and a.group.eq(u.group).all()
            assert val.index[val.selected].item()==u.choice==val.loss.idxmin()
            assert val.loc[u.choice,'front']
            rb=a.fee_B.to_numpy()
            pos=(rb>0).astype(int)
            count=min(j//20+pos[j:].sum() for j in range(len(pos)+1))
            assert count==u.path==(a.fee_First<rb).sum()
            assert (a.fee_Strict==rb).all()
            assert (a.min_cert<=rb).all() and (a.min_cert>=0).all()
            assert np.allclose(a.quote_ACO,a.quote_Timer,rtol=0,atol=1e-12)
            feeheap=[]
            for i,c in enumerate(rb,1):
                heappush(feeheap,c)
                if len(feeheap)>i//20:heappop(feeheap)
            price=np.where((np.arange(u.dim)%2==0)&stress,5,1)
            for col in a:
                if not col.startswith('fee_'):continue
                k=col[4:]
                fee,rel,v,mask,action=[a[f'{z}_{k}'].to_numpy() for z in ('fee','rel','v','mask','a')]
                assert ((0<=action)&(action<45)).all() and (a[k]>=-1e-8).all()
                assert np.all(((mask[:,None]>>np.arange(u.dim))&1)@price==fee)
                assert np.all((fee>=0)&(fee<=rb)) and np.all((v>=0)&(v<=rel)&(rel<=1))
                if k=='Mix':continue
                prefixes+=len(a)
                assert np.all(rel.cumsum()<=np.arange(1,len(a)+1)//20)
                assert np.all((fee>=a.min_cert)|(rel==1))
                assert (fee<rb).sum()<=u.upper_count and sum(rb-fee)<=u.upper_gain
                if k in ['First','Fixed','MatchedFixed']:
                    assert (fee<rb).sum()<=count and sum(rb-fee)<=sum(feeheap)
                    assert np.all((fee==rb)|(rel==1))
                if k=='Pareto':
                    for p in ['','fee_','rel_','mask_','a_','v_']:
                        assert np.array_equal(a[p+k],a[p+u.choice])
            tot+=len(a);active+=sum(a.fee_B>0)
        print(['unit','alternating'][stress],len(sites),'series,',tot,'decisions,',active,'positive caps,',prefixes,'policy-prefix checks passed')
if __name__=='__main__':audit()
