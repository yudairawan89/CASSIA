"""Exact upper convex boundary for a one-job randomized policy. Standard library only.
No CASSIA state reduction, float optimization or fitted prediction code is imported."""
from fractions import Fraction as F
from functools import lru_cache,reduce
from operator import and_
from pathlib import Path
import json,csv,sys
def upper(points):
    # Keep leftmost, strictly improving vertices. A larger debit cannot improve a tied reward.
    keep=[]
    for x,y in sorted(set(points),key=lambda t:(t[0],-t[1])):
        if keep and (x==keep[-1][0] or y<=keep[-1][1]):continue
        while len(keep)>1:
            (a,b),(c,d)=keep[-2:]
            if (d-b)*(x-c)>(y-d)*(c-a):break
            keep.pop()
        keep.append((x,y))
    return tuple(keep)
def curve(case,fee=False):
    c,w,b,u=[case[k] for k in ('cost','mass','cap','acceptable')]
    d=len(c);n=len(w);assert n==2**d and min(w)>0 and min(c)>0 and min(u)>0
    @lru_cache(None)
    def recurse(indices,remaining):
        paid=sum(c[j] for j in range(d) if j not in remaining)
        low=min(b[i] for i in indices)
        assert paid<=low
        cert=reduce(and_,(u[i] for i in indices))
        debit=0 if cert else sum(w[i] for i in indices)
        gain=sum(w[i]*((b[i]-paid) if fee else int(b[i]>paid)) for i in indices)
        points=[(debit,gain)]
        for j in remaining:
            if paid+c[j]>low:continue
            rem=tuple(k for k in remaining if k!=j)
            L,R=(recurse(tuple(i for i in indices if ((i>>(d-1-j))&1)==bit),rem) for bit in [0,1])
            points.extend((x+z,y+t) for x,y in L for z,t in R)
        return upper(points)
    q=recurse(tuple(range(n)),tuple(range(d)))
    assert q[0]==(0,0)
    return q
def bound(h,x):
    for (a,b),(c,d) in zip(h,h[1:]):
        if a<=x<=c:return b+(x-a)*F(d-b,c-a)
    return F(h[-1][1])
def write_csv(path,rows):
    with path.open('w',newline='') as f:
        z=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');z.writeheader();z.writerows(rows)
def run(src,target,r4):
    a=json.loads(src.read_text())
    def read(file):
        with (r4/'evidence'/file).open() as f:return list(csv.DictReader(f))
    ref={(q['site'],int(q['context'])):q for q in read('ratio_external.csv')}
    ref.update({(q['context'],0):q for q in read('ratio_lab.csv')})
    assert len(ref)==len(a)==108
    rows=[];pts=[]
    for z in a:
        key=(z['site'],z['context']);r=ref.pop(key);total=sum(z['mass'])
        for metric in ['count','fee']:
            h=curve(z,metric=='fee')
            k=F(h[1][1],h[1][0]) if len(h)>1 else F(0)
            assert k==F(r['ratio_exact' if metric=='count' else 'fee_exact'])
            if metric=='count':assert (k>=1)==(max(z['cap'])>0)
            base={j:z[j] for j in ('group','site','context')};base['metric']=metric
            for i,(x,y) in enumerate(h):
                pts.append(dict(**base,vertex=i,debit_mass=x,reward_mass=y,total_mass=total))
            res={}
            for f in (1,5,10):
                v=bound(h,F(total*f,100))/total
                assert v<=k*F(f,100)
                if metric=='count' and k:assert F(f,100)<=v<=1
                res['value_'+str(f)]=str(v)
            rows.append(dict(**base,K=str(k),first_debit=str(F(h[1][0],total) if k else F(0)),vertices=len(h),**res))
    assert not ref
    target.mkdir(exist_ok=True)
    write_csv(target/'bounds.csv',rows);write_csv(target/'vertices.csv',pts)
    print('Matched all',len(rows),'exact count and fee factors.')
    for q in rows:
        if q['group']=='Lab' and q['metric']=='count':print(q)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
