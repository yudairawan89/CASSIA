import numpy as np,pandas as pd
from pathlib import Path
sites=Path('sites.txt').read_text().split()
def report():
 rows=[];dd={}
 for site in sites:
  q=pd.read_csv('results/'+site+'_all.csv.gz');m=len(q);a=q.fee_B
  lim=min(t//20+int((a[t:]>0).sum()) for t in range(m+1));assert (q.fee_First<a).sum()==lim
  assert (q.fee_Strict==a).all()
  dd[site]=(q.fee_Horizon<a).astype(int).values-(q.fee_First<a).astype(int).values
  for k in 'B Strict First Timer Pareto MatchedFixed NoRisk MatchedACO CMI Myopic Horizon'.split():
   c=q['fee_'+k];r=q['rel_'+k];v=q['v_'+k];b=q[k].sum()/q.B.sum()
   assert (c<=a).all() and (v<=r).all() and (r.cumsum()<=np.arange(1,m+1)//20).all()
   loss=.50*b+.35*c.sum()/max(a.sum(),1)+.15*v.sum()/(.05*m)
   rows.append(dict(site=site,policy=k,n=m,limit=lim,fee=c.sum(),saved=(c<a).sum(),cert=((c<a)&(r==0)).sum(),spent=r.sum(),viol=v.sum(),ratio=b,loss=loss))
 z=pd.DataFrame(rows);z.to_csv('summary.csv',index=False)
 u=z.groupby('policy',sort=False).agg({k:('mean' if k in ['loss','ratio']else 'sum')for k in z.columns[2:]})
 print(u.to_string());print(z[z.policy.isin(['Horizon','First','Pareto','Myopic'])].to_string(index=False))
 u.to_csv('pooled.csv')
 rng=np.random.default_rng(8128);rr=[]
 for L in [7,14,28]:
  allx=[]
  for k,a in dd.items():
   m=len(a);ix=rng.integers(0,m,size=(10000,(m+L-1)//L))
   draws=a[((ix[:,:,None]+np.arange(L))%m).reshape(10000,-1)[:,:m]].sum(1)
   allx.append(draws)
   rr.append([L,k,a.sum(),*np.quantile(draws,[.025,.975]),sum(v.sum()for n,v in dd.items()if n!=k)])
  rr.append([L,'Total',sum(v.sum()for v in dd.values()),*np.quantile(sum(allx),[.025,.975]),None])
 r=pd.DataFrame(rr,columns=['block','source','delta','lo','hi','delta_without']);r.to_csv('intervals8.csv',index=False);print(r)
if __name__=='__main__':report()
