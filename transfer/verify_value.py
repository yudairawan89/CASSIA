"""Independent state transition check of backward pricing and empirical accounting."""
from horizon import backward
import numpy as np,pandas as pd
from pathlib import Path
out=[]
for site in Path('sites.txt').read_text().split():
 a=pd.read_csv('results/'+site+'_all.csv.gz');T=len(a)
 g=pd.read_csv('results/'+site+'_vertices.csv')
 hulls=[(d[['debit','save']].to_numpy(),None)for _,d in g.groupby('day')]
 prices,V=backward(hulls,T)
 # Direct backup over a stop on every vertex, no price transformation.
 future=np.zeros(T//20+1); choices={}
 for t in range(T,0,-1):
  b=np.arange((t-1)//20+1)+(t%20==0)
  tmp=[]
  for i,(h,_) in enumerate(hulls):
   D,S=h.T
   cand=S[:,None]+(1-D[:,None])*future[b]+D[:,None]*future[np.maximum(0,b-1)]
   cand[:,b==0]=-np.inf;cand[0,b==0]=future[0]
   tmp.append(cand.max(0))
  future=np.mean(tmp,axis=0)
 assert abs(future[0]-V)<1e-9
 # Propagate probability of each credit balance in chronological order.
 prob=np.ones(1);total=0
 for t in range(1,T+1):
  if t%20==0:prob=np.r_[0.,prob]
  past=prob.copy()
  for b in range(1,len(prob)):
   for h,_ in hulls:
    z=h[:,1]-prices[t][b]*h[:,0];idx=np.where(z>=z.max()-1e-12)[0][0]
    D,S=h[idx]
    total+=past[b]*S/7
    prob[b]-=past[b]*D/7;prob[b-1]+=past[b]*D/7
  assert min(prob)>-1e-10 and abs(sum(prob)-1)<1e-10
 assert abs(total-V)<1e-8
 c=a.fee_Horizon<a.fee_B;debit=a.rel_Horizon.astype(bool)
 out.append([site,V,future[0],total,int(sum(c&~debit)),int(sum(c&debit)),int(sum(~c&debit))])
df=pd.DataFrame(out,columns=['site','backward','direct','forward','certified','saved_debit','no_saving_debit'])
df.to_csv('accounting.csv',index=False);print(df)
