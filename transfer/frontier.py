"""Ex-post policy envelope. This is a diagnostic, not a deployable policy."""
import numpy as np,pandas as pd,sys
from pathlib import Path
from teacher import build
from cassia_b import A
def frontier(C,L,objective,period=20):
 # Only strict B when no token, certified path when a token is held, or root release.
 v=np.array([0.])
 for t,(c,l) in enumerate(zip(C,L),1):
  b=t//period;prev=np.r_[v,-np.inf] if b==len(v) else v
  h=prev.copy()
  free=(c-l if objective=='fee' else float(c>l))
  paid=(c if objective=='fee' else float(c>0))
  h[:-1]+=free
  if c>0:h[1:]=np.maximum(h[1:],prev[:-1]+paid)
  v=h
 return v.max()
def check(f):
 D=dict(np.load(f));n=int(D['n']);cost=D['price']
 g,ctx,x,u,pr,eps,ba,bm,bc=build(D,n,len(D['x']),'')
 m=len(x);wi=x@(2**np.arange(g.d-1,-1,-1))
 cap=(g.bits@cost)[bm];ref=cap[ctx,wi]
 best=ref.copy();counts=np.zeros(m,int)
 fee=(g.state!=2)@cost
 for c in np.unique(ctx):
  ids=np.where(ctx==c)[0];limit=g.reduce(cap[c:c+1],np.minimum)[0]
  valid=np.zeros(len(g.state),bool);valid[-1]=True
  # Forward reachability: both responses must be affordable before purchase.
  for ix,col,ch in reversed(g.level):
   legal=(fee[ix,None]+cost[col]<=limit[ix,None])&valid[ix,None]
   valid[ch[legal].ravel()]=True
  assert (fee[valid]<=limit[valid]).all()
  safe=(g.reduce((u[c].max(1,keepdims=True)-u[c]).T,np.maximum).min(0)<=eps)
  # Index each subset in each realized world directly.
  states=(2-np.multiply(2-x[ids,None,:],g.bits[None,:,:]))@g.place
  mask=valid[states]&safe[states]
  best[ids]=np.where(mask,fee[states],cost.sum()+1).min(1)
  counts[ids]=mask.sum(1)
 assert (counts>0).all() and (best<=ref).all()
 Q=pd.read_csv('redeem/'+f.stem+'.csv.gz')
 assert np.array_equal(Q.c_B,ref)
 q=Q[['site','group','date']].copy();q['reference']=ref;q['best_with_credit']=best;q['admissible_sets']=counts
 q.to_csv('oracle/'+f.stem+'.csv.gz',index=False)
 row=dict(site=f.stem,group=str(D['group']),n=m,possible=int((best<ref).sum()),upper_days=int(frontier(ref,best,'count')),upper_price=int(frontier(ref,best,'fee')))
 for j in ['Branch','Timer','FixedPath','Entropy','EC2','Strict12']:
  c=Q['c_'+j];r=Q['release_'+j]
  assert ((c>=best)|(r==1)).all()
  assert (c<ref).sum()<=row['upper_days'] and (ref-c).sum()<=row['upper_price']
 pd.DataFrame([row]).to_csv('oracle/'+f.stem+'.bounds',index=False)
if __name__=='__main__':
 Path('oracle').mkdir(exist_ok=True)
 for s in sys.argv[1:]:check(Path(s))

