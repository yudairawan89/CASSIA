"""Plan-Option: ex ante price control, action refinement, verification."""
from solver import Plan
from teacher import build
from cassia_b import A
from temporal import design
import numpy as np,pandas as pd,sys
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
out=Path('updated');out.mkdir(exist_ok=True)
def auction(bids):
 # Expected value of one right with h future iid exercise opportunities.
 prices=[]
 for t in range(len(bids)):
  b=bids[max(0,t-120):t];v=0.
  if len(b):
   for _ in range(19-(t+1)%20):v=np.maximum(b,v).mean()
  prices.append(v)
 return np.array(prices)
def select(cl,pol,x,ci,cc,budget):
 v=pol.copy()
 for k in range(len(v)):
  if (k+1)//20==budget:v[k]=cl[k]
  elif (k+1)//20>budget+1:v[k]=x[k]
  budget+=v[k,2]
  assert budget<=(k+1)//20
 return v
def exhaustive(p,actions,caps,u,eps):
 # Walk the complete decision table for every forecast, in batches.
 nw=len(caps);m=len(actions);g=p.g;cnt=0
 for beg in range(0,m,50):
  ar=actions[beg:beg+50];ix=np.arange(len(ar))[:,None]
  st=np.full((len(ar),nw),len(p.states)-1)
  for _ in range(g.d):
   a=ar[ix,st].astype(int);go=a>=45
   if not go.any():break
   b,w=np.where(go);j=a[b,w]-45;old=p.states[st[b,w]]
   assert (g.state[old,j]==2).all()
   st[b,w]=p.rev[old-(2-g.world[w,j])*g.place[j]]
   assert st.min()>=0
  a=ar[ix,st];assert ((a>=0)&(a<45)).all()
  assert (p.fee[st]<=caps).all()
  gap=u.max(1)-u[np.arange(nw),a]
  assert ((gap<=eps)|~p.safe[st,a]).all()
  cnt+=a.size
 return cnt
def fit_refiner(D,n):
 X=design(D)[0];x=D['x'];Y=D['y'].astype(float)
 H=StandardScaler().fit(X[:n]).transform(X).clip(-5,5)
 z=StandardScaler().fit(x[:n]).transform(x).clip(-5,5)
 for j in (0,1):Y[:,j::2]-=Y[:,j::2].mean(1,keepdims=True)
 target=Y@A.T/np.median((D['y'][:n]@A.T).max(1))
 # Fit only using training examples, condition on purchased real readings.
 def run(ids,mask):
  J=np.flatnonzero((mask>>np.arange(z.shape[1]))&1)
  def aug(i):
   a=z[np.ix_(i,J)];return np.c_[H[i],a,a*H[i,7:8],np.tanh(a),a*a*.25]
  return Ridge(alpha=50.).fit(aug(np.arange(n)),target[:n]).predict(aug(ids+n))
 return run
def process(f,verify=True):
 name=f.stem;D=dict(np.load(f));n=int(D['n']);cost=D['price']
 g,ctx,values,u,pr,eps,ba,bm,bc=build(D,n,len(D['x']),'')
 F=np.load('bank/'+f.name)['free'];m=len(F);ii=np.arange(m)
 wi=values@(2**np.arange(g.d-1,-1,-1));idx=ctx,wi;cap=(g.bits@cost)[bm];actual=u[idx]
 Y=D['y'][n:]@A.T
 df=pd.DataFrame(dict(site=name,group=str(D['group']),date=D['date'][n:]))
 def log(k,a,c,rel=None,mask=None):
  df[k]=Y.max(1)-Y[ii,a];df['a_'+k]=a;df['c_'+k]=c
  df['v_'+k]=(actual.max(1)-actual[ii,a]>eps).astype(int)
  assert (c<=cap[idx]).all()
  if rel is not None:
   df['release_'+k]=rel;df['mask_'+k]=mask
   assert (df['v_'+k]<=rel).all() and (np.cumsum(rel)<=(ii+1)//20).all()
   assert np.array_equal(g.bits[mask]@cost,c)
 log('B',ba[idx],cap[idx]);log('Mix',F.argmax(1),np.zeros(m,int))
 R={}; bids={};audits=[];safe=np.zeros((m,45),bool);rev={}
 def store(k,I,row):
  if k not in R:R[k]=np.zeros((m,5),int)
  R[k][I]=row
 # First pass computes root values alone, the current queried coordinates are hidden.
 for c in np.unique(ctx):
  I=np.flatnonzero(ctx==c)
  p=Plan(g,u[c],pr[c],eps,cap[c],cost,bc[c],F[I])
  for mode,tau in [('Plan',.06),('Value',.02),('Save',.12)]:
   v0,a0=p.solve(np.inf,tau);v1,a1=p.solve(0,tau)
   bids.setdefault(mode,np.zeros(m))[I]=np.maximum(0,v1-v0)
   store(mode+'0',I,p.walk(a0,values[I]));store(mode+'1',I,p.walk(a1,values[I]))
   if verify and mode=='Plan':
    for nm,a in [('closed',a0),('open',a1)]:audits.append((nm,exhaustive(p,a,cap[c],u[c],eps)))
  rev[c]=(p,I)
 reserve=np.array([np.quantile(bids['Plan'][max(0,j-120):j],.90)*.93 if j else 0 for j in range(m)])
 for k,tau in [('Plan',.06),('Option',.06),('Value',.02),('Save',.12)]:
  base='Plan' if k=='Option' else k
  price=reserve if k=='Plan' else auction(bids[base])
  for c,(p,I) in rev.items():
   _,a=p.solve(price[I],tau)
   store(k,I,p.walk(a,values[I]))
   if verify and k in ['Plan','Option']:audits.append((k,exhaustive(p,a,cap[c],u[c],eps)))
  arr=select(R[base+'0'],R[k],R[base+'1'],None,None,0)
  log(k,arr[:,0],arr[:,1],arr[:,2],arr[:,4])
  if k in ('Plan','Option'):
   df['order_'+k]=arr[:,3]
   # Identify safe actions at the actual terminal from purchased features only.
   states=np.where(g.bits[arr[:,4]]==1,values,2)@g.place
   for c,(p,I) in rev.items():safe[I]=p.safe[p.rev[states[I]]]
   assert np.array_equal(~safe[ii,arr[:,0]],arr[:,2])
   ref=fit_refiner(D,n);q=F.copy()
   for mask in np.unique(arr[:,4]):
    I=np.flatnonzero(arr[:,4]==mask);q[I]=ref(I,mask)
   for wt in [.5,1.]:
    a=np.where(safe|arr[:,2,None].astype(bool),wt*q+(1-wt)*F,-np.inf).argmax(1)
    key=k+('Blend' if wt==.5 else 'Ridge')
    log(key,a,arr[:,1],(~safe[ii,a]).astype(int),arr[:,4])
 # Only the chosen action is observed operationally. Replays use full recorded data.
 if (Path('run')/(name+'.csv.gz')).exists():
  old=pd.read_csv('run/'+name+'.csv.gz')
  for col in ['B','c_B','a_B','Plan','a_Plan','c_Plan','v_Plan','release_Plan','mask_Plan']:
   assert np.allclose(df[col],old[col]),(name,col)
 df['bid']=bids['Plan'];df['strike']=auction(bids['Plan'])
 df.to_csv(out/(name+'.csv.gz'),index=False)
 pd.DataFrame(audits,columns=['mode','checks']).groupby('mode').sum().to_csv(out/(name+'.audit'))
 print(name,len(df),sum(t for _,t in audits),flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:process(Path(s))
