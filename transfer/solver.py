"""Finite binary-state Bellman planner. Score units normalized to training optimum."""
import numpy as np,pandas as pd,sys
from pathlib import Path
from teacher import build
from cassia_b import A
class Plan:
 def __init__(self,g,u,pr,eps,cap,price,bcode,forecasts,kappa=.45):
  self.g=g;self.price=price;self.b=bcode
  # All compatible completions must have enough budget at a node.
  limit=g.reduce(cap[None,:],np.minimum)[0]
  used=(g.state!=2)@price
  states=np.flatnonzero(used<=limit)
  self.states=states;rev=np.full(len(used),-1,int);rev[states]=np.arange(len(states))
  self.rev=rev
  self.fee=used[states]
  self.mass=m=g.reduce(pr[None,:],np.add)[0][states]
  loss=(u.max(1,keepdims=True)-u)
  worst=g.reduce(loss.T,np.maximum).T[states]; self.safe=worst<=eps
  # Add a centered teacher innovation. It has zero prior mean at the root.
  util=u/(100*eps)
  util=util-util.mean(1,keepdims=True)
  post=g.reduce((util*pr[:,None]).T,np.add).T[states]/m[:,None]
  dev=kappa*(post-post[-1])
  layers=[]
  for ix,cols,ch in g.level:
   a=rev[ix]>=0;ix=ix[a];cols=cols[a];ch=rev[ch[a]]
   viable=(ch>=0).all(2)
   keep=viable.any(1)
   if not keep.any():continue
   ix=ix[keep];cols=cols[keep];ch=ch[keep];viable=viable[keep]
   layers.append((rev[ix],cols,ch[:,:,0],ch[:,:,1],viable,bcode[ix,None]==45+cols))
  self.layers=layers
  self.nr=len(forecasts);self.base=[]
  for batch in np.array_split(forecasts,max(1,(len(forecasts)*len(states)+39999)//40000)):
   scores=batch[:,None,:]+dev[None,:,:]
   safe=np.where(self.safe[None,:,:],scores,-np.inf)
   self.base.append((safe.max(2),safe.argmax(2).astype('i1'),scores.max(2),scores.argmax(2).astype('i1')))
  self.cert,self.ca,self.any,self.aa=map(np.vstack,zip(*self.base))
 def solve(self,penalty,price=.06,restricted=False):
  # Value is unnormalized payoff mass. Pay final accumulated cost at leaves.
  value=self.any-np.broadcast_to(penalty,(self.nr,))[:,None]
  action=np.where(value>self.cert,self.aa,self.ca)
  value=np.maximum(self.cert,value)-price*self.fee/self.price.sum()
  value*=self.mass
  for nodes,cols,l,r,ok,old in self.layers:
   child=value[:,l]+value[:,r]
   child[:,~(ok&old if restricted else ok)]=-np.inf
   take=child.argmax(2);gain=child.max(2)
   q=cols[np.arange(len(nodes)),take]+45
   action[:,nodes]=np.where(gain>value[:,nodes]+1e-15,q,action[:,nodes])
   value[:,nodes]=np.maximum(value[:,nodes],gain)
  assert np.isfinite(value[:,-1]).all()
  return value[:,-1],action
 def walk(self,policy,worlds):
  # Only use the requested coordinate of each observation.
  n=len(policy);node=np.full(n,len(self.states)-1);ix=np.arange(n);path=np.zeros(n,int);alt=np.zeros(n,bool)
  for h in range(self.g.d):
   a=policy[ix,node].astype(int);move=a>=45
   if not move.any():break
   b=ix[move];s=self.states[node[b]];j=a[b]-45
   assert (self.g.state[s,j]==2).all()
   alt[b]|=a[b]!=self.b[s]
   path[b]|=1<<j
   node[b]=self.rev[s-(2-worlds[b,j])*self.g.place[j]]
   assert (node>=0).all()
  a=policy[ix,node]
  assert (a<45).all()
  return np.column_stack([a,self.fee[node],~self.safe[node,a],alt,path])
def trial(f):
 name=f.stem;D=dict(np.load(f));n=int(D['n']);x=D['x'];cost=D['price']
 g,ctx,values,u,pr,eps,ba,bm,bc=build(D,n,len(x),'')
 bank=dict(np.load('bank/'+f.name));F=bank['free'];m=len(F)
 ii=np.arange(m);wi=values@(2**np.arange(g.d-1,-1,-1));idx=ctx,wi;cap=(g.bits@cost)[bm];actual=u[idx]
 Y=D['y'][n:]@A.T
 df=pd.DataFrame(dict(site=name,group=str(D['group']),date=D['date'][n:]))
 def log(label,a,c):
  df[label]=Y.max(1)-Y[ii,a];df['a_'+label]=a;df['c_'+label]=c
  df['v_'+label]=(actual.max(1)-actual[ii,a]>eps).astype(int)
  assert (c<=cap[idx]).all()
 log('B',ba[idx],cap[idx]);log('Mix',F.argmax(1),0);log('Uniform',bank['equal'].argmax(1),0)
 log('Cascade',bank['chosen'],bank['fee']);log('Terminal',bank['terminal'],cap[idx])
 bids=np.zeros(m);rules={};conf={};audit=[]
 def record(label,I,arr):
  if label not in rules:rules[label]=np.empty((m,5),int)
  rules[label][I]=arr
 for c in np.unique(ctx):
  I=np.flatnonzero(ctx==c)
  p=Plan(g,u[c],pr[c],eps,cap[c],cost,bc[c],F[I])
  v0,a0=p.solve(np.inf);v1,a1=p.solve(0)
  assert (v1>=v0-1e-12).all()
  bids[I]=np.maximum(0,v1-v0)
  safe=p.walk(a0,values[I]);assert not safe[:,2].any()
  # For each context audit two actual forecasts over ALL binary completions.
  for z in np.unique([0,len(I)-1]):
   for ident,a in [('safe',a0),('open',a1)]:
    full=p.walk(np.repeat(a[z:z+1],len(g.world),0),g.world)
    bad=u[c].max(1)-u[c,np.arange(len(g.world)),full[:,0]]>eps
    assert (full[:,1]<=cap[c]).all() and (bad<=full[:,2]).all()
    audit.append([name,c,z,ident,len(bad),int(bad.sum()),int(full[:,2].sum()),int(full[:,3].sum())])
  record('Strict',I,safe);record('Open',I,p.walk(a1,values[I]))
  conf[c]=(p,I)
 # Estimate a reservation price from past bids only. No peeking at next-day labels.
 reserve=np.array([np.quantile(bids[max(0,j-120):j],.90)*.93 if j else 0 for j in range(m)])
 for c,(p,I) in conf.items():
  for label,price,rest in [('Plan',reserve,False),('Path',reserve,True),('Greedy',0,False)]:
   _,a=p.solve(price[I] if type(price)==np.ndarray else price,restricted=rest)
   record(label,I,p.walk(a,values[I]))
  # Protected policy for restricted action tree
  _,a=p.solve(np.inf,restricted=True);record('PathStrict',I,p.walk(a,values[I]))
  _,a=p.solve(0,restricted=True);record('PathOpen',I,p.walk(a,values[I]))
  # Myopic confidence rule: reserve credit for high root bids, never spends within a tree.
  root=p.states[-1];act=F[I].argmax(1);rel=~p.safe[-1,act]
  record('RootOnly',I,np.column_stack([act,np.zeros(len(I),int),rel,np.zeros((len(I),2),int)]))
  # Uniform conditional prior stress test under the original teacher and fees
  uni=Plan(g,u[c],np.ones_like(pr[c])/len(pr[c]),eps,cap[c],cost,bc[c],F[I])
  for k,pen in [('Flat',reserve[I]),('Flat0',np.inf),('Flat1',0)]:
   _,a=uni.solve(pen)
   record(k,I,uni.walk(a,values[I]))
 df['mixcoef']=float(bank['mix']);df['bid']=bids;df['reserve']=reserve
 for k in ['Q2','Q10']:rules[k]=rules['Plan'].copy()
 for label,arr in rules.items():
  if label in ['Plan','Path','Greedy','Q2','Q10','Flat','RootOnly']:
   safe=rules[{'Path':'PathStrict','Flat':'Flat0'}.get(label,'Strict')]
   opening=rules[{'Path':'PathOpen','Flat':'Flat1'}.get(label,'Open')]
   period={'Q2':50,'Q10':10}.get(label,20)
   spent=0
   for j in range(m):
    left=(j+1)//period-spent
    if left==0 or (label=='RootOnly' and left==1 and bids[j]<=reserve[j]):arr[j]=safe[j]
    elif left>1 and label not in ['RootOnly','Greedy']:arr[j]=opening[j]
    spent+=arr[j,2]
    assert spent<=(j+1)//period
  log(label,arr[:,0],arr[:,1])
  assert (df['v_'+label]<=arr[:,2]).all()
  df['release_'+label]=arr[:,2];df['order_'+label]=arr[:,3];df['mask_'+label]=arr[:,4]
 df.to_csv('run/'+name+'.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
 pd.DataFrame(audit,columns='site context position mode worlds violations releases reordered'.split()).to_csv('audit/'+name+'.csv',index=False)
 print(name,'verified',flush=True)
if __name__=='__main__':
 for f in sys.argv[1:]:trial(Path(f))
