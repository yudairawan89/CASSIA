"""Finite binary-state Bellman planner. Score units normalized to training optimum."""
import numpy as np,pandas as pd,sys
from pathlib import Path
from teacher import build
from cassia_b import A
class RiskPlan:
 def __init__(self,g,u,pr,eps,cap,price,bcode,forecasts,kappa=.45,eta=0.):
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
  # Expected indicator of a teacher violation on the posterior completion set.
  bad=g.reduce(((loss>eps)*pr[:,None]).T,np.add).T[states]/m[:,None]
  assert np.allclose(bad[self.safe],0.) and np.all((bad>=0)&(bad<=1+1e-12))
  self.bad=bad
  # Add a centered teacher innovation. It has zero prior mean at the root.
  util=u/(100*eps)
  util=util-util.mean(1,keepdims=True)
  post=g.reduce((util*pr[:,None]).T,np.add).T[states]/m[:,None]
  dev=kappa*(post-post[-1])-eta*bad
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
