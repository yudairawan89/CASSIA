"""Deterministic finite decisions. Price cap evaluated on every completion."""
import numpy as np
from itertools import product,combinations
windows=[(i,j) for i,j in combinations(range(11),2) if i+1<j]
A=np.zeros((45,12),int)
for row,(i,j) in zip(A,windows):
    row[i:i+2]=row[j:j+2]=1

class Grid:
 def __init__(self,d,k):
    self.d=d; self.k=k
    self.world=np.array(list(product(range(k),repeat=d)))
    self.state=t=np.array(list(product(range(k+1),repeat=d)))
    self.place=place=(k+1)**np.arange(d-1,-1,-1)
    self.leaf=self.world@place
    self.bits=(np.arange(2**d)[:,None]>>np.arange(d))&1
    self.level=[]
    for n in range(1,d+1):
        ix=np.where((t==k).sum(1)==n)[0]
        cols=np.where(t[ix]==k)[1].reshape(-1,n)
        ch=ix[:,None,None]-(k-np.arange(k))*place[cols][:,:,None]
        self.level.append((ix,cols,ch))
 def reduce(self,x,op):
    a=np.empty((len(x),len(self.state)),x.dtype)
    a[:,self.leaf]=x
    for ix,_,ch in self.level:a[:,ix]=op.reduce(a[:,ch[:,0]],axis=2)
    return a
 def replay(self,code):
    rows=np.arange(len(code))[:,None]; worlds=np.arange(len(self.world))[None,:]
    s=np.full((len(code),len(self.world)),len(self.state)-1)
    mask=np.zeros_like(s)
    for i in range(self.d):
        a=code[rows,s].astype(int); assert (a>=0).all()
        j=np.maximum(a-45,0); move=a>=45
        assert (self.state[s[move],j[move]]==self.k).all()
        mask|=move<<j
        s-=move*(self.k-self.world[worlds,j])*self.place[j]
    a=code[rows,s];assert ((0<=a)&(a<45)).all()
    return a,mask

class Problem:
 def __init__(self,g,u,pr,eps):
    self.g=g;self.u=u;self.pr=pr;self.eps=eps
    assert (pr>0).all() and np.allclose(pr.sum(1),1)
    self.mass=g.reduce(pr,np.add)
    shape=(*self.mass.shape,45)
    worst=np.empty(shape,np.int32); avg=np.empty(shape,float)
    exact=np.empty(self.mass.shape,np.int16)
    gap=u.max(2,keepdims=True)-u
    worst[:,g.leaf]=gap;avg[:,g.leaf]=gap*pr[:,:,None]
    exact[:,g.leaf]=u.argmax(2)
    for ix,cols,ch in g.level:
        edges=ch[:,0]
        worst[:,ix]=worst[:,edges].max(2);avg[:,ix]=avg[:,edges].sum(2)
        a=exact[:,edges]
        exact[:,ix]=np.where(a.min(2)==a.max(2),a[:,:,0],-1)
    self.exact=exact
    avg[worst>eps]=np.inf
    self.stop=avg.argmin(2).astype(np.int16)
    self.loss=avg.min(2)
    self.stop[~np.isfinite(self.loss)]=-1
 def solve(self,cost,mode,ref=None,order=None,greedy=False):
    g=self.g;cost=np.array(cost);assert (cost>0).all()
    fee=g.bits@cost
    if mode=='subset':meet=g.reduce(ref,np.bitwise_and)
    if mode=='budget':
        limit=g.reduce(fee[ref],np.minimum)
        valid=((g.state!=g.k)@cost)[None,:]<=limit
    else: valid=np.ones_like(self.mass,bool)
    code=(self.exact if mode=='exact' else self.stop).copy()
    v=np.where(valid,0.,np.inf)
    r=np.zeros_like(v) if mode=='exact' else self.loss.copy()
    for ix,cols,ch in g.level:
        c=v[:,ch].sum(3)+self.mass[:,ix,None]*cost[cols]
        if mode=='subset':c[(meet[:,ix,None]&(1<<cols))==0]=np.inf
        elif mode=='prefix':c[order[:,ix,None]!=cols]=np.inf
        elif mode not in ('budget','free','exact'):raise ValueError(mode)
        q=r[:,ch].sum(3)
        low=c.min(2)
        tie=np.isclose(c,low[:,:,None],rtol=1e-12,atol=1e-16)
        pick=np.where(tie,q,np.inf).argmin(2)
        if greedy:pick=np.where(np.isfinite(c),cost[cols],np.inf).argmin(2)
        stop=code[:,ix]>=0
        v[:,ix]=np.where(valid[:,ix],np.where(stop,0,np.take_along_axis(c,pick[:,:,None],2)[:,:,0]),np.inf)
        r[:,ix]=np.where(stop,r[:,ix],np.take_along_axis(q,pick[:,:,None],2)[:,:,0])
        code[:,ix]=np.where(stop,code[:,ix],np.where(np.isfinite(v[:,ix]),45+cols[np.arange(len(ix)),pick],-1))
    code[~valid]=-1
    assert np.isfinite(v[:,-1]).all()
    a,m=g.replay(code)
    assert np.allclose((fee[m]*self.pr).sum(1),v[:,-1])
    if mode=='budget':assert (fee[m]<=fee[ref]).all()
    if mode=='subset':assert ((m&~ref)==0).all()
    if mode=='exact':assert np.array_equal(a,self.u.argmax(2))
    gap=self.u.max(2)-np.take_along_axis(self.u,a[:,:,None],2)[:,:,0]
    assert gap.max()<=self.eps
    return a,m,code.astype('i1'),v[:,-1]

def decide(code,context,read,k=2,d=8):
    """read(j) returns one discrete value, called only for requested features."""
    state=(k+1)**d-1; path=[]
    for step in range(d+1):
        a=int(code[context,state])
        if 0<=a<45:return tuple(i+9 for i in windows[a]),path
        j=a-45
        if j in path or not 0<=j<d:raise ValueError('invalid path')
        path.append(j);b=int(read(j))
        if not 0<=b<k:raise ValueError('invalid input')
        state-=(k-b)*(k+1)**(d-j-1)
    raise ValueError('no decision')
