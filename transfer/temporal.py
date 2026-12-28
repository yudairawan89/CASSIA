"""CASSIA-T. Predictions see the calendar, preceding realized outcomes and purchased sensors."""
import numpy as np,pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from cassia_b import A
from route import weights,paths,models
from pathlib import Path

def design(D):
 y=D['y']; dates=pd.DatetimeIndex(D['date']); n=len(y); c=D['cal']
 dow,wd,holiday,month=c.T
 phase=(dates.dayofyear.to_numpy()-1)*2*np.pi/365.25
 cyc=np.stack([np.sin(phase),np.cos(phase),np.sin(2*phase),np.cos(2*phase)],1)
 t=(dates-dates[0]).days.to_numpy()/365.25
 # previous eligible observations only
 h=pd.DataFrame(y).shift(1)
 prev=h.fillna(0).values
 week=pd.DataFrame(y,index=dates).reindex(dates-pd.Timedelta('7D')).values
 week=np.where(np.isnan(week),prev,week)
 av=h.rolling(7,min_periods=1).mean().fillna(0).values
 same=np.zeros_like(y);same7=same.copy()
 for i in range(1,n):
  for w,out,k in [(wd,same,14),(dow,same7,4)]:
   ix=np.where(w[:i]==w[i])[0][-k:]
   out[i]=y[ix].mean(0) if len(ix) else av[i]
 calendar=np.c_[np.eye(7)[dow],wd,holiday,cyc,t,wd[:,None]*cyc]
 X=np.c_[calendar,prev,week,av,same,same7]
 return X,week,same,same7

def richer(D,X,P):
 l,r=[int(P[j]) for j in ('l','r')]; x=D['x'][:r];n,d=x.shape; y=D['y'][:l].copy().astype(float)
 scale=float(P['scale']); assert scale>0
 for i in [0,1]:y[:,i::2]-=y[:,i::2].mean(1,keepdims=True)
 y/=scale
 rng=np.random.default_rng(906)
 train=np.vstack([np.zeros((l,d),bool),np.ones((l,d),bool),rng.random((l,d))<.5])
 masks=np.concatenate([P['mask'],np.ones((r-l,1,d),bool)],1).reshape(-1,d)
 z=(x-np.median(x[:l],0))/np.maximum(x[:l].std(0),1e-7)
 def enc(h,s,m):
  v=np.where(m,s,0.)
  return np.c_[h,m,v,v*h[:,7:8],np.tanh(v)]
 U=enc(np.tile(X[:l],(3,1)),np.tile(z[:l],(3,1)),train)
 V=enc(np.repeat(X[l:r],d+2,axis=0),np.repeat(z[l:r],d+2,axis=0),masks)
 sc=StandardScaler().fit(U)
 R=Ridge(alpha=150).fit(sc.transform(U),np.tile(y,(3,1))).predict(sc.transform(V))
 # calendar + temporal ensemble trained on historical outcomes
 forest=ExtraTreesRegressor(n_estimators=72,min_samples_leaf=6,max_features=.55,random_state=1906,n_jobs=1)
 E=forest.fit(U,np.tile(y,(3,1))).predict(V)
 return np.stack([R,E]).reshape(2,r-l,d+2,12)@A.T

def candidate(D,name):
 X,week,same,same7=design(D); U=D['y']@A.T; d=len(D['price']);past=[];folds=[]
 for i in range(4):
  with np.load('cache/'+name+'_'+str(i)+'.cache') as f:P=dict(f)
  l,r=int(P['l']),int(P['r']);n=r-l;ii=np.arange(n)
  w=weights(past);R,_=paths(D,P,w); G=U[l:r].max(1,keepdims=True)-U[l:r]
  if i<3:past.append([G[ii,R[k][0]].mean()/P['scale'] for k in models])
  base=np.einsum('i,ijkl->jkl',w,P['pred']@A.T)
  ridge,trees=richer(D,X,P)
  hist=(.5*same7[l:r]+.5*same[l:r])@A.T/P['scale']
  hist-=hist.mean(1,keepdims=True)
  # all routes are functions of visible values only
  stack=np.stack([base,ridge,trees,np.broadcast_to(hist[:,None,:],base.shape),
                  .35*base+.2*ridge+.35*trees+.1*hist[:,None,:]],axis=2)
  loss=np.take_along_axis(G[:,None,None,:],stack.argmax(3)[...,None],axis=3)[...,0]/P['scale']
  fee=P['mask']@D['price']
  folds.append((stack,loss,fee,G/P['scale']))
 # lock a single blend across depths using pretest losses
 L=np.vstack([f[1] for f in folds[:3]])[:,:d+1].mean((0,1))
 w=np.exp(-(L-L.min())/max(.001,.1*L.mean()));w=.7*w/w.sum()+.3/5
 def blend(f):
  a=np.einsum('ijkl,k->ijl',f[0],w)
  best=a.argmax(2)
  reg=np.take_along_axis(f[3],best,axis=1)
  gap=np.diff(np.partition(a,-2,axis=2)[:,:,-2:],axis=2)[:,:,0]
  return a,best,reg,gap
 val=[blend(f) for f in folds[:3]]
 loss=np.vstack([z[2] for z in val]);conf=np.vstack([z[3] for z in val])
 fee=np.vstack([z[2] for z in folds[:3]])/sum(D['price'])
 scores,acts,_,gap=blend(folds[-1]);n=len(acts)
 # Forward stopping. At each nonterminal prefix compare estimated gain at B terminal
 # vs current action in two confidence strata, shrunk toward global paired gain.
 def stop(price):
  depth=np.full(n,d,int)
  for j in range(d-1,-1,-1):
   active=fee[:,-1]>fee[:,j]
   if not active.any():depth[:]=j;continue
   delta=loss[:,j]-loss[:,d]-price*(fee[:,-1]-fee[:,j])
   avg=delta[active].mean()
   q=np.median(conf[active,j])
   for side in [False,True]:
    ix=active&((conf[:,j]>q)==side)
    est=(delta[ix].sum()+40*avg)/(ix.sum()+40)
    if est<=0:depth[(gap[:,j]>q)==side]=j
  return depth
 other={k:(a,c) for k,(a,c,_) in R.items() if k in ['B','W0','FullW','FullRF','FullCat','FullXGB','FullLGBM','FullET','Gate0.01','fixed','work']}
 for k,q in [('Week',week),('Recent',same),('SameDay',same7)]:other[k]=((q[l:r]@A.T).argmax(1),np.zeros(n))
 for k,j in [('T-free',0),('T-path',d),('T-full',d+1),('T',stop(.02)),('T-low',stop(.005)),('T-high',stop(.05))]:
  cost=np.full(n,sum(D['price'])) if np.ndim(j)==0 and j==d+1 else folds[-1][2][ii,j]
  other[k]=(acts[ii,j],cost)
 for j,k in enumerate(['W-path','Ridge-path','ET-path','Hist','Mean-path']):
  other[k]=(stack[:,d,j].argmax(1),folds[-1][2][:,-1] if k!='Hist' else np.zeros(n))
 return other,scores,folds[-1][2],w
