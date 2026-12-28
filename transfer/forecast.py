"""Chronological free experts plus prefix-only learned predictions."""
from temporal import design, np, pd, Path, A, ExtraTreesRegressor, Ridge, StandardScaler
import sys
def centered(y):
 y=y.copy().astype(float)
 for p in (0,1):y[:,p::2]-=y[:,p::2].mean(1,keepdims=True)
 return y
def adapt(P,u,wd):
 # full outcome feedback for free experts only, one-day delay
 m,k,_=P.shape; out=[];weights=[];hist=[];rec=np.arange(m)
 for i in range(m):
  if i==0:w=np.ones(k)/k
  else:
   a=np.exp((rec[:i]-i)/42)*np.where(wd[:i]==wd[i],1.,.35)
   a/=a.sum()
   risk=a@np.array(hist)
   rel=np.exp(-(risk-risk.min())/max(.001,.16*risk.mean()))
   w=.9*rel/rel.sum()+.1/k
  out.append(w@P[i]);weights.append(w)
  hist.append(u[i].max()-u[i,P[i].argmax(1)])
 return np.stack(out),np.stack(weights)
def generate(f):
 D=dict(np.load(f));name=f.stem;Y=D['y'].astype(float);n=int(D['n']);X,_,same,same7=design(D)
 wd=D['cal'][:,1];dow=D['cal'][:,0];Dts=pd.DatetimeIndex(D['date'])
 YY=centered(Y);U=Y@A.T
 arr=[];future=[];masks=[];true=[];cold=int(n*.55)
 for i in range(4):
  with np.load(f.parent/(name+'_'+str(i)+'.cache')) as p:
   l,r=int(p['l']),int(p['r']);scale=float(p['scale'])
   assert scale>0
   # Free estimators always see only calendar and lag columns.
   sc=StandardScaler().fit(X[:l]);xx=sc.transform(X[:r]).clip(-6,6)
   target=YY[:l]/scale
   ridge=Ridge(alpha=50).fit(xx[:l],target).predict(xx[l:r])
   et=ExtraTreesRegressor(n_estimators=56,min_samples_leaf=5,max_features=.55,n_jobs=1,random_state=906).fit(X[:l],target).predict(X[l:r])
   rf=p['pred'].mean(0)[:,:-1,:];root=rf[:,0,:]
   # Adapt a regularized linear forecast after each completed outcome.
   Z=np.c_[np.ones(r),xx]
   a=np.arange(l);weight=.04+.96*np.exp((a-l)/84.)
   P=np.linalg.inv(Z[:l].T@(weight[:,None]*Z[:l])+35*np.eye(Z.shape[1]))
   coef=P@Z[:l].T@(weight[:,None]*target)
   rl=[];lags=[]
   for j in range(l,r):
    z=Z[j];q=z@coef;rl.append(q)
    pz=P@z;K=pz/(1+z@pz);coef+=np.outer(K,YY[j]/scale-q);P-=np.outer(K,pz)
    days=(Dts[j]-Dts[:j]).days.to_numpy()
    ix=np.flatnonzero(wd[:j]==wd[j])
    def mean(k):return YY[ix[-k:]].mean(0)/scale if len(ix) else YY[:j].mean(0)/scale
    seasons=np.minimum(days%365,365-days%365)
    a=np.exp(-days/35)+.6*np.exp(-seasons/22)*np.exp(-days/1400)
    a*=np.where(wd[:j]==wd[j],1.,.04)*np.where(dow[:j]==dow[j],2.5,1.)
    lags.append([mean(7),mean(28),a@YY[:j]/a.sum()/scale])
   v=np.stack([ridge,et,root,np.array(rl),*np.array(lags).transpose(1,0,2),
               .3*et+.25*ridge+.25*root+.2*np.array(rl)],1)
   arr.append(v@A.T);true.append(U[l:r]/scale);future.append(rf@A.T);masks.append(p['mask'])
 bank=np.vstack(arr);u=np.vstack(true);free,w=adapt(bank,u,wd[cold:])
 prefix=np.vstack(future);mask=np.vstack(masks)
 assert len(free)==len(Y)-cold
 # use shrinkage on each learned prefix; validation uses only the pre-test period
 fee=mask@D['price'];train=n-cold;rows=np.arange(len(free))
 grid=np.array([0.,.25,.5,.75,1.])
 scores=free[:,None,:]+grid[None,:,None]*(prefix[:,-1,None,:]-free[:,None,:])
 L=u[:train].max(1)[:,None]-u[:train][rows[:train,None],scores[:train].argmax(2)]
 j=(L.mean(0)+.0005*grid).argmin();mix=grid[j]
 paid=free[:,None,:]+mix*(prefix-free[:,None,:])
 paid=np.where((fee>0)[:,:,None],paid,free[:,None,:])
 acts=paid.argmax(2)
 g=u[rows[:,None],acts]
 # Read if predicted value of continuing exceeds price; stratify by margin
 # using only validation days, with a pooled prior of 32 observations.
 depth=np.full(len(Y)-n,fee.shape[1]-1)
 for z in reversed(range(fee.shape[1]-1)):
  active=fee[:train,-1]>fee[:train,z]
  if not active.any():depth[:]=z;continue
  gain=g[:train,-1]-g[:train,z]-.005*(fee[:train,-1]-fee[:train,z])/D['price'].sum()
  margin=np.diff(np.partition(paid[:,z],-2)[:,-2:],axis=1).ravel()
  cut=np.median(margin[:train][active])
  for hi in [False,True]:
   ids=active&((margin[:train]>cut)==hi)
   if gain[ids].sum()+32*gain[active].mean()<=0:depth[(margin[train:]>cut)==hi]=z
 out=dict(free=free[train:],equal=bank[train:].mean(1),weight=w[train:],chosen=acts[train:][np.arange(len(depth)),depth],
          fee=fee[train:][np.arange(len(depth)),depth],depth=depth,mix=mix,terminal=acts[train:,-1],val_loss=L.mean(0))
 np.savez_compressed('bank/'+name+'.npz',**out)
 print(name,'ready',flush=True)
if __name__=='__main__':
 for f in sys.argv[1:]:generate(Path(f))
