import os,sys,warnings
from pathlib import Path
import numpy as np
from base import build,A
from sklearn.ensemble import RandomForestRegressor,ExtraTreesRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from sklearn.decomposition import PCA
warnings.filterwarnings('ignore',message='X does not have valid feature names')
def predict(X,target,Z):
    # Regress the components of the schedule-relevant shape, not the absolute load.
    p=PCA(n_components=5,svd_solver='full').fit(target)
    ys=p.transform(target)
    for cls in [RandomForestRegressor,ExtraTreesRegressor]:
        yield cls(n_estimators=72,min_samples_leaf=8,random_state=906,n_jobs=1).fit(X,target).predict(Z)
    for model in (XGBRegressor(n_estimators=55,max_depth=4,learning_rate=.07,random_state=906,n_jobs=1,tree_method='hist'),
                  LGBMRegressor(n_estimators=55,num_leaves=12,learning_rate=.07,random_state=906,n_jobs=1,verbosity=-1,force_col_wise=True)):
        score=np.column_stack([model.fit(X,ys[:,j]).predict(Z) for j in range(5)])
        yield p.inverse_transform(score)
    model=CatBoostRegressor(iterations=80,depth=5,learning_rate=.09,loss_function='MultiRMSE',random_seed=906,thread_count=1,verbose=False,allow_writing_files=False)
    yield p.inverse_transform(model.fit(X,ys).predict(Z,thread_count=1))
def masked(c,x,ms):
    angle=c[:,3]*np.pi/6
    cal=np.c_[c,np.cos(angle),np.sin(angle)]
    return np.c_[cal,ms.astype(int),np.where(ms,x,0.)]
def fold(D,l,r,up,stress=False):
    a,ms,u=build(D,l,r,up)
    x,y,c=D['x'][:r].astype(float),D['y'][:l].astype(float),D['cal'][:r]
    med=np.median(x[:l],axis=0);x=(x-med)/np.maximum(x[:l].std(0),1e-6)
    n,d=x.shape
    rng=np.random.default_rng(906)
    mask=np.vstack([np.zeros((l,d),bool),np.ones((l,d),bool),rng.random((2*l,d))<rng.uniform(.1,.9,(2*l,1))])
    X=masked(np.tile(c[:l],(4,1)),np.tile(x[:l],(4,1)),mask)
    yy=y.copy()
    for parity in (0,1):yy[:,parity::2]-=y[:,parity::2].mean(1,keepdims=True)
    scale=np.median((y@A.T).max(1))
    yy/=np.sqrt(np.maximum(.1*scale,y.mean(1,keepdims=True)*4)/scale)*scale
    Y=np.tile(yy,(4,1))
    masks=np.concatenate([ms,np.ones_like(ms[:,:1])],1)
    Z=masked(np.repeat(c[l:],d+2,axis=0),np.repeat(x[l:],d+2,axis=0),masks.reshape(-1,d))
    pr=np.stack(list(predict(X,Y,Z))).reshape(5,r-l,d+2,12)
    mean=y.mean(0)@A.T
    wd=np.array([(y[c[:l,1]==w].mean(0)@A.T if (c[:l,1]==w).any() else mean) for w in [0,1]])
    cal=wd[c[l:,1]].argmax(1)
    return dict(pred=pr,mask=ms,ref=a,u=u,scale=scale,fixed=np.full(r-l,mean.argmax()),work=cal,l=l,r=r)
if __name__=='__main__':
    pk=Path(sys.argv[1]);D=dict(np.load(pk));n=int(D['n']);b=[int(n*v) for v in [.55,.7,.85,1]]+[len(D['x'])]
    for i,(l,r) in enumerate(zip(b,b[1:])):
        f=Path('cache')/(pk.stem+'_'+str(i)+'.cache')
        with f.open('wb') as h:np.savez(h,**fold(D,l,r,sys.argv[2]))
        print(pk.stem,i,l,r,flush=True)
