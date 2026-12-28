from cassia_b import Grid,Problem,A
from sklearn.ensemble import RandomForestRegressor
import numpy as np, sys,os
def build(D,l,r,up):
    x,y,c=D['x'][:r],D['y'][:l],D['cal'][:r]
    group=str(D['group']);d=x.shape[1];cost=D['price']
    if d==5 and up=="legacy":
        if up not in sys.path:sys.path.insert(0,up)
        import policy
        grid,idx=np.unique(c[l:r],axis=0,return_inverse=True)
        z=policy.fit((None,c[:l],x[:l],y),np.ones(l,bool),grid)
        u,pr,scale,ref=[z[k] for k in ['u','pr','scale','ref']]
        values=policy.quantize(x[l:],z['cuts']);g=Grid(d,3)
        p=Problem(g,u,pr,scale)
    else:
        g=Grid(d,2)
        values=(x>np.median(x[:l],axis=0)).astype(int)
        month=(c[:,3]-1 if group=='Beijing' else (c[:,0]+6)%7)
        m=12 if group=='Beijing' else 7
        tr=month[:l];idx=month[l:]
        model=RandomForestRegressor(n_estimators=100,min_samples_leaf=6,random_state=906,n_jobs=1).fit(np.c_[tr+1,values[:l]],y)
        full=np.c_[np.repeat(np.arange(1,m+1),2**d),np.tile(g.world,(m,1))]
        # All B scores are in hundredths except Sceaux (ten-thousandths).
        fact=10000 if group=='Sceaux' else 100
        u=np.rint(fact*(model.predict(full)@A.T)).astype(np.int32).reshape(m,2**d,45)
        hist=np.zeros((m,2**d));np.add.at(hist,(tr,values[:l]@(2**np.arange(d-1,-1,-1))),1)
        pr=.9*hist/np.maximum(1,hist.sum(1,keepdims=True))+.1/(2**d)
        pr[hist.sum(1)==0]=1/(2**d)
        scale=np.median((y@A.T).max(1))*fact/100
        p=Problem(g,u,pr,scale)
        ref=p.solve([1]*d,'exact')[1];values=values[l:]
    a,mask,code,_=p.solve(cost,'budget',ref)
    i=idx,values@(g.k**np.arange(d-1,-1,-1))
    ids=np.arange(len(idx));s=np.full(len(idx),len(g.state)-1)
    prefix=np.zeros((len(idx),d+1),int)
    for k in range(d):
        act=code[idx,s].astype(int)
        j=np.maximum(0,act-45);move=act>=45
        prefix[:,k+1]=prefix[:,k]|(move<<j)
        s-=move*(g.k-values[ids,j])*g.place[j]
    assert np.array_equal(prefix[:,-1],mask[i]) and np.array_equal(code[idx,s],a[i])
    return a[i],g.bits[prefix].astype(bool),u[i]
