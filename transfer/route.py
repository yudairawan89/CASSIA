"""Selection using chronological calibration only. Scores for any prefix use that prefix alone."""
import numpy as np,pandas as pd
from pathlib import Path
from cassia_b import A
import sys
models=['RF','ET','XGB','LGBM','Cat']
def weights(past):
    if not past:return np.full(5,.2)
    gap=np.mean(past,axis=0)
    w=np.exp(-(gap-gap.min())/max(.001,.12*gap.mean()))
    return .5*w/w.sum()+.1
def paths(D,P,w):
    pr=P['pred']@A.T
    mean=np.einsum('i,ijkl->jkl',w,pr)
    choices=mean.argmax(-1)
    # Weighted opportunity loss of the common action across component predictors.
    risk=np.einsum('i,ijk->jk',w,pr.max(3))-mean.max(2)
    n,d=len(choices),len(D['price']);ii=np.arange(n)
    masks=P['mask'];fee=masks@D['price']
    R={}
    def add(k,act,t):
        t=np.broadcast_to(t,(n,))
        R[k]=(act,fee[ii,t],t)
    for j in ('fixed','work'):add(j,P[j],0)
    add('B',P['ref'],d)
    for j in range(d+1):
        if j in (0,1,2,4,d):add('W'+str(j),choices[:,j],j)
    for tol in (.0005,.002,.005,.01):
        accept=risk[:,:d+1]<=tol;accept[:,-1]=True
        t=accept.argmax(1)
        add('Gate'+str(tol),choices[ii,t],t)
    for j,key in enumerate(models):
        add(key,pr[j,:,d].argmax(1),d)
        R['Full'+key]=(pr[j,:,-1].argmax(1),np.full(n,D['price'].sum()),np.full(n,d+1))
    R['FullW']=(choices[:,-1],np.full(n,D['price'].sum()),np.full(n,d+1))
    add('Equal',pr[:,:,d].mean(0).argmax(1),d)
    return R,choices
def select(L,C,alpha,gamma,allow):
    ind=np.asarray(allow)
    obj=L.mean(0)+alpha*C.mean(0)+gamma*L.std(0)
    return ind[obj[ind].argmin()]
def run(f):
    D=dict(np.load(f));group=str(D['group']);name=f.stem;d=len(D['price'])
    past=[];loss=[];cost=[];foldrows=[];weightslog=[]
    for i in range(4):
        P=dict(np.load('cache/'+name+'_'+str(i)+'.cache'))
        w=weights(past);R,choices=paths(D,P,w)
        sl=slice(int(P['l']),int(P['r']));n=int(P['r']-P['l']);ii=np.arange(n)
        keys=list(R)
        sel=[j for j,k in enumerate(keys) if not k.startswith('Full') and k!='Equal']
        weightslog.append([name,i,*w])
        if i<3:
            u=D['y'][sl]@A.T;gap=(u.max(1,keepdims=True)-u)/P['scale']
            loss.append([gap[ii,a].mean() for a,c,t in R.values()])
            cost.append([c.mean()/sum(D['price']) for a,c,t in R.values()])
            past.append([loss[-1][keys.index(m)] for m in models])
            foldrows.extend([[name,i,k,float(loss[-1][j]),float(cost[-1][j])] for j,k in enumerate(keys)])
    L,C=map(np.array,(loss,cost))
    # Calibrate penalties prequentially on the last two validation blocks.
    # The common yardstick prices all sensors together at 2% of training scale.
    def calibrate(pool,aa=(.01,.02,.05),gg=(0,.25,.5)):
        trial=[]
        for a in aa:
            for g in gg:
                vals=[]
                for t in [1,2]:
                    j=select(L[:t],C[:t],a,g,pool)
                    vals.append(L[t,j]+.02*C[t,j])
                trial.append((np.mean(vals),abs(a-.02),abs(g-.25),a,g))
        a,g=min(trial)[-2:]
        return keys[select(L,C,a,g,pool)],a,g
    k,alpha,gamma=calibrate(sel)
    variants={'MO':k,'NoCost':calibrate(sel,[0])[0],'NoRisk':calibrate(sel,gg=[0])[0],
              'NoGate':calibrate([j for j in sel if not keys[j].startswith('Gate')])[0],
              'NoFree':calibrate([j for j in sel if keys[j] not in ['fixed','work','W0']])[0],
              'Simple':calibrate([keys.index(q) for q in ['B','fixed','work']])[0]}
    a,c,t=R[k]
    # Missing sensor stress: independently unavailable before purchase, fallback at last complete prefix.
    assert (c<=R['B'][1]).all()
    cap=P['mask'][ii,t];assert not (cap&~P['mask'][:,-1]).any()
    u=D['y'][sl]@A.T;oracle=u.max(1)
    def regret(act):return oracle-u[ii,act]
    dates=D['date'][sl]
    summary=[]
    for j,(ac,co,dep) in R.items():
        summary.append([group,name,j,n,co.sum(),regret(ac).sum(),(regret(ac)<1e-8).sum(),j])
    for label,key in variants.items():
        ac,co,dep=R[key]
        summary.append([group,name,label,n,co.sum(),regret(ac).sum(),(regret(ac)<1e-8).sum(),key])
    s=[]
    for rate in [.1,.3]:
        rng=np.random.default_rng(906)
        for m in range(50):
            fail=rng.random((n,d))<rate
            bad=(P['mask']&fail[:,None,:]).any(2)
            first=np.where(bad.any(1),bad.argmax(1)-1,d)
            j=np.minimum(first,t)
            act=np.where(first<t,choices[ii,j],a)
            s.append([group,name,rate,m,(first<t).sum(),(P['mask'][ii,j]@D['price']).sum(),regret(act).sum()])
    diff=P['u'].max(1)-P['u'][ii,a]
    factor=10000 if name=='Sceaux' else 100
    trace=pd.DataFrame(dict(group=group,site=name,date=dates,scale=P['scale'],act=a,reads=cap.sum(1),gap=diff/factor,above=diff>P['scale']*.01*factor+1.e-8))
    for label in ['B','fixed','work','FullW','FullRF','MO','Simple','W'+str(d)]:
        act,co,dep=R[variants.get(label,label)]
        trace[label]=regret(act);trace['c'+label]=co
    return trace,summary,s,foldrows,weightslog,[group,name,k,alpha,gamma,*w]
if __name__=='__main__':
    out=Path('results');out.mkdir(exist_ok=True)
    mode=sys.argv[1]
    data=[run(f) for f in sorted(Path('cache').glob('*.npz')) if (f.stem=='Sceaux')==(mode=='new')]
    traces,summary,s,folds,ws,sel=zip(*data)
    def put(t,cols,key):
        b=pd.DataFrame([r for a in t for r in a],columns=cols.split())
        b.to_csv(out/(mode+'_'+key+'.csv'),index=False)
        return b
    table=put(summary,'group site method n cost total optimal route','models')
    z=put(s,'group site missing rep fallback cost total','stress')
    z.groupby(['group','missing','rep'])[['fallback','cost','total']].sum().groupby(level=[0,1]).mean().to_csv(out/(mode+'_missing.csv'))
    put(folds,'site fold route gap cost','validation')
    put(ws,'site fold RF ET XGB LGBM Cat','weights')
    print(put([sel],'group site route alpha gamma RF ET XGB LGBM Cat','choices').round(4).to_string(index=False))
    df=pd.concat(traces);df.to_csv(out/(mode+'_daily.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
    l=table.groupby(['group','method'])[['n','cost','total','optimal']].sum()
    l['regret']=l.total/l.n;l.to_csv(out/(mode+'_pooled.csv'))
    print(l.reset_index().query("method in ['B','MO','Simple','FullW','fixed','work']").round(3).to_string(index=False))
