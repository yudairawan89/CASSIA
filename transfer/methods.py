"""R3 single-series experiment. Selection uses the validation table only."""
import numpy as np,pandas as pd,sys
from pathlib import Path
from cassia_b import A
from teacher import build
from risk import RiskPlan
from redeem import select,pricecurve,prelease
from relative import ordered,solve
from frontier import frontier
import aco
from itertools import product
OUT=Path('results'); OUT.mkdir(exist_ok=True)
GRID={'G%d%d%d'%(int(100*t),int(100*e),int(100*k)):(t,e,k)
      for t,e,k in product([.06,.12],[0.,.02,.08],[0.,.45])}
def pick(z):
    base=z.loc['B']
    q=z.loc[list(GRID)].copy()
    cols=['regret','fee','viol']
    x=q[cols].to_numpy()
    q['front']=[not ((x<=r).all(1)&(x<r).any(1)).any() for r in x]
    q['loss']=.50*q.regret/max(1e-10,base.regret)+.35*q.fee/max(1,base.fee)+.15*q.viol/(.05*base.n)
    return q,q[q.front].sort_values(['loss','viol','fee','regret'],kind='stable').index[0]
def experiment(name,stress=False):
    val=name.endswith('_val')
    suffix='_stress' if stress else ''
    D=dict(np.load('cache/'+name+'.npz'));n=int(D['n'])
    F=np.load('bank/'+name+'.npz')['free']
    d=len(D['price'])
    price=D['price'] if not stress else np.where(np.arange(d)%2==0,5,1)
    D['price']=price
    g,ctx,bits,u,pr,eps,ba,bm,bc=build(D,n,len(D['x']),'')
    assert eps>0
    m=len(ctx); ids=np.arange(m)
    index=(ctx,bits@(2**np.arange(d-1,-1,-1)))
    caps=(g.bits@price)[bm];cap=caps[index];U=u[index]
    y=D['y'][n:]@A.T
    log=dict(site=name,group=str(D['group']),date=D['date'][n:])
    rows={}
    def record(k,arr,controlled=True):
        a,c,r,alt,mask=arr.T
        v=(U.max(1)-U[ids,a]>eps).astype(int)
        regret=y.max(1)-y[ids,a]
        assert (c==g.bits[mask]@price).all() and (c<=cap).all()
        state=np.where(g.bits[mask]==1,bits,2)@g.place
        # Reconstruct compatibility and certificates without the planner.
        z=((g.world[None,:,:]==bits[:,None,:])|~g.bits[mask][:,None,:].astype(bool)).all(2)
        gap=u[ctx].max(2)-u[ctx,:,a]
        assert np.array_equal(((gap>eps)&z).any(1),r)
        assert (c<=np.where(z,caps[ctx],np.inf).min(1)).all() and (v<=r).all()
        if controlled:
            assert (np.cumsum(r)<=(ids+1)//20).all()
            assert ((c==cap)|(((ids+1)//20-np.cumsum(r)+r)>0)).all()
        for prefix,values in zip(['','a_','fee_','rel_','v_','mask_','alt_'],[regret,a,c,r,v,mask,alt]):
            log[prefix+k]=values
        rows[k]=[m,regret.sum(),c.sum(),v.sum(),r.sum(),(c<cap).sum(),((c<cap)&(r==0)).sum()]
    ref=np.c_[ba[index],cap,np.zeros((m,2),int),bm[index]]
    record('B',ref)
    root=(bc[ctx,-1]>=45)
    assert np.array_equal(root,cap>0)
    mix=F.argmax(1)
    mixrel=(g.reduce((u.max(2,keepdims=True)-u).transpose(0,2,1).reshape(-1,len(g.world)),np.maximum)[:,-1].reshape(len(u),45)[ctx,mix]>eps)
    free=np.c_[mix,np.zeros(m,int),mixrel,np.zeros((m,2),int)]
    record('Mix',free,False)
    first=ref.copy();spend=0
    for i in ids:
        if root[i] and (i+1)//20>spend:
            first[i]=free[i];spend+=1
    assert spend==min(t//20+root[t:].sum() for t in range(m+1))
    record('First',first)
    # Ex-post attainable certified costs. Check each query before its answer.
    best=cap.copy()
    for c in np.unique(ctx):
        I=np.flatnonzero(ctx==c)
        cost=(g.state!=2)@price
        limit=g.reduce(caps[c:c+1],np.minimum)[0]
        reachable=np.zeros(len(cost),bool);reachable[-1]=True
        for ix,col,ch in reversed(g.level):
            ok=(cost[ix,None]+price[col]<=limit[ix,None])&reachable[ix,None]
            reachable[ch[ok].ravel()]=True
        safe=g.reduce((u[c].max(1,keepdims=True)-u[c]).T,np.maximum).min(0)<=eps
        s=(2-(2-bits[I,None,:])*g.bits[None,:,:])@g.place
        best[I]=np.where((safe&reachable)[s],cost[s],price.sum()+1).min(1)
    assert (best<=cap).all()
    log['min_cert']=best
    checks=0
    def run(tau,eta,kappa,labels,mode='full'):
        nonlocal checks
        conf={}; b=np.zeros(m); rho=np.zeros(m); Q=np.zeros((3,m,5),int)
        def dp(p,pen,rank):
            if mode=='entropy':return solve(p,pen,tau*p.fee/price.sum(),rank)
            return p.solve(pen,tau,restricted=mode=='path')
        for c in np.unique(ctx):
            I=np.flatnonzero(ctx==c)
            p=RiskPlan(g,u[c],pr[c],eps,caps[c],price,bc[c],F[I],kappa=kappa,eta=eta)
            rank=ordered(p,u[c].argmax(1),pr[c],'IG') if mode=='entropy' else None
            v0,a0=dp(p,np.inf,rank);v1,a1=dp(p,0.,rank)
            if mode!='entropy':assert np.all(v1>=v0-1e-10)
            b[I]=np.maximum(0,v1-v0)
            assert np.all(prelease(p,a0,pr[c],caps[c],u[c],eps)==0)
            rho[I]=prelease(p,a1,pr[c],caps[c],u[c],eps)
            checks+=2*len(I)*len(g.world)
            if mode=='aco':
                tables=aco.prepare(p,caps[c])
                strict=a0
                a0=aco.decide(p,np.inf,tau,tables,strict)
                a1=aco.decide(p,0.,tau,tables,strict)
                assert np.all(prelease(p,a0,pr[c],caps[c],u[c],eps)==0)
                prelease(p,a1,pr[c],caps[c],u[c],eps)
                checks+=2*len(I)*len(g.world)
            else:tables=strict=None
            Q[0,I]=p.walk(a0,bits[I]); Q[2,I]=p.walk(a1,bits[I])
            conf[c]=p,I,rank,tables,strict
        if 'Timer' in labels:record('Strict',Q[0])
        assert np.array_equal(Q[0,:,1],cap)
        for k in labels:
            if k=='Plan':
                penalty=np.array([.93*np.quantile(b[max(0,j-120):j],.90) if j else 0 for j in ids])
            else:
                penalty=pricecurve(b,rho if k in ('Reserve','Fixed','Entropy') else np.ones(m))
            for c,(p,I,rank,tables,strict) in conf.items():
                if mode=='aco':a=aco.decide(p,penalty[I],tau,tables,strict)
                else:_,a=dp(p,penalty[I],rank)
                r=prelease(p,a,pr[c],caps[c],u[c],eps)
                if mode in ('full','path'):assert (r<=rho[I]+1e-8).all()
                checks+=len(I)*len(g.world)
                Q[1,I]=p.walk(a,bits[I])
            out=select(*Q,None,None,0)
            if mode=='path':assert ((out[:,1]==cap)|(out[:,2]>0)).all()
            record(k,out)
            log['quote_'+k]=penalty
    for k,setting in GRID.items():
        labels=[k]
        if setting==(.12,0.,.45):labels+=['Timer','Reserve']
        if setting==(.06,0.,.45):labels+=['Plan']
        run(*setting,labels)
    if not val:
        run(.12,0.,.45,['Fixed'],'path')
        run(.12,0.,.45,['Entropy'],'entropy')
        run(.12,0.,.45,['ACO'],'aco')
    summary=pd.DataFrame.from_dict(rows,orient='index',columns='n regret fee viol releases cheaper cert'.split())
    summary.index.name='policy'
    if val:
        q,choice=pick(summary)
        q['selected']=q.index==choice
        q.to_csv(OUT/(name+'.csv'))
    else:
        chosen=pd.read_csv(OUT/(name+'_val.csv'),index_col='policy')
        choice=chosen.index[chosen.selected].item()
        t,e,k=GRID[choice]
        for label,key in [('Pareto',choice),('NoRisk',(t,0.,k)),('NoSignal',(t,e,0.)),('MatchedFixed',None)]:
            if key is None:
                run(t,e,k,['MatchedFixed'],'path')
                continue
            if isinstance(key,tuple):key=next(h for h,s in GRID.items() if s==key)
            for pre in ('','a_','fee_','rel_','v_','mask_','alt_','quote_'):log[pre+label]=log[pre+key]
        assert np.array_equal(log['a_Timer'],log['a_G12045'])
        df=pd.DataFrame(log)
        assert (df.fee_Strict==cap).all()
        df.to_csv(OUT/(name+suffix+'.csv.gz'),index=False,compression=dict(method='gzip',mtime=0))
    info=dict(site=name,group=str(D['group']),n_train=n,n=m,dim=d,first=D['date'][n],last=D['date'][-1],choice=choice,
        path=spend,upper_count=int(frontier(cap,best,'count')),upper_gain=int(frontier(cap,best,'fee')),world_checks=checks)
    pd.DataFrame([info]).to_csv(OUT/(name+suffix+'.info'),index=False)
    print(name,suffix,'done',flush=True)
if __name__=='__main__':
    experiment(sys.argv[1], '--stress' in sys.argv)
