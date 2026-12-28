"""Sequential lab study. Each shadow policy only reads requested bits.
Run from this folder. Raw timing outcomes vary across runs."""
import sys,os,time,platform,json,zlib,random,hashlib,itertools
from pathlib import Path
import numpy as np,pandas as pd
from teacher import build
from risk import RiskPlan
from cassia_b import A
import aco
COST=np.arange(1,6);N=320;M=400;I=240
GRID=list(itertools.product([.06,.12],[0.,.02,.08],[0.,.45]))
WORK=['records','random','repeated']
METHODS=['B','Strict','First','Timer','Pareto','Fixed','ACO','NoRisk']
def payload(name):
    rng=random.Random(906)
    if name=='random':return rng.randbytes(20480)
    if name=='repeated':return (b'station,interval,demand,units,reading\n'*1000)[:20480]
    return b''.join(json.dumps(dict(site=k%37,interval=k//37,reading=rng.randrange(10000),flag=k%3)).encode()+b'\n' for k in range(600))[:20480]
def measure(b,reps=1):
    start=time.perf_counter_ns()
    for _ in range(reps):zlib.compress(b,5)
    return (time.perf_counter_ns()-start)/1000
def sample_x(b):return [measure(b[:4096*int(j)]) for j in COST]
def sample_y(b):return [measure(b[:16384],3) for _ in range(12)]
def refit(X,Y):
    D=dict(x=np.array(X),y=np.array(Y),cal=np.tile([1,1,0,1],(len(Y),1)),group='Lab',price=COST)
    g,_,_,u,pr,eps,ba,bm,bc=build(D,len(Y),len(Y),'')
    return g,u[0],pr[0],eps,ba[0],bm[0],bc[0],np.median(D['x'],0),np.median((D['y']@A.T).max(1))
def forecast(Y,scale):
    f=np.median(Y[-20:],axis=0)@A.T/scale
    return (f-f.mean())[None]
def walk(g,code,bits):
    s=len(g.state)-1;mask=0
    while code[s]>=45:
        j=int(code[s])-45
        assert g.state[s,j]==2
        mask|=1<<j
        s-=(2-int(bits[j]))*g.place[j]
    assert 0<=code[s]<45
    return int(code[s]),mask
def price(bids,t):
    v=0.
    if bids:
        for _ in range(19-t%20):v+=np.maximum(0,np.array(bids[-120:])-v).mean()
    return v
def routine(ref,Y,X,t,settings,hist,spent):
    g,u,pr,eps,ba,bm,bc,cuts,scale=ref
    bits=np.array(X)>cuts
    caps=(g.bits@COST)[bm]
    F=forecast(Y,scale);res={};memo={}
    for key,setting in settings.items():
        left=t//20-spent[key]
        assert left>=0
        if key in ('First','B'):
            if key=='First' and left and bc[-1]>=45:a,mask=int(F.argmax()),0
            else:a,mask=walk(g,bc,bits)
        else:
            tau,eta,kappa=setting;restrict=key=='Fixed'
            ix=(setting,restrict)
            if ix not in memo:
                p=RiskPlan(g,u,pr,eps,caps,COST,bc,F,kappa,eta)
                v0,a0=p.solve(np.inf,tau,restrict);v1,a1=p.solve(0.,tau,restrict)
                memo[ix]=p,a0,a1,float(max(0.,v1[0]-v0[0]))
            p,a0,a1,bid=memo[ix]
            lam=np.inf if key=='Strict' or left==0 else (0. if left>1 else price(hist[key],t))
            hist[key].append(bid)
            if key=='ACO':
                code=aco.decide(p,lam,tau,aco.prepare(p,caps),a0)
            elif lam==np.inf:code=a0
            elif lam==0.:code=a1
            else:code=p.solve(lam,tau,restrict)[1]
            full=np.full(len(g.state),-1,int);full[p.states]=code[0]
            a,mask=walk(g,full,bits)
        known=g.bits[mask].astype(bool);comp=(g.world[:,known]==bits[known]).all(1)
        gap=u.max(1)-u[:,a]
        rel=int((gap[comp]>eps).any());fee=int(g.bits[mask]@COST)
        assert fee<=caps[comp].min() and rel<=left
        spent[key]+=rel
        res[key]=dict(a=a,mask=int(mask),blocks=fee,release=rel)
    # Audit after all selections, unused bit values never enter forecast or query choice.
    w=int(bits@2**np.arange(g.d-1,-1,-1))
    for k,item in res.items():
        item['violation']=int(u[w].max()-u[w,item['a']]>eps)
        assert item['violation']<=item['release']
    return res
def scores(chosen,y):
    val=np.asarray(y)@A.T
    return {k:float(val.max()-val[d['a']]) for k,d in chosen.items()}
def empty(d):return {k:[] for k in d},{k:0 for k in d}
def select(X,Y):
    ref=refit(X[:I],Y[:I]);settings={'B':None,**{str(i):a for i,a in enumerate(GRID)}}
    h,s=empty(settings);rows=[]
    for j in range(I,N):
        z=routine(ref,Y[:j],X[j],j-I+1,settings,h,s)
        R=scores(z,Y[j])
        for k,v in z.items():rows.append([k,R[k],v['blocks'],v['violation']])
    a=pd.DataFrame(rows,columns='key R C V'.split()).groupby('key',sort=False).sum()
    loss=.50*a.R/max(a.R.B,1e-10)+.35*a.C/max(a.C.B,1)+.15*a.V/(.05*(N-I))
    a['loss']=loss
    i=int(a.drop(index='B').sort_values(['loss','V','C','R']).index[0])
    return i,a.reset_index().to_dict('records')
def dump(f,obj):
    f.write(json.dumps(obj,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())
def execute(name,root):
    b=payload(name);assert len(b)==20480
    X=[];Y=[]
    with open(root/(name+'.jsonl'),'x') as log:
        dump(log,dict(kind='start',unix_ns=time.time_ns(),payload_sha256=hashlib.sha256(b).hexdigest(),python=sys.version,system=platform.system(),zlib=zlib.ZLIB_RUNTIME_VERSION))
        for j in range(N):
            X.append(sample_x(b));Y.append(sample_y(b))
            dump(log,dict(kind='train',x=X[-1],y=Y[-1]))
        idx,table=select(X,Y)
        dump(log,dict(kind='locked',unix_ns=time.time_ns(),grid=GRID,selected=idx,values=table))
        ref=refit(X,Y);settings=policies(idx);hist,spent=empty(settings)
        for t in range(1,M+1):
            x=sample_x(b)
            z=routine(ref,Y,x,t,settings,hist,spent)
            dump(log,dict(kind='decision',t=t,x=x,decisions=z,unix_ns=time.time_ns()))
            start=time.time_ns();y=sample_y(b);Y.append(y)
            dump(log,dict(kind='outcome',t=t,y=y,begin_ns=start,end_ns=time.time_ns()))
    print('completed',name,flush=True)
def policies(idx):
    t,e,k=GRID[idx]
    return dict(zip(METHODS,[None,(.12,0.,.45),None,(.12,0.,.45),GRID[idx],GRID[idx],GRID[idx],(t,0.,k)]))
if __name__=='__main__':
    root=Path(sys.argv[1]);root.mkdir(exist_ok=False)
    for w in WORK:execute(w,root)
