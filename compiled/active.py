"""Follow-up experiment, actual query execution. No outcomes are simulated.
Run in prospective/ after pilot.py. Only calibration segments are used from trial/."""
from pilot import *
def calibration(w,root):
    with open(root/(w+'.jsonl')) as f:
        first=next(f);train=[json.loads(next(f)) for _ in range(N)]
        k=json.loads(next(f))['selected']
    return [q['x'] for q in train],[q['y'] for q in train],k
def live(name,source,dest):
    X,Y,idx=calibration(name,source);ref=refit(X,Y)
    g,u,pr,eps,ba,bm,bc,cuts,scale=ref
    tau,eta,kappa=GRID[idx]
    cap=(g.bits@COST)[bm]
    b=payload(name);blocks=[b[:4096*int(j)] for j in COST]
    hist=[];spent=0;ys=Y.copy()
    order=[0,1]*(M//2);random.Random(1143+WORK.index(name)).shuffle(order)
    with open(dest/(name+'.jsonl'),'x') as log:
        dump(log,dict(kind='design',start=time.time_ns(),idx=idx,order=order))
        for t,flip in enumerate(order,1):
            for method in (['Pareto','B'] if flip else ['B','Pareto']):
                before=time.time_ns()
                start=time.perf_counter_ns()
                if method=='B':code=bc
                else:
                    F=forecast(ys,scale)
                    planner=RiskPlan(g,u,pr,eps,cap,COST,bc,F,kappa,eta)
                    v0,a0=planner.solve(np.inf,tau);v1,a1=planner.solve(0.,tau)
                    left=t//20-spent
                    a=a0 if left==0 else (a1 if left>1 else planner.solve(price(hist,t),tau)[1])
                    hist.append(float(max(0.,v1[0]-v0[0])))
                    code=np.full(len(g.state),-1,int);code[planner.states]=a[0]
                ready=time.perf_counter_ns()
                state=len(g.state)-1;calls=[];used=0
                while code[state]>=45:
                    j=int(code[state])-45
                    assert g.state[state,j]==2
                    latency=measure(blocks[j]);used+=len(blocks[j])
                    calls.append([j,len(blocks[j]),latency])
                    state-=(2-int(latency>cuts[j]))*g.place[j]
                selected=int(code[state]);assert 0<=selected<45
                debit=int(not planner.safe[planner.rev[state],selected]) if method=='Pareto' else 0
                spent+=debit
                end=time.perf_counter_ns()
                assert spent<=t//20
                match=((g.state[state]==2)|(g.state[state]==g.world)).all(1)
                floor=int(cap[match].min()*4096)
                assert used<=floor and debit==int(((u[match].max(1)-u[match,selected])>eps).any())
                dump(log,dict(kind='decision',method=method,t=t,start_ns=before,issued_ns=time.time_ns(),calls=calls,used=used,floor=floor,action=selected,debit=debit,setup_us=(ready-start)/1000,decision_us=(end-start)/1000))
                y0=time.time_ns();z=sample_y(b)
                dump(log,dict(kind='outcome',start=y0,stop=time.time_ns(),y=z))
                if method=='Pareto':ys.append(z)
    print('complete',name,flush=True)
if __name__=='__main__':
    src=Path(sys.argv[1]);dest=Path(sys.argv[2]);dest.mkdir(exist_ok=False)
    for w in WORK:live(w,src,dest)
