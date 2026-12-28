"""Recreate every chosen path from its visible readings and past profiles."""
from active import *
def check(src,dest,out):
    rows=[]
    for w in WORK:
        X,Y,idx=calibration(w,src)
        ref=refit(X,Y)
        g,u,pr,eps,ba,bm,bc,cuts,scale=ref
        t0,e,k=GRID[idx];cap=(g.bits@COST)[bm]
        doc=list(map(json.loads,(dest/(w+'.jsonl')).read_text().splitlines()))
        plan=doc[0];assert len(doc)==4*M+1 and plan['idx']==idx
        ordering=[0,1]*(M//2);random.Random(15824+WORK.index(w)).shuffle(ordering)
        assert ordering==plan['order']
        hist=[];spent=0;last=plan['start']
        for n,(d,a) in enumerate(zip(doc[1::2],doc[2::2])):
            t=n//2+1;mode=d['method']
            assert d['t']==t and (mode=='Pareto')==bool(ordering[t-1]^(n%2))
            assert last<d['start_ns']<=d['issued_ns']<a['start']<a['stop']
            last=a['stop']
            if mode=='B':code=bc
            else:
                p=RiskPlan(g,u,pr,eps,cap,COST,bc,forecast(Y,scale),k,e)
                v0,strict=p.solve(np.inf,t0);v1,open_=p.solve(0,t0)
                b=t//20-spent
                fixed=strict if b==0 else (open_ if b>1 else p.solve(price(hist,t),t0)[1])
                hist.append(float(max(0.,v1[0]-v0[0])))
                code=np.full(len(g.state),-1);code[p.states]=fixed[0]
            st=len(g.state)-1;observed=np.ones(len(g.world),bool);us=cnt=0
            for j,size,lat in d['calls']:
                assert code[st]==45+j and size==COST[j]*4096 and lat>0
                bit=int(lat>cuts[j]);observed&=(g.world[:,j]==bit)
                st-=(2-bit)*g.place[j];cnt+=size;us+=lat
            assert code[st]==d['action'] and 0<=d['action']<45
            assert cnt==d['used']<=d['floor']==int(cap[observed].min()*4096)
            violation=(u[observed].max(1)-u[observed,d['action']]>eps)
            assert d['debit']==violation.any()
            spent+=d['debit'];assert spent<=t//20
            if mode=='Pareto':Y.append(a['y'])
            assert us<=d['decision_us']+1e-4
            rewards=A@a['y']
            rows.append(dict(workload=w,t=t,method=mode,first=int(n%2==0),input_bytes=cnt,build_us=(plan['build_us'] if t==1 and mode=='Pareto' else 0),
                probe_us=us,decision_us=d['decision_us']+(plan['build_us'] if t==1 and mode=='Pareto' else 0),setup_us=d['setup_us'],release=d['debit'],violation_low=int(violation.all()),violation_high=int(violation.any()),
                regret_us=rewards.max()-rewards[d['action']],floor_bytes=d['floor']))
    df=pd.DataFrame(rows)
    df.to_csv(out/'fast_cycles.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    result=[]
    for w in WORK+['all']:
        q=df if w=='all' else df[df.workload==w]
        a=q[q.method=='Pareto'].set_index(['workload','t']);b=q[q.method=='B'].set_index(['workload','t'])
        record=dict(workload=w,pairs=len(a),release=a.release.sum(),viol_min=a.violation_low.sum(),viol_max=a.violation_high.sum())
        for col in ['input_bytes','probe_us','decision_us','setup_us','regret_us']:
            record[col+'_B']=b[col].sum();record[col+'_P']=a[col].sum()
            record[col+'_reduction']=100*(1-a[col].sum()/b[col].sum()) if b[col].sum() else np.nan
            record[col+'_paired_median']=(a[col]-b[col]).median()
        result.append(record)
    res=pd.DataFrame(result);res.to_csv(out/'fast_summary.csv',index=False)
    print(res.round(3).T.to_string())
if __name__=='__main__':check(*map(Path,sys.argv[1:]))
