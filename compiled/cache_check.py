"""Post hoc microbenchmark, no clock outcomes re-used to adjust the policy.
Compare exactly the same forest, forecast, tariff, history and price across engines."""
from replay import load
from pilot import *
class Cached:
    """Cache invariant state and query arrays. Vectorize the two bid solves."""
    def __init__(self,ref,setting):
        g,u,pr,eps,ba,bm,bc,cuts,scale=ref
        tau,eta,kappa=setting
        self.tau=tau
        p=RiskPlan(g,u,pr,eps,(g.bits@COST)[bm],COST,bc,np.zeros((1,45)),kappa,eta)
        util=u/(100*eps);util-=util.mean(1,keepdims=True)
        post=g.reduce((util*pr[:,None]).T,np.add).T[p.states]/p.mass[:,None]
        self.dev=kappa*(post-post[-1])-eta*p.bad
        self.p=p;self.charge=tau*p.fee/p.price.sum()
        self.rows=np.arange(len(p.states))
        self.layers=[(i,c+45,l,r,~ok,np.arange(len(i))) for i,c,l,r,ok,_ in p.layers]
    def go(self,F,t,hist,spent):
        p=self.p;score=self.dev+F
        cert=np.where(p.safe,score,-np.inf)
        aa=score.argmax(1).astype('i1');ca=cert.argmax(1).astype('i1')
        anyval=score[self.rows,aa];best=cert[self.rows,ca]
        def optimize(penalty):
            offer=anyval-penalty
            code=np.where(offer>best,aa,ca)
            v=(np.maximum(offer,best)-self.charge)*p.mass
            for idx,cols,l,r,invalid,rows in self.layers:
                z=v[:,l]+v[:,r];z[:,invalid]=-np.inf
                a=z.argmax(2);high=z.max(2)
                code[:,idx]=np.where(high>v[:,idx]+1e-15,cols[rows,a],code[:,idx])
                v[:,idx]=np.maximum(v[:,idx],high)
            return v[:,-1],code
        values,result=optimize(np.array([[np.inf],[0.]]))
        left=t//20-spent
        sel=result[0] if left==0 else (result[1] if left>1 else optimize(np.array([[price(hist,t)]]))[1][0])
        return float(max(0.,values[1]-values[0])),sel
def standard(ref,setting,F,t,hist,spent):
    g,u,pr,eps,ba,bm,bc,cuts,scale=ref
    tau,eta,kappa=setting
    p=RiskPlan(g,u,pr,eps,(g.bits@COST)[bm],COST,bc,F,kappa,eta)
    v0,a0=p.solve(np.inf,tau);v1,a1=p.solve(0,tau)
    left=t//20-spent
    a=a0 if left==0 else (a1 if left>1 else p.solve(price(hist,t),tau)[1])
    return float(max(0.,v1[0]-v0[0])),a[0]
def bench(src,out):
    rows=[];rng=random.Random(906)
    for w in WORK:
        _,X,Y,z,decisions,outcomes=load(src/(w+'.jsonl'));ref=refit(X,Y);sel=GRID[z['selected']]
        beg=time.perf_counter_ns();opt=Cached(ref,sel);build_us=(time.perf_counter_ns()-beg)/1000
        history=[];spent=0;model=opt.p
        for d,y in zip(decisions,outcomes):
            t=d['t'];f=forecast(Y,ref[-1]);par=f,t,history,spent
            result={};elapsed={};order=[0,1];rng.shuffle(order)
            for k in order:
                a=time.perf_counter_ns()
                result[k]=opt.go(*par) if k else standard(ref,sel,*par)
                elapsed[k]=(time.perf_counter_ns()-a)/1000
            assert result[0][0]==result[1][0] and np.array_equal(result[0][1],result[1][1])
            v=result[1][1]
            full=np.full(len(ref[0].state),-1);full[model.states]=v
            scheduled,mask=walk(ref[0],full,np.array(d['x'])>ref[-2])
            a=d['decisions']['Pareto'];assert mask==a['mask'] and scheduled==a['a']
            rows.append(dict(workload=w,t=t,standard_us=elapsed[0],cached_us=elapsed[1],first=order[0],build_us=build_us if t==1 else 0,states=len(v)))
            history.append(result[1][0]);spent+=a['release'];Y.append(y['y'])
    df=pd.DataFrame(rows);df.to_csv(out/'cached.csv',index=False)
    print(df.groupby('workload')[['standard_us','cached_us','build_us']].sum())
    print(df[['standard_us','cached_us','build_us','states']].sum())
    print('All bids and selected state tables matched. Speed ratio, incl. cache build:',df.standard_us.sum()/(df.cached_us.sum()+df.build_us.sum()))
if __name__=='__main__':bench(Path(sys.argv[1]),Path(sys.argv[2]))
