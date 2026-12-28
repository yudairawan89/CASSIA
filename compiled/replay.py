"""Audit decision ordering, masks, debit semantics and past-only decision replays."""
from pilot import *
def load(path):
    rows=list(map(json.loads,Path(path).read_text().splitlines()))
    assert len(rows)==N+2+2*M
    train=rows[1:N+1]
    X=[q['x'] for q in train];Y=[q['y'] for q in train]
    return rows[0],X,Y,rows[N+1],rows[N+2::2],rows[N+3::2]
def audit(root,out,recompute):
    totals=[];individual=[];chosen=[]
    for name in WORK:
        intro,X,Y,fit,decisions,actual=load(root/(name+'.jsonl'))
        assert hashlib.sha256(payload(name)).hexdigest()==intro['payload_sha256']
        if recompute:
            i,tab=select(X,Y);assert i==fit['selected'] and tab==fit['values']
        ref=refit(X,Y)
        g,u,pr,eps,ba,bm,bc,cuts,scale=ref
        options=policies(fit['selected']);h,s=empty(options)
        previous=fit['unix_ns'];used={k:0 for k in METHODS}
        for j,(d,a) in enumerate(zip(decisions,actual),1):
            assert d['t']==j==a['t'] and d['kind']=='decision' and a['kind']=='outcome'
            assert previous<d['unix_ns']<a['begin_ns']<a['end_ns']
            previous=a['end_ns']
            z=d['decisions'];x=np.array(d['x'])
            if recompute:assert routine(ref,Y,x,j,options,h,s)==z
            bits=(x>cuts);world=int(bits@2**np.arange(g.d-1,-1,-1))
            assert z['B']['mask']==bm[world] and z['B']['a']==ba[world]
            btime=x[g.bits[bm[world]].astype(bool)].sum()
            profile=np.array(a['y']);scores=A@profile
            for k,item in z.items():
                mask=g.bits[item['mask']].astype(bool)
                fee=COST[mask].sum()
                match=(g.world[:,mask]==bits[mask]).all(1)
                gap=u.max(1)-u[:,item['a']]
                assert fee==item['blocks'] and fee<=(g.bits[bm[match]]@COST).min()
                assert (gap[match]>eps).any()==item['release'] and (gap[world]>eps)==item['violation']
                used[k]+=item['release'];assert used[k]<=j//20
                r=fee<z['B']['blocks'];ts=x[mask].sum()
                individual.append(dict(workload=name,method=k,t=j,decision_ns=d['unix_ns'],start_ns=a['begin_ns'],end_ns=a['end_ns'],action=item['a'],mask=item['mask'],input_bytes=fee*4096,probe_us=ts,excess_time=int(ts>btime+1e-8),saved=int(r),cert_saved=int(r and not item['release']),debits=item['release'],viol=item['violation'],regret_us=scores.max()-scores[item['a']],total_probe_us=x.sum(),all_slots_us=profile.sum()))
            Y.append(a['y'])
        chosen.append([name,*GRID[fit['selected']],fit['unix_ns'],decisions[0]['unix_ns'],actual[-1]['end_ns']])
    q=pd.DataFrame(individual)
    q.to_csv(out/'cycles.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    pd.DataFrame(chosen,columns='workload tau eta kappa selected_ns first_decision_ns last_outcome_ns'.split()).to_csv(out/'selected.csv',index=False)
    for name in WORK:
        a=q[q.workload==name]
        b=a[a.method=='B']
        positive=(b.input_bytes.to_numpy()>0)
        path=min(j//20+positive[j:].sum() for j in range(M+1))
        assert a[a.method=='First'].saved.sum()==path
        for k,part in a.groupby('method',sort=False):
            row=part[['input_bytes','probe_us','saved','cert_saved','excess_time','debits','viol','regret_us']].sum().to_dict()
            row.update(workload=name,method=k,n=M,limit=path)
            for c in ['input_bytes','probe_us','regret_us']:
                den=b[c].sum();row['gain_'+c]=100*(1-row[c]/den) if den else np.nan
            totals.append(row)
    res=pd.DataFrame(totals);res.to_csv(out/'pilot_by_workload.csv',index=False)
    print(res[res.method.isin(['B','Pareto','Timer','ACO','First'])].round(3).to_string(index=False))
    z=res.groupby('method',sort=False)[['input_bytes','probe_us','saved','cert_saved','excess_time','debits','viol','regret_us','limit']].sum()
    z['mean_regret_gain']=res.groupby('method').gain_regret_us.mean()
    z['byte_gain']=100*(1-z.input_bytes/z.loc['B','input_bytes'])
    z['probe_time_gain']=100*(1-z.probe_us/z.loc['B','probe_us'])
    print(z.round(4).to_string());z.to_csv(out/'pilot_totals.csv')
    print('Complete',len(q),'policy-cycles. Decision timestamps precede all outcome intervals.')
if __name__=='__main__':
    dest=Path(sys.argv[2]);dest.mkdir(exist_ok=True)
    audit(Path(sys.argv[1]),dest,'--quick' not in sys.argv)
