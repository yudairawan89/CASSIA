from native import *
rows=[]
for w in WORK:
 _,X,Y,z,decisions,outcomes=load(Path('trial')/(w+'.jsonl'));ref=refit(X,Y);sel=GRID[z['selected']]
 engines=[];build=[];rng=random.Random(8171)
 for cls in [Cached,Native]:
  start=time.perf_counter_ns();engines.append(cls(ref,sel));build.append((time.perf_counter_ns()-start)/1e3)
 history=[];spent=0
 for d,y in zip(decisions,outcomes):
  t=d['t'];par=forecast(Y,ref[-1]),t,history,spent
  order=[0,1];rng.shuffle(order);res={};times={}
  for k in order:
   start=time.perf_counter_ns();res[k]=engines[k].go(*par);times[k]=(time.perf_counter_ns()-start)/1e3
  assert res[0][0]==res[1][0] and np.array_equal(res[0][1],res[1][1])
  rows.append(dict(workload=w,t=t,first=order[0],cached=times[0]+(build[0]if t==1 else 0),native=times[1]+(build[1]if t==1 else 0),states=len(res[1][1])))
  history.append(res[0][0]);spent+=d['decisions']['Pareto']['release'];Y.append(y['y'])
q=pd.DataFrame(rows);q.to_csv(Path(sys.argv[1])/'kernel.csv',index=False);print(q.sum(numeric_only=True))
