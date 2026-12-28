"""Finite horizon solution and matched baselines on the held-out sources."""
from methods import *
from functools import lru_cache
from hull import upper,curve
def trees(g,cap,u,pr,eps,n):
 # Integer masses for .9 histogram plus .1 uniform
 den=10*max(1,n)*len(pr)
 weights=np.rint(pr*den).astype(int).tolist()
 assert np.allclose(np.array(weights)/den,pr,atol=1e-14,rtol=0)
 acceptable=(u.max(1,keepdims=True)-u<=eps)
 @lru_cache(None)
 def rec(w,js):
  paid=g.d-len(js)
  floor=min(cap[i] for i in w)
  assert paid<=floor
  ok=acceptable[list(w)].all(0)
  stop=(0 if ok.any() else sum(weights[i]for i in w),sum(weights[i]for i in w if cap[i]>paid))
  cand={stop:(-1,ok)}
  if paid<floor:
   for j in js:
    rem=tuple(k for k in js if k!=j)
    L,R=[rec(tuple(i for i in w if g.world[i,j]==v),rem)for v in [0,1]]
    for (a,b),l in L.items():
     for (c,d),r in R.items():cand.setdefault((a+c,b+d),(j,l,r))
  return {p:cand[p] for p in upper(cand)}
 paths=rec(tuple(range(len(pr))),tuple(range(g.d)))
 check=curve(dict(cost=[1]*g.d,cap=cap.tolist(),mass=weights,acceptable=[sum(1<<int(j) for j in np.where(a)[0])for a in acceptable]))
 assert tuple(paths)==check
 return np.array(list(paths),float)/den,list(paths.values())
def backward(hulls,T):
 # value just after the previous job, before next credit and context
 future=np.zeros(T//20+1);prices={}
 for t in range(T,0,-1):
  b=np.arange((t-1)//20+1)+(t%20==0)
  delta=future[b]-future[np.maximum(0,b-1)]
  assert delta.min()>-1e-10
  prices[t]=np.r_[np.inf,np.diff(future)]
  add=np.mean([np.max(h[:,1,None]-delta*h[:,0,None],axis=0)for h,_ in hulls],axis=0)
  future=future[b]+np.where(b>0,add,0)
 return prices,float(future[0])
def evaluate(site):
 q=pd.read_csv('results/'+site+'.csv.gz')
 setting=pd.read_csv('results/'+site+'.info').choice.item()
 tau,e,k=GRID[setting]
 D=dict(np.load('cache/'+site+'.npz'));n=int(D['n'])
 g,cx,x,U,pr,eps,ba,bm,bc=build(D,n,len(D['x']),'')
 F=np.load('bank/'+site+'.npz')['free']
 cost=D['price'];caps=(g.bits@cost)[bm];Y=D['y'][n:]@A.T;m=len(cx)
 world=x@2**np.arange(g.d-1,-1,-1)
 assert np.all(caps[cx,world]==q.fee_B)
 def emit(label,arr):
  a,fee,r,mask=arr.T
  comp=((g.world[None,:,:]==x[:,None,:])|~g.bits[mask][:,None,:].astype(bool)).all(2)
  bad=(U[cx].max(2)-U[cx,:,a]>eps)
  v=bad[np.arange(m),world]
  assert np.array_equal((bad&comp).any(1),r)
  assert np.all(fee<=np.where(comp,caps[cx],np.inf).min(1))
  assert np.all(np.cumsum(r)<=np.arange(1,m+1)//20)
  for pref,val in zip(['a_','fee_','rel_','v_','mask_',''],[a,fee,r,v.astype(int),mask,Y.max(1)-Y[np.arange(m),a]]):q[pref+label]=val
 for method in ['CMI','MatchedACO']:
  Q=np.zeros((3,m,5),int)
  for c in np.unique(cx):
   I=np.flatnonzero(cx==c)
   p=RiskPlan(g,U[c],pr[c],eps,caps[c],cost,bc[c],F[I],kappa=k,eta=e)
   rank=ordered(p,U[c].argmax(1),pr[c],'IG')
   strict=p.solve(np.inf,tau)[1];tables=aco.prepare(p,caps[c])
   for j,pen in enumerate([np.inf,q.quote_Pareto.to_numpy()[I],0.]):
    if method=='CMI':code=solve(p,pen,tau*p.fee/cost.sum(),rank)[1]
    else:code=aco.decide(p,pen,tau,tables,strict)
    prelease(p,code,pr[c],caps[c],U[c],eps)
    Q[j,I]=p.walk(code,x[I])
  emit(method,select(*Q,None,None,0)[:,[0,1,2,4]])
 hulls=[trees(g,caps[c],U[c],pr[c],eps,(((D['cal'][:n,0]+6)%7)==c).sum())for c in range(7)]
 price,V=backward(hulls,m)
 print(site,'expected',V)
 pd.DataFrame([(c,a,b)for c,(h,_)in enumerate(hulls)for a,b in h],columns=['day','debit','save']).to_csv('results/'+site+'_vertices.csv',index=False)
 for label in ['Horizon','Myopic']:
  spent=0;out=[];quotes=[]
  for t,c in enumerate(cx,1):
   i=t-1;left=t//20-spent;h,paths=hulls[c]
   if not left:
    out.append([ba[c,world[i]],caps[c,world[i]],0,bm[c,world[i]]]);quotes.append(np.inf);continue
   z=max(0.,price[t][left]) if label=='Horizon' else 0.
   quotes.append(z);score=h[:,1]-z*h[:,0];idx=np.where(score>=score.max()-1e-12)[0][0]
   tree=paths[idx];mask=0
   while tree[0]>=0:
    j=tree[0];mask|=1<<j;tree=tree[1+x[i,j]]
   ok=tree[1];release=int(not ok.any());spent+=release
   act=int(np.argmax(F[i] if release else np.where(ok,F[i],-np.inf)))
   out.append([act,mask.bit_count(),release,mask])
  emit(label,np.array(out,int));q['price_'+label]=quotes
 q.to_csv('results/'+site+'_all.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
if __name__=='__main__':evaluate(sys.argv[1])
