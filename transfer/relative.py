"""Individual normalized cost, risk opportunity pricing, feasible greedy comparators."""
from option import *
out=Path('final');out.mkdir(exist_ok=True)
def ordered(p,labels,prior,kind):
 g=p.g
 # Pure deterministic labels. Order by expected entropy or cross-class pair reduction
 # among currently viable tests, evaluated from the same full-support prior.
 hist=g.reduce((prior[:,None]*(labels[:,None]==np.arange(45))).T,np.add).T[p.states]
 mass=hist.sum(1)
 if kind=='IG':
  imp=(hist*np.log(np.maximum(1e-100,mass[:,None]/np.maximum(hist,1e-100)))).sum(1)
 else:imp=.5*(mass**2-(hist**2).sum(1))
 order=[]
 for ix,col,l,r,ok,old in p.layers:
  if kind=='IG':gain=imp[ix,None]-imp[l]-imp[r]
  else:gain=imp[ix,None]-(mass[l]*imp[l]+mass[r]*imp[r])/mass[ix,None]
  order.append(np.where(ok,gain/p.price[col],-np.inf))
 return order
def solve(p,pen,price,rank=None):
 # Enforce the priority order only among tests with two viable subtrees.
 v=p.any-np.broadcast_to(pen,(p.nr,))[:,None]
 a=np.where(v>p.cert,p.aa,p.ca)
 v=(np.maximum(p.cert,v)-price)*p.mass
 for j,(nodes,cols,l,r,ok,old) in enumerate(p.layers):
  ch=v[:,l]+v[:,r];ch[:,~ok]=-np.inf
  if rank is None:take=ch.argmax(2)
  else:take=np.where(np.isfinite(ch),rank[j],-np.inf).argmax(2)
  gain=np.take_along_axis(ch,take[...,None],axis=-1)[...,0]
  q=cols[np.arange(len(nodes)),take]+45
  use=gain>v[:,nodes]+1e-15
  a[:,nodes]=np.where(use,q,a[:,nodes]);v[:,nodes]=np.where(use,gain,v[:,nodes])
 assert np.isfinite(v[:,-1]).all()
 return v[:,-1],a
def run(f):
 name=f.stem;D=dict(np.load(f));n=int(D['n']);cost=D['price']
 g,ctx,x,u,pr,eps,ba,bm,bc=build(D,n,len(D['x']),'')
 F=np.load('bank/'+f.name)['free'];m=len(F);ii=np.arange(m)
 wi=x@(2**np.arange(g.d-1,-1,-1));idx=ctx,wi;cap=(g.bits@cost)[bm];U=u[idx]
 Y=D['y'][n:]@A.T
 df=pd.DataFrame(dict(site=name,group=str(D['group']),date=D['date'][n:],B=Y.max(1)-Y[ii,ba[idx]],c_B=cap[idx]))
 obj={};conf={};aud=[];Q={};proof=[]
 for c in np.unique(ctx):
  I=np.flatnonzero(ctx==c)
  p=Plan(g,u[c],pr[c],eps,cap[c],cost,bc[c],F[I])
  inv=g.reduce((pr[c]/np.maximum(1,cap[c]))[None,:],np.add)[0,p.states]/p.mass
  fee=p.fee*inv
  weights={'Relative':(.06*fee,None),'RelLow':(.03*fee,None),'RelHigh':(.12*fee,None),'IG':(.06*fee,ordered(p,u[c].argmax(1),pr[c],'IG')),'Edge':(.06*fee,ordered(p,u[c].argmax(1),pr[c],'Edge'))}
  conf[c]=(p,I,weights)
  for k,(price,rank) in weights.items():
   b=obj.setdefault(k,np.zeros(m))
   Q.setdefault(k,np.zeros((3,m,5),int))
   v0,a0=solve(p,np.inf,price,rank);v1,a1=solve(p,0,price,rank)
   b[I]=np.maximum(0,v1-v0)
   Q[k][0,I]=p.walk(a0,x[I]);Q[k][2,I]=p.walk(a1,x[I])
   if k=='Relative':
    for mode,a in [('strict',a0),('open',a1)]:aud.append((mode,exhaustive(p,a,cap[c],u[c],eps)))
  # Check B first-safe condition by an independent traversal.
  gap=u[c].max(1,keepdims=True)-u[c];todo=[(np.arange(len(g.world)),len(g.state)-1)]
  while todo:
   w,s=todo.pop();a=bc[c,s];best=gap[w].max(0)
   if a<45:assert a>=0 and best[a]<=eps
   else:
    assert best.min()>eps
    for val in range(2):todo.append((w[g.world[w,a-45]==val],s-(2-val)*g.place[a-45]))
 for k,bid in obj.items():
  price=auction(bid)
  for c,(p,I,weights) in conf.items():
   _,a=solve(p,price[I],*weights[k]);Q[k][1,I]=p.walk(a,x[I])
   if k=='Relative':aud.append(('priced',exhaustive(p,a,cap[c],u[c],eps)))
  ar=select(Q[k][0],Q[k][1],Q[k][2],None,None,0)
  a,fee,rel,order,mask=ar.T;v=U.max(1)-U[ii,a]>eps
  assert (v<=rel).all() and (fee<=cap[idx]).all()
  assert (fee==g.bits[mask]@cost).all()
  df[k]=Y.max(1)-Y[ii,a];df['c_'+k]=fee;df['v_'+k]=v.astype(int)
  df['a_'+k]=a;df['release_'+k]=rel;df['mask_'+k]=mask;df['order_'+k]=order
  if k=='Relative':
   df['bid']=bid;df['strike']=price
   # Independent recomputation of the certificate from purchased values.
   for i in ii:
    w=(g.world[:,g.bits[mask[i]].astype(bool)]==x[i,g.bits[mask[i]].astype(bool)]).all(1)
    gain=u[ctx[i],w].max(1)-u[ctx[i],w,a[i]]
    assert rel[i]==int(gain.max()>eps)
    assert fee[i]<=cap[ctx[i],w].min()
   assert ((fee>=cap[idx])|(rel>0)|(order==1)).all()
   before=(ii+1)//20-(np.cumsum(rel)-rel)
   assert ((fee>=cap[idx])|(before>0)).all()
 df.to_csv(out/(name+'.csv.gz'),index=False)
 pd.DataFrame(aud,columns=['mode','checks']).groupby('mode').sum().to_csv(out/(name+'.audit'))
 print(name,len(df),flush=True)
if __name__=='__main__':
 for f in sys.argv[1:]:run(Path(f))
