"""Branch-aware empirical option valuation and matched comparisons."""
from relative import ordered,solve
from option import *
out=Path('redeem');out.mkdir(exist_ok=True)
def pricecurve(b,r,horizon=120):
 ret=np.zeros_like(b)
 for i in range(1,len(b)):
  sl=slice(max(0,i-horizon),i)
  v=0.
  for _ in range(19-(i+1)%20):
   v+=np.maximum(0,b[sl]-r[sl]*v).mean()
  ret[i]=v
 return ret
def prelease(p,a,pr,cap,u,eps):
 g=p.g;nw=len(pr);res=[]
 for j in range(0,len(a),50):
  z=a[j:j+50];ix=np.arange(len(z))[:,None]
  st=np.full((len(z),nw),len(p.states)-1)
  for _ in range(g.d):
   q=z[ix,st].astype(int);b,w=np.where(q>=45)
   if not len(w):break
   l=q[b,w]-45;old=p.states[st[b,w]]
   assert (g.state[old,l]==2).all()
   st[b,w]=p.rev[old-(2-g.world[w,l])*g.place[l]]
   assert st.min()>=0
  act=z[ix,st]
  assert (p.fee[st]<=cap).all() and ((act>=0)&(act<45)).all()
  bad=u.max(1)-u[np.arange(nw),act]>eps
  release=~p.safe[st,act]
  assert (bad<=release).all()
  res.append(release@pr)
 return np.concatenate(res)
def evaluate(f):
 name=f.stem;D=dict(np.load(f));n=int(D['n']);cost=D['price']
 g,ctx,x,u,pr,eps,ba,bm,bc=build(D,n,len(D['x']),'')
 F=np.load('bank/'+f.name)['free'];m=len(F);ii=np.arange(m)
 wi=x@(2**np.arange(g.d-1,-1,-1));idx=ctx,wi;cap=(g.bits@cost)[bm];U=u[idx]
 Y=D['y'][n:]@A.T
 df=pd.DataFrame(dict(site=name,group=str(D['group']),date=D['date'][n:],B=Y.max(1)-Y[ii,ba[idx]],c_B=cap[idx],v_B=np.zeros(m,int)))
 conf={};audit=[];C={}
 for c in np.unique(ctx):
  I=np.flatnonzero(ctx==c)
  p=Plan(g,u[c],pr[c],eps,cap[c],cost,bc[c],F[I])
  conf[c]=(p,I)
 for k in ['Branch','Timer','FixedPath','Entropy','EC2','Strict12']:
  Q=np.zeros((3,m,5),int);b=np.zeros(m);r=np.zeros(m)
  def dp(p,c,pen):
   if k in ['Entropy','EC2']:
    if (c,k) not in C:C[c,k]=ordered(p,u[c].argmax(1),pr[c],'IG' if k=='Entropy' else 'Edge')
    return solve(p,pen,.12*p.fee/cost.sum(),C[c,k])
   return p.solve(pen,.12,restricted=k=='FixedPath')
  for c,(p,I) in conf.items():
   v0,a0=dp(p,c,np.inf);v1,a1=dp(p,c,0.)
   b[I]=np.maximum(0,v1-v0)
   Q[0,I]=p.walk(a0,x[I]);Q[2,I]=p.walk(a1,x[I])
   r[I]=prelease(p,a1,pr[c],cap[c],u[c],eps)
   if k in ['Branch','Timer']:
    assert np.all(v1>=v0-1e-10)
    assert (np.abs(prelease(p,a0,pr[c],cap[c],u[c],eps))<1e-12).all()
    assert (Q[0,I,1]==cap[idx][I]).all()
  strike=pricecurve(b,r if k!='Timer' else np.ones_like(r))
  for c,(p,I) in conf.items():
   v,a=dp(p,c,strike[I]);Q[1,I]=p.walk(a,x[I])
   if k in ('Branch','Timer'):
    v0,a0=dp(p,c,np.inf)
    assert (v-v0+1e-10>=np.maximum(0,b[I]-strike[I]*r[I])).all()
    pc=prelease(p,a,pr[c],cap[c],u[c],eps)
    assert (pc<=r[I]+1e-9).all()
    audit.append((k,len(I)*len(g.world),np.sum(pc),np.sum(v-v0-np.maximum(0,b[I]-strike[I]*r[I]))))
  a,fee,rel,alt,mask=(Q[0] if k=='Strict12' else select(Q[0],Q[1],Q[2],None,None,0)).T
  v=U.max(1)-U[ii,a]>eps
  assert (v<=rel).all() and (fee<=cap[idx]).all() and (g.bits[mask]@cost==fee).all()
  if k=='FixedPath':assert ((fee==cap[idx])|(rel==1)).all()
  df[k]=Y.max(1)-Y[ii,a];df['a_'+k]=a;df['v_'+k]=v.astype(int);df['c_'+k]=fee
  df['mask_'+k]=mask;df['release_'+k]=rel;df['order_'+k]=alt
  if k in ('Branch','Timer'):
   df['strike_'+k]=strike
   if k=='Branch':df['bid']=b;df['release_prob']=r
   before=(ii+1)//20-(np.cumsum(rel)-rel)
   assert ((fee>=cap[idx])|(before>0)).all()
   assert ((fee>=cap[idx])|(rel>0)|(alt==1)).all()
   for i in ii:
    J=g.bits[mask[i]].astype(bool);z=(g.world[:,J]==x[i,J]).all(1)
    assert (u[ctx[i],z].max(1)-u[ctx[i],z,a[i]]>eps).any()==bool(rel[i])
    assert fee[i]<=cap[ctx[i],z].min()
 df.to_csv(out/(name+'.csv.gz'),index=False)
 pd.DataFrame(audit,columns=['method','worlds','priced_release_mass','envelope_gain']).to_csv(out/(name+'.audit'),index=False)
 print(name,len(df),flush=True)
if __name__=='__main__':
 for s in sys.argv[1:]:evaluate(Path(s))
