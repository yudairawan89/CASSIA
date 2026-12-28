from cache_check import *
import ctypes as ct
lib=ct.CDLL(str(Path(__file__).resolve().with_name('kernel.so')))
plan=lib.plan;ptr=ct.c_void_p
plan.argtypes=[ct.c_int]+[ptr]*7+[ct.c_int,ct.c_double,ptr];plan.restype=ct.c_double
class Native(Cached):
 def __init__(self,ref,setting):
  super().__init__(ref,setting)
  N=len(self.p.states);links=[[]for _ in range(N)]
  for ix,cols,l,r,ok,_ in self.p.layers:
   for i,j in zip(*np.where(ok)):
    assert 0<=l[i,j]<ix[i] and 0<=r[i,j]<ix[i]
    links[ix[i]].append([l[i,j],r[i,j],45+cols[i,j]])
  a=np.cumsum([0]+list(map(len,links)),dtype='i4')
  e=np.array([p for row in links for p in row],dtype='i4')
  self.buf=[np.ascontiguousarray(x,dtype=d) for x,d in zip([self.dev,self.p.safe,self.p.mass,self.charge,a,e],['f8','u1','f8','f8','i4','i4'])]
  self.args=[N]+[ptr(b.ctypes.data)for b in self.buf]
  self.result=np.empty(N,'i1');self.addr=ptr(self.result.ctypes.data)
 def go(self,F,t,hist,spent):
  assert F.dtype==np.float64 and F.flags.c_contiguous and F.size==45
  bal=t//20-spent;lam=price(hist,t) if bal==1 else 0.
  return plan(*self.args,F.ctypes.data,bal,lam,self.addr),self.result
