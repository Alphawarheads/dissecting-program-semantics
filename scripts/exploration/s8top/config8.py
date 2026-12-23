from core18 import *
from prep import save
import numpy as np,collections,hashlib
D=P('s8top')
C=P('s5q/cache')
panel=[x['k'] for x in read('s6fast/fixed.json')]
order=[panel[i] for i in read('s6fast/order.json')]
assert len(set(order))==56 and set(T[k]['problem_id'] for k in order)==set(dev)
assert collections.Counter(T[k]['language'] for k in order)=={l:8 for l in L}
arms=['random','prob','same','joint']
pilot=[6,0]
assert all(T[k]['problem_id'] not in dev for k in pilot)
def warm(k):
 a=read(C/f'{k}.json')[:25]
 assert len(a)==25 and all(v[0]==42000000+100*k+i for i,v in enumerate(a))
 return a
def build():
 # No verdict or public feedback is used. Collapse exact repeated token sequences.
 pool=order+list(range(7));bank={}
 for k in pool:
  a=warm(k);seen=set();keep=[]
  for i,(seed,y,c,n) in enumerate(a):
   if len(y)>1 and tuple(y) not in seen:keep.append(i);seen.add(tuple(y))
  assert keep
  with np.load(f'rank41/units/{k}.npz') as z:
   for name,W,K in [('mlp',24*4864,1168),('head',24*14,68)]:
    u=z[name][:25][keep]
    assert u.shape==(len(keep),K) and u.min()>=0 and u.max()<W
    assert all(len(set(row))==K for row in u)
    bank[k,name]=np.bincount(u.flatten(),minlength=W).astype('f')/len(keep)
  print(k,'unique',len(keep))
 rows=[]
 for k in order+pilot:
  others=order if k in order else list(range(7))
  peers=[j for j in others if j!=k and T[j]['problem_id']==T[k]['problem_id']]
  assert peers and all(T[j]['language']!=T[k]['language'] for j in peers)
  def ref(j,name):
   controls=[h for h in order if T[h]['language']==T[j]['language'] and T[h]['problem_id']!=T[j]['problem_id']]
   assert len(controls)>=7
   return bank[j,name]-np.mean([bank[h,name] for h in controls],axis=0)
  data={}
  for name in ['mlp','head']:
   v=np.stack([ref(k,name),np.mean([ref(j,name) for j in peers],axis=0)])
   assert np.isfinite(v).all() and np.all(v.std(1)>0)
   data[name]=v
  np.savez_compressed(D/f'bank{k}.npz',**data)
  rows.append(dict(cell=k,lang=T[k]['language'],peers=peers))
 save(D/'panel.json',rows)
 print('bank OK',len(rows))
if __name__=='__main__':build()
