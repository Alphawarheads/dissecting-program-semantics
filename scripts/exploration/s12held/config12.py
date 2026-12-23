from budget11 import allocate,select,observe,source
from core18 import *
from prep import save
import numpy as np,hashlib,collections
H=P('s12held')
C=P('s5q/cache')
S=read('split.json')
assert S==dict(train=train,dev=dev,test=test) and len(test)==32
assert set(test).isdisjoint(set(train+dev)) and len(set(train+dev+test))==152
held=keys(test)
assert len(held)==224 and collections.Counter(T[k]['language'] for k in held)=={l:32 for l in L}
panel=[x['k'] for x in read('s6fast/fixed.json')]
assert sorted({T[k]['problem_id'] for k in panel})==sorted(dev)
# Development examples for GPU and judge checks. Never use the held-out panel for preflight metrics.
smoke_keys=[958,421]
assert all(k in panel for k in smoke_keys)
# Balance expensive languages over 56 groups.
ordered=[k for l in ['cpp','go','java','rust','haskell','javascript','python'] for k in held if T[k]['language']==l]
groups=[ordered[i::56] for i in range(56)]
assert sorted(sum(groups,[]))==held and all(len(g)==4 for g in groups)
arms=['baseline','logits_only','frozen114']
def policies(k,data,ce):
 obs=dict(compile_fail=ce,visible=0,public=False)
 a=allocate(k,data,obs)['slots']['compiler']
 q=select(k,[(i,w,np.zeros((5,2,2))) for i,w,z in data])
 b=sorted(set(q['lowgap'][:12]+(q['gap'][:6] if ce>=20 else [])))
 assert len(a)<=18 and len(b)<=18 and (ce>=20 or a==b)
 return dict(baseline=[],logits_only=b,frozen114=a)
def digest(f):return hashlib.sha256(P(f).read_bytes()).hexdigest()
def guard():
 lock=read(H/'lock.json')
 assert lock['model_revision']==manifest(0)['revision']
 for f,h in lock['files'].items():assert digest(f)==h,f
 return lock
def plan(k):
 return read(H/'setup.json')[str(k)]
def cases(smoke):
 return [smoke_keys[idx]] if smoke else groups[idx]
