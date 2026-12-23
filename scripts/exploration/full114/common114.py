from config12 import *
from config8 import order as calibration
from score8 import Judge
from prep import src
from concurrent.futures import ThreadPoolExecutor
import math,time
ROOT=P('full114')
def targets(q):
 a=[k for k in range(1064) if T[k]['problem_id']==q]
 assert len(a)==7 and {T[k]['language'] for k in a}==set(L)
 return sorted(a,key=lambda k:['cpp','go','java','haskell','rust','javascript','python'].index(T[k]['language']))
def frequ(cache,k,u,dims):
 a=read(cache/f'{k}.json')[:25];seen=set();use=[]
 for i,(_,y,c,n) in enumerate(a):
  if len(y)>1 and tuple(y) not in seen:use.append(i);seen.add(tuple(y))
 out={}
 with np.load(u) as data:
  for key,W in dims.items():
   v=data[key][use]
   assert len(v)==len(use)
   if len(use):
    assert v.min()>=0 and v.max()<W
    out[key]=np.bincount(v.flatten(),minlength=W).astype('f')/len(use)
   else:out[key]=np.zeros(W,dtype='f')
 return out
def makebank(banks,ks,k):
 def ref(j,m):
  controls=[banks[h][m] for h in calibration if T[h]['language']==T[j]['language'] and T[h]['problem_id']!=T[j]['problem_id']]
  assert len(controls) in (7,8)
  return banks[j][m]-np.mean(controls,axis=0)
 peers=sorted(j for j in ks if j!=k)
 assert len(peers)==6
 return {m:np.stack([ref(k,m),np.mean([ref(j,m) for j in peers],axis=0)]) for m in ['mlp','head']}
def grade(root,cache,k):
 f=root/f'gen{k}.json';dst=root/f'score{k}.json';g=read(f)
 if dst.exists():
  assert read(dst)['generation']==digest(f)
  return
 assert g['k']==k
 data=[(x['i'],x['logits'],np.zeros((5,2,2)) if x['features'] is None else x['features']) for x in g['decisions']]
 assert policies(k,data,g['ce'])==g['sel']
 b=read(cache/f'{k}.json')[:50];base=read(cache/f'{k}.grade')[:50]
 assert len(b)==len(base)==50
 memo={v[2]:s for v,s in zip(b,base)}
 unique=list(dict.fromkeys(x['code'] for x in g['answers'].values() if x and x['code'] not in memo))
 if unique:
  j=Judge(k)
  try:
   for c in unique:memo[c]=j.score(c,True)['status']
  finally:j.close()
 status={};length={};edits={}
 for a,slots in g['sel'].items():
  v=base.copy();n=[len(x[1]) for x in b];ed=[]
  for i in slots:
   x=g['answers'][str(i)]
   if x is None:continue
   assert x['seed']==b[i][0] and 0<x['n']<=512
   v[i]=memo[x['code']];n[i]=x['n'];ed.append(i)
  assert v[:25]==base[:25]
  status[a]=v;length[a]=n;edits[a]=ed
 assert set(status)==set(arms)
 if g['ce']<20:assert status['logits_only']==status['frozen114']
 save(dst,dict(k=k,generation=digest(f),status=status,length=length,edits=edits,slots=g['sel'],ce=g['ce'],calls=len(unique)))
 print('score PASS',k,len(unique),flush=True)
