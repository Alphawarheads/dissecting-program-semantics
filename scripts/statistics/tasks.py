import json,collections
from pathlib import Path
D=Path(__file__).resolve().parents[2]/'results/xtask24_v1'
M=['qwen25-coder-05b','qwen25-general-05b','qwen3-06b','lfm2-700m','gemma3-270m']
import numpy as np,csv,itertools
def save(name,a):
 with (D/name).open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for z in a for k in z)));w.writeheader();w.writerows(a)
cases=json.loads((D/'cases.json').read_text())
LANGS=list(dict.fromkeys(x['language'] for x in cases))
T=['T1','T2','T3','T4','T5']
result=[];coverage=[]
for mi,m in enumerate(M):
 zs={}
 for j in range(mi*4,mi*4+4):
  for r in map(json.loads,(D/(str(j)+'.jsonl')).open()):
   key=r['cell'],r['task'],r['index']
   assert r['model']==m and key not in zs
   zs[key]=r
 for l in LANGS:
  records=[z for z in zs.values() if z['language']==l]
  for policy in ['correct','normalized_correct']:
   group=collections.defaultdict(lambda:collections.defaultdict(list))
   for z in records:
    group[z['task'],z[policy]][z['q']].append(set(z['top']))
   for t in T:
    c,e=[group[t,b] for b in (True,False)]
    coverage.append(dict(model=m,language=l,policy=policy,task=t,n_questions=len(set(c)|set(e)),correct=sum(map(len,c.values())),incorrect=sum(map(len,e.values())),missing=152-len(set(c)|set(e))))
   for t,u in itertools.combinations(T,2):
    for key in ('CC','EE','CE','EC'):
     a=group[t,key[0]=='C'];b=group[u,key[1]=='C']
     ids=sorted(set(a)&set(b));n=len(ids)
     r=dict(model=m,language=l,policy=policy,left=t,right=u,outcome=key,n=n,eligible=n>=20,ids=' '.join(ids))
     result.append(r)
     if n<2:continue
     z=np.array([[sum(len(x&y)/len(x|y) for x in a[i] for y in b[j])/(len(a[i])*len(b[j])) for j in ids] for i in ids])
     def diff(w):
      same=w@z.diagonal()/n;d=n*n-(w*w).sum(1)
      between=np.divide(((w@(z-np.diag(z.diagonal())))*w).sum(1),d,out=np.full(len(w),np.nan),where=d>0)
      return same-between
     same=np.trace(z)/n;other=(z.sum()-np.trace(z))/(n*(n-1))
     r.update(same=same,other=other,delta=same-other)
     if n<20:continue
     rng=np.random.default_rng(241000+len(result))
     lo,hi=np.nanpercentile(diff(rng.multinomial(n,np.ones(n)/n,5000)),[2.5,97.5])
     shuffled=z[np.arange(n),rng.random((9999,n)).argsort(1)].mean(1)
     r.update(lo=lo,hi=hi,p=(1+int((shuffled>=same-1e-12).sum()))/10000)
for policy in ['correct','normalized_correct']:
 a=sorted([r for r in result if r['policy']==policy],key=lambda r:r.get('p',1))
 assert len(a)==1400
 q=1
 for i,r in reversed(list(enumerate(a,1))):
  q=min(q,r.get('p',1)*len(a)/i)
  if 'p' in r:r.update(q=q,support=q<.05 and r['lo']>0)
save('task_outcomes.csv',coverage);save('task_contrasts.csv',result)
print('DONE',len(coverage),len(result))