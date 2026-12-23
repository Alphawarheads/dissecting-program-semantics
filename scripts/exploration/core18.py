import os,sys,json,csv,itertools,random
from pathlib import Path as P
R=P.cwd().parent
sys.path[:0]=[str(R/'replay18/units'),str(R/'scripts/multi_prompt')]
from prep import M,T,manifest
idx=int(os.getenv('SLURM_ARRAY_TASK_ID','0'))
L=['python','cpp','java','haskell','javascript','go','rust']
q=sorted(set(t['problem_id'] for t in T.values()))
assert len(q)==152 and len(T)==1064
random.Random(20261218).shuffle(q)
train,dev,test=q[:100],q[100:120],q[120:]
def keys(ids):return sorted(k for k,t in T.items() if t['problem_id'] in ids)
def folder(i):return R/('units5_v1' if i<5 else 'replay18/units')/M[i]
def read(p):return json.loads(P(p).read_text())
def write(p,z):P(p).write_text(json.dumps(z,indent=1))
def table(f,b):
 with open(f,'w') as h:
  a=csv.DictWriter(h,fieldnames=b[0]);a.writeheader();a.writerows(b)
def cells(i,ids):return [k for k in keys(ids) if (folder(i)/f'{k}.npz').exists()]
def cpu(i):
 import numpy as np
 m=M[i];o=P(m);o.mkdir(exist_ok=True)
 if i==0:write('split.json',dict(train=train,dev=dev,test=test))
 sizes={r['kind']:int(r['units']) for r in csv.DictReader(open(R/'replay18/units/summary.csv')) if r['model']==m}
 data={};layers=[];pairs=[]
 for l in L:
  kk=[k for k in cells(i,train) if T[k]['language']==l]
  print(m,l,len(kk))
  if not kk:continue
  v={h:[] for h in sizes}
  for k in kk:
   with np.load(folder(i)/f'{k}.npz') as z:
    width=int(z['width']);hl=z['head_layers'];heads=z['head'].reshape(len(z['ids']),-1)
    for h,u in sizes.items():
     b=z['top'] if h=='MLP' else np.argsort(-abs(heads),axis=1,kind='stable')[:,:int(np.ceil(.2*u))]
     v[h].append([np.bincount(b[j::2].flatten(),minlength=u)/(len(b)//2) for j in [0,1]])
  for h,u in sizes.items():
   x=np.array(v[h],dtype='f');g=x[:,0]-x[:,1];d=g.mean(0);w=width if h=='MLP' else heads.shape[1]//len(hl)
   data[l,h]=d
   np.savez_compressed(o/f'{l}_{h}.npz',cells=kk,rate=x.mean(0),gap=d,pos=(g>0).sum(0),neg=(g<0).sum(0),by_problem=g,layer_ids=np.arange(u//w) if h=='MLP' else hl)
   for j,b in enumerate(d.reshape(-1,w)):
    layers.append(dict(language=l,kind=h,n=len(kk),layer=int(j if h=='MLP' else hl[j]),mean_abs_gap=float(abs(b).mean())))
   sub=np.argsort(-abs(d))[:min(512,u)]
   boot=np.random.default_rng(18).multinomial(len(kk),[1/len(kk)]*len(kk),size=2000)@g[:,sub]/len(kk)
   lo,hi=np.quantile(boot,[.025,.975],axis=0)
   table(o/f'{l}_{h}.csv',[dict(unit=int(j),n=len(kk),gap=float(d[j]),positive=int(sum(g[:,j]>0)),negative=int(sum(g[:,j]<0)),lo=a,hi=b) for j,a,b in zip(sub,lo,hi)])
 for h in sizes:
  for a,b in itertools.combinations(L,2):
   if (a,h) not in data or (b,h) not in data:continue
   x,y=data[a,h],data[b,h]
   n=int(np.ceil(len(x)*(.01 if h=='MLP' else .2)))
   A,B=[set(np.argsort(-abs(z))[:n]) for z in [x,y]]
   pairs.append(dict(kind=h,left=a,right=b,cosine=x@y/max(np.linalg.norm(x)*np.linalg.norm(y),1e-12),jaccard=len(A&B)/len(A|B),same_sign=sum(int(x[j]*y[j]>0) for j in A&B)))
 table(o/'layers.csv',layers);table(o/'cross.csv',pairs)
 print('DONE',m)
if __name__=='__main__':cpu(idx)
