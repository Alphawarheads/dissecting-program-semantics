import numpy as np,csv,math,os
from pathlib import Path
from statistics import median
os.chdir(Path(__file__).parent)
def read(f):return list(csv.DictReader(open(f+'.csv',encoding='utf-8-sig')))
def write(f,r):
 with open(f+'.csv','w',newline='') as z:
  w=csv.DictWriter(z,fieldnames=r[0]);w.writeheader();w.writerows(r)
a=read('summary');cells=read('cells')
rng=np.random.default_rng(171226)
out=[];layers=[]
for row in a:
 m,l,h=[row[k] for k in ('model','language','kind')]
 p=[r for r in cells if (r['model'],r['language'],r['kind'])==(m,l,h)]
 n=len(p);k=int(row['k']);u=int(row['units'])
 assert n==int(row['n'])
 idx=[];cnt=[]
 for r in p:
  with np.load((Path(m) if Path(m).exists() else Path('../../units5_v1')/m)/(r['cell']+'.npz')) as z:
   if h=='MLP':
    ids=z['top'];width=int(z['width']); ll=np.arange(u//width)
   else:
    head=z['head'];ll=z['head_layers'];width=head.shape[-1]
    ids=np.argsort(-abs(head.reshape(len(head),-1)),axis=1,kind='stable')[:,:k]
   assert ids.shape==(2*int(r['pairs']),k)
   idx.append(ids);cnt.append(len(ids)//2)
 ids=np.concatenate(idx); f=np.zeros((u,len(ids)),dtype=np.uint8)
 f[ids,np.arange(len(ids))[:,None]]=1
 split=np.cumsum([0]+cnt[:-1])
 rate=np.stack([np.add.reduceat(f[:,j::2],split,axis=1,dtype=np.uint16)/cnt for j in (0,1)]).mean(2).reshape(2,len(ll),width)
 if Path(m).exists():np.savez_compressed(Path(m)/(l+'_'+h+'_rates.npz'),freq=rate,layers=ll)
 for layer,c,e in zip(ll,*rate):
  layers.append(dict(model=m,language=l,kind=h,layer=layer,pass_rate=c.mean(),fail_rate=e.mean(),mean_abs_gap=abs(c-e).mean()))
 inter=np.empty((len(ids),len(ids)),np.uint16)
 for j,x in enumerate(ids):
  inter[j,:j+1]=f[x,:j+1].sum(0,dtype=np.uint16)
  inter[:j,j]=inter[j,:j]
 del f
 J=inter/(2.*k-inter)
 ans=dict(row);ans['pairs']=sum(cnt)
 for key,i,j in [('CC',0,0),('EE',1,1),('CE',0,1)]:
  sub=J[i::2,j::2]
  v=np.add.reduceat(np.add.reduceat(sub,split,axis=0),split,axis=1)
  mat=v/np.outer(cnt,cnt)
  same=(v.diagonal()-cnt)/(np.array(cnt)*(np.array(cnt)-1)) if i==j else mat.diagonal().copy()
  assert np.allclose(same,[float(q[key]) for q in p])
  assert np.isclose(same.mean(),float(row[key]))
  np.fill_diagonal(mat,0)
  b=mat.sum()/(n*(n-1)) if n>1 else None
  ans['B_'+key]=b;ans['gain_'+key]=same.mean()-b if n>1 else None
  lo=hi=None
  if n>=20:
   w=rng.multinomial(n,[1/n]*n,size=5000).astype(float)
   bs=w@same/n-((w@mat)*w).sum(1)/(n*n-(w*w).sum(1))
   lo,hi=np.quantile(bs,[.025,.975])
  ans['gain_'+key+'_lo']=lo;ans['gain_'+key+'_hi']=hi
 out.append(ans)
 print(m,l,h,flush=True)
write('comparison',out);write('layers',layers)



