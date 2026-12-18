from prep import *
import numpy as np,csv,math
def write(path,rows):
 with path.with_suffix('.tmp').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 path.with_suffix('.tmp').replace(path)
rng=np.random.default_rng(20261217)
B=5000
def kernel(ids):
 n,k=ids.shape
 unique,u=np.unique(ids,return_inverse=True)
 bit=np.zeros((n,len(unique)),np.uint8)
 bit[np.arange(n)[:,None],u.reshape(n,k)]=1
 assert np.all(bit.sum(1)==k)
 bit=np.packbits(bit,axis=1)
 intersection=np.stack([np.bitwise_count(x&bit).sum(1) for x in bit]).astype(float)
 return intersection/(2*k-intersection)
def contrasts(ids):
 J=kernel(ids);n=len(ids)//2
 np.fill_diagonal(J,0)
 cc=J[::2,::2].sum()/n/(n-1);ee=J[1::2,1::2].sum()/n/(n-1)
 ce=J[::2,1::2].mean()
 r=np.array([cc,ee,ce,cc-ee,(cc+ee)/2-ce])
 # Paired swaps retain one passing and one failing label per pair.
 s=1.-2*rng.integers(0,2,size=(B,n))
 s[0]=1
 A=J[::2,::2]+J[1::2,1::2]-J[::2,1::2]-J[1::2,::2]
 v=((s@A)*s).sum(1)
 d=s@(J[::2].sum(1)-J[1::2].sum(1))/(n*(n-1))
 sep=(J.sum()+v)/(4*n*(n-1))-(J.sum()-v)/(4*n*n)
 assert np.allclose([d[0],sep[0]],r[3:])
 return r,np.stack([d[1:],sep[1:]],1)
def main():
 rows=[];cells=[]
 for model in M[5:]:
  o=D/model;files=sorted(o.glob('[0-9]*.npz'))
  assert len(files)==json.load(open(o/'ready'))['cells']
  for lang in ['python','cpp','java','haskell','javascript','go','rust']:
   fs=[p for p in files if T[int(p.stem)]['language']==lang]
   if not fs:continue
   for kind in ['MLP','Head']:
    vals=[];perm=[];counts=None
    for p in fs:
     with np.load(p) as f:
      pairs=json.load(open(o/(p.stem+'.json')))['pairs']
      assert f['ids'].tolist()==[s for pair in pairs for s in pair]
      if kind=='MLP':
       ids=f['top'];w=int(f['width']);layers=list(range(__import__('torch').load(o/'means.pt',map_location='cpu',weights_only=True).shape[0]))
      else:
       z=f['head'];layers=f['head_layers'].tolist();w=z.shape[-1]
       x=z.reshape(len(z),-1)
       ids=np.argsort(-abs(x),axis=1,kind='stable')[:,:math.ceil(x.shape[1]*.2)]
     if counts is None:counts=np.zeros((2,len(layers)*w))
     for j in range(2):
      counts[j]+=np.bincount(ids[j::2].ravel(),minlength=counts.shape[1])/len(pairs)
     r,rand=contrasts(ids)
     vals.append(r);perm.append(rand)
     cells.append(dict(model=model,language=lang,kind=kind,cell=p.stem,problem=T[int(p.stem)]['problem_id'],pairs=len(pairs),CC=r[0],EE=r[1],CE=r[2],D=r[3],S=r[4]))
    counts/=len(fs)
    np.savez_compressed(o/(lang+'_'+kind+'.freq'),passing=counts[0].reshape(len(layers),w),failing=counts[1].reshape(len(layers),w),layers=layers)
    v=np.array(vals);mean=v.mean(0);n=len(fs)
    boot=v[rng.integers(0,n,(5000,n))].mean(1)
    null=np.mean(perm,0)
    row=dict(model=model,language=lang,kind=kind,n=n,eligible=n>=20,k=ids.shape[1],units=counts.shape[1])
    for j,label in enumerate(['CC','EE','CE','D','S']):
     row[label]=mean[j];row[label+'_lo'],row[label+'_hi']=np.quantile(boot[:,j],[.025,.975])
     if j>=3:
      row[label+'_p']=(1+sum(abs(null[:,j-3])>=abs(mean[j])))/B if n>=20 else 1.
    rows.append(row)
    print(model,lang,kind,n,flush=True)
 import csv
 for dest,name in [(rows,'summary'),(cells,'cells')]:
  with open(R/'units5_v1'/(name+'.csv')) as h:dest.extend(csv.DictReader(h))
 for label in ['D','S']:
  order=sorted(rows,key=lambda r:float(r[label+'_p']))
  q=1.
  for i in reversed(range(len(order))):
   r=order[i];q=min(q,float(r[label+'_p'])*126/(i+1))
   r[label+'_q']=q;r[label+'_support']=q<.05 and float(r[label+'_lo'])*float(r[label+'_hi'])>0 and str(r['eligible'])=='True'
 assert len(cells)==2610+2*sum(json.load(open(D/m/'ready'))['cells'] for m in M[5:]) and len(rows)<=126
 write(D/'cells.csv',cells);write(D/'summary.csv',rows)
 print('COMPLETE')
if __name__=='__main__':main()
