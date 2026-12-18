from h5_run import *
import csv,itertools
def shape(X):
 # [question, layer, hidden]
 x=X.transpose(1,0,2).astype(float);n=len(X);x-=x.mean(1,keepdims=True)
 k=x@x.transpose(0,2,1)
 e,v=np.linalg.eigh(k)
 e=np.maximum(e[:,::-1],0);v=v[:,:,::-1]
 assert (e[:,4]>1e-10*e[:,0]).all()
 var=e/e.sum(1,keepdims=True)
 ids=np.arange(n);k[:,ids,ids]=0
 r=k.sum(2)/(n-2)
 k=k-r[:,:,None]-r[:,None,:]+r.sum(1)[:,None,None]/(n-1)
 k[:,ids,ids]=0
 k/=np.linalg.norm(k,axis=(1,2),keepdims=True)
 u=v[:,:,:5]
 return k,u,var
def metrics(a,b):
 g,u,_=a;h,v,_=b;n=g.shape[1]
 c=g.reshape(len(g),-1)@h.reshape(len(h),-1).T
 cosine=np.linalg.svd(u[:,None].swapaxes(-2,-1)@v[None,:],compute_uv=False)
 ov=np.mean(cosine**2,-1)
 theta=np.degrees(np.arccos(np.clip(cosine,0,1)))
 assert np.isfinite(c).all() and np.isfinite(ov).all()
 return c,ov,theta
def run(l):
 data=[];pca=[];pairs=[];coverage=[]
 def emit(n,rows):
  if not rows:return
  with (out/(n+'.csv')).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 out=D/('analysis_'+l);out.mkdir(exist_ok=True)
 for m in M:
  a={}
  for k,r in T.items():
   if r['language']!=l:continue
   with np.load(D/m/f'{k}.npz') as f:
    x=f['x'];n=f['n']
   assert n[2]==n[3] and np.isfinite(x).all() and sum(n[:2])<=100
   a[k]={s:x[j] for j,s in enumerate(['C','E','MC','ME']) if n[j]>=5}
   if n[2]>=5:a[k]['delta']=x[2]-x[3]
   coverage.append(dict(model=m,cell=k,problem=r['problem_id'],C=n[0],E=n[1],pairs=n[2],empty=100-n[0]-n[1]))
  assert len(a)==152
  data.append(a)
  for s in ['C','E','MC','ME','delta']:
   keys=sorted(k for k in a if s in a[k])
   if len(keys)<6:continue
   _,u,v=shape(np.stack([a[k][s] for k in keys]))
   np.savez(out/f'{m}_{s}.npz',cells=keys,principal_scores_normalized=u,spectrum=v)
   for layer,z in enumerate(v,1):
    pca.append(dict(model=m,condition=s,n=len(keys),layer=layer,pc1=z[0],top5=z[:5].sum(),effective_rank=1/(z@z),rank90=1+(z.cumsum()<.9).sum()))
 emit('pca',pca);emit('coverage',coverage)
 for i,j in itertools.combinations(range(len(M)),2):
  a,b=data[i],data[j]
  for sa,sb in [('C','C'),('E','E'),('MC','MC'),('ME','ME'),('MC','ME'),('ME','MC'),('delta','delta')]:
   keys=sorted(k for k in a if sa in a[k] and sb in b[k]);n=len(keys)
   row=dict(A=M[i],B=M[j],left=sa,right=sb,n=n,eligible=n>=20,mean_cka='',mean_top5_overlap='',null_overlap='',cells=' '.join(map(str,keys)))
   pairs.append(row)
   if n<20:continue
   x=shape(np.stack([a[k][sa] for k in keys]));y=shape(np.stack([b[k][sb] for k in keys]))
   c,ov,angles=metrics(x,y)
   np.savez(out/f'{i}_{j}_{sa}_{sb}.npz',cells=keys,cka=c,overlap=ov,angles_deg=angles)
   ii=np.floor((np.arange(100)+.5)*len(c)/100).astype(int);jj=np.floor((np.arange(100)+.5)*c.shape[1]/100).astype(int)
   row.update(mean_cka=c[ii,jj].mean(),mean_top5_overlap=ov[ii,jj].mean(),null_overlap=5/(n-1))
  print(l,i,j,flush=True)
 emit('pairs',pairs)
if __name__=='__main__':
 if sys.argv[-1]=='test':
  t=np.random.default_rng(0);x=shape(t.normal(size=(30,4,17)));y=shape(t.normal(size=(30,3,16)))
  assert metrics(x,y)[2].shape==(4,3,5)
  c,o,_=metrics(x,x);assert np.allclose(c.diagonal(),1) and np.allclose(o.diagonal(),1)
  print('metrics valid')
 else:run(L[int(os.environ['SLURM_ARRAY_TASK_ID'])])

