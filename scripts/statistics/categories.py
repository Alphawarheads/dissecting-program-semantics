import numpy as np, torch,os,csv,json,sys,itertools
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parents[1]
local=not os.environ.get("SLURM_JOB_ID")
from analysis import cohorts,LANGS
models=['qwen25-coder-05b','qwen25-general-05b','qwen3-06b','lfm2-700m','gemma3-270m']
cats={}
for line in (D/'groups.txt').read_text().splitlines():
 name,*ids=line.split()
 for i in ids:
  assert int(i) not in cats
  cats[int(i)]=name
assert len(cats)==152
def run(mi,li,dev,N=9999):
 m,l=models[mi],LANGS[li]
 base=R/'results'
 path=base/('statistical_review_v1' if not mi else 'cross_model_repeat_v1/'+m+'/statistics')/(l+'.npz')
 with np.load(path,allow_pickle=False) as f:d={k:f[k] for k in ('q','x','seed','codehash','cut','length','y')}
 assert set(d['q'])<=set(cats)
 _,pairs,info=cohorts(d)
 qs=info['retained_question_ids']
 ids=[i for i in qs if sum(cats[i]==cats[j] for j in qs)>1]
 n=len(ids)
 labs=np.unique([cats[i] for i in ids],return_inverse=True)[1].reshape(-1)
 k=len(set(labs))
 r=dict(model=m,language=l,matched=len(qs),n=n,classes=k,ids=' '.join(map(str,ids)),eligible=n>=20 and k>=3)
 if k<2:return r
 rng=np.random.default_rng(20261215+100*mi+li)
 items=[np.array([(a,b) for a,b in pairs if d['q'][a]==i]).T for i in ids]
 u=np.concatenate(items,axis=1)
 sizes=np.array([a.shape[1] for a in items])
 idx=np.repeat(np.arange(n),sizes)
 def t(x):return torch.as_tensor(x,dtype=torch.float64,device=dev)
 H=t(np.eye(n)[idx]/sizes[idx,None])
 z=t(d['x'][u]);counts=z.sum(-1)
 assert counts.min()>0
 def sim(i,j):
  v=z[i]@z[j].T
  return v/(counts[i,:,None]+counts[j,None,:]-v)
 cc,ee,ce=sim(0,0),sim(1,1),sim(0,1)
 M=torch.stack([H.T@a@H for a in [cc,ee,(ce+ce.T)/2]])
 within=M.diagonal(dim1=1,dim2=2).clone()
 within[:2]=(within[:2]*t(sizes)-1)/(t(sizes)-1)
 eye=torch.eye(n,dtype=torch.bool,device=dev)
 def weights(g):
  equal=g[...,None]==g[...,None,:]
  b=(equal&~eye).double();c=(~equal).double()
  return b/b.sum(-1,keepdim=True)/n,c/c.sum(-1,keepdim=True)/n
 B,C=weights(t(labs))
 W=B-C
 Mflat=M.flatten(1).T
 obs=W.flatten()@Mflat
 gap=obs[0]-obs[1]
 # Within-pair C/E swaps: the CC-EE contrast is linear in independent signs.
 P=H@((W+W.T)/2)@H.T
 coeff=(P*(cc-ee+ce-ce.T)).sum(1)
 assert torch.abs(coeff.sum()-gap)<1e-9
 # Conditional permutation of task labels within quartiles of mean matched output length.
 lengths=np.array([d['length'][a].mean() for a in items])
 bins=np.array_split(np.argsort(lengths,kind='stable'),min(4,max(1,n//6)))
 null=[];flips=[];boot=[]
 for start in range(0,N,128):
  h=min(N-start,128)
  perm=np.tile(labs,(h,1))
  for b in bins:perm[:,b]=labs[b[rng.random((h,len(b))).argsort(1)]]
  b,c=weights(t(perm))
  null.append((b-c).flatten(1)@Mflat)
  flips.append(t(2*rng.integers(2,size=(h,len(idx)))-1)@coeff)
  if start<5000:
   # Positive problem weights for both endpoints, no self comparisons.
   w=t(rng.exponential(size=(min(5000-start,h),n)))
   def weighted(mat):
    v=mat*w[:,None,:]
    return ((v/v.sum(-1,keepdim=True))*(w/w.sum(-1,keepdim=True))[:,:,None]).flatten(1)@Mflat
   boot.append(weighted(B)-weighted(C))
 null=torch.cat(null);flips=torch.cat(flips)
 v=torch.cat(boot).cpu().numpy()
 for j,label in enumerate(['CC','EE','CE']):
  for name,a in [('A',within.mean(1)),('B',B.flatten()@Mflat),('C',C.flatten()@Mflat),('delta',obs)]:
   r[name+'_'+label]=float(a[j])
  r['p_'+label]=float((1+(null[:,j]>=obs[j]-1e-12).sum()).double()/(N+1))
  r['lo_'+label],r['hi_'+label]=np.percentile(v[:,j],[2.5,97.5])
 r['gap']=float(gap);r['p_gap']=float((1+(flips.abs()>=gap.abs()-1e-12).sum()).double()/(N+1))
 r['lo_gap'],r['hi_gap']=np.percentile(v[:,0]-v[:,1],[2.5,97.5])
 return r
if __name__=='__main__':
 torch.set_num_threads(2)
 if local:dev='cpu'
 else:
  assert torch.cuda.is_available()
  dev='cuda';print(torch.cuda.get_device_name(),flush=True)
 rank=int(sys.argv[1]);world=int(sys.argv[2])
 for i in range(rank,35,world):
  r=run(i//7,i%7,dev)
  (R/'results'/f'row{i}.json').write_text(json.dumps(r))
  print(i,r['model'],r['language'],r['n'],r.get('delta_CC'),flush=True)
