"""Run beside h5_run.py on the archived, private T1/P1 inputs."""
from h5_run import *
import itertools,csv,shutil
N=4999
B=3000
O=D/'study17'
O.mkdir(exist_ok=True)
def save(f,rows):
 with (O/(f+'.csv')).open('w',newline='') as g:
  w=csv.DictWriter(g,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(i,l):
 m=M[i];src=home(m)/'results'/('statistical_review_v1' if not i else 'cross_model_repeat_v1/'+m+'/statistics')
 with np.load(src/(l+'.npz')) as z: lens=dict(zip(z['sid'],z['length']))
 data={}
 for k,t in T.items():
  if t['language']!=l:continue
  with np.load(D/m/f'{k}.npz') as z:
   if z['n'][2]<5:continue
   a,b=json.loads(str(z['members']))[2:]
   assert len(a)==len(b) and all(abs(int(lens[x])-int(lens[y]))<=8 for x,y in zip(a,b))
   data[k]=(z['x'][2:].astype(float),[[len(t['prompt']),np.mean([lens[s] for s in ids])] for ids in [a,b]])
 return data
def matrix(data,keys,adj=True):
 x=np.stack([data[k][0] for k in keys]);n=len(x)
 if adj:
  z=np.array([data[k][1] for k in keys]).reshape(2*n,2)
  z=np.column_stack([np.ones(2*n),z])
  y=x.reshape(2*n,-1)
  x=(y-z@(np.linalg.pinv(z)@y)).reshape(x.shape)
 return x
def u(k):
 n=k.shape[-1];i=np.arange(n);k=k.copy();k[...,i,i]=0
 r=k.sum(-1)/(n-2);k=k-r[...,None,:]-r[...,None]+r.sum(-1)[...,None,None]/(n-1);k[...,i,i]=0
 return k/np.linalg.norm(k,axis=(-1,-2),keepdims=True)
def within(a,m,l,rng):
 keys=sorted(a);n=len(keys)
 if n<20:return []
 def cos(adj):
  x=matrix(a,keys,adj);d=(x[:,0]-x[:,1]).transpose(1,0,2)
  d/=np.maximum(np.linalg.norm(d,axis=-1,keepdims=True),1e-12)
  g=d@d.transpose(0,2,1);g[:,np.arange(n),np.arange(n)]=0
  return g
 g=cos(True);raw=cos(False).sum((1,2))/(n*(n-1))
 obs=g.sum((1,2))/(n*(n-1))
 s=rng.choice([-1.,1.],(N,n));w=rng.multinomial(n,np.ones(n)/n,B)
 out=[]
 for j,h in enumerate(g):
  null=((s@h)*s).sum(1)/(n*(n-1))
  boot=((w@h)*w).sum(1)/(n*n-(w*w).sum(1))
  lo,hi=np.percentile(boot,[2.5,97.5])
  out.append(dict(model=m,language=l,n=n,layer=j+1,layers=len(g),raw=raw[j],delta_cos=obs[j],lo=lo,hi=hi,p=(1+sum(null>=obs[j]))/(N+1)))
 return out
def cross(a,b,m,h,l,rng):
 keys=sorted(a.keys()&b.keys());n=len(keys)
 if n<20:return []
 ii,jj=np.triu_indices(n,1)
 w=rng.multinomial(n,np.ones(n)/n,B);w=(w[:,ii]*w[:,jj]).astype(float)
 perm=np.stack([rng.permutation(n) for _ in range(N)])
 swap=rng.integers(2,size=(N,n))*n+np.arange(n)
 def grams(d,adj):
  x=matrix(d,keys,adj).transpose(2,1,0,3)
  ix=((np.arange(10)+.5)*len(x)/10).astype(int)
  y=x[ix].reshape(10,2*n,-1)
  return y@y.transpose(0,2,1),ix+1
 def full(g):return u(np.stack([g[:n,:n],g[n:,n:]]))
 def score(x,y):return (x*y).sum(axis=(-1,-2))
 def bt(x,y):
  k=x[...,ii,jj];v=y[...,ii,jj]
  return (w@(k*v).T)/np.sqrt((w@(k*k).T)*(w@(v*v).T))
 A,ia=grams(a,1);H,ib=grams(b,1);rA,_=grams(a,0);rH,_=grams(b,0)
 out=[]
 for j,(x,y) in enumerate(zip(A,H)):
  g,f=full(x),full(y);obs=score(g,f);raw=score(full(rA[j]),full(rH[j]))
  boot=bt(g,f);bo=np.column_stack([boot,boot[:,0]-boot[:,1]])
  null=np.zeros((N,3))
  for k in range(0,N,64):
   p=perm[k:k+64];s=swap[k:k+64]
   for z in [0,1]:
    null[k:k+64,z]=f[z][p[:,ii],p[:,jj]]@(2*g[z,ii,jj])
    t=(s+z*n)%(2*n);ix=(t[:,:,None],t[:,None,:])
    null[k:k+64,2]+=(-1)**z*score(u(x[ix]),u(y[ix]))
  for z,name in enumerate(['CC','EE','gap']):
   v=np.r_[obs,obs[0]-obs[1]][z];lo,hi=np.percentile(bo[:,z],[2.5,97.5])
   p=(1+np.sum((abs(null[:,z])>=abs(v)-1e-12) if z==2 else (null[:,z]>=v-1e-12)))/(N+1)
   out.append(dict(A=m,B=h,language=l,n=n,depth=5+10*j,layerA=ia[j],layerB=ib[j],condition=name,raw=np.r_[raw,raw[0]-raw[1]][z],cka=v,lo=lo,hi=hi,p=p))
 return out
def main(i):
 l=L[i];rng=np.random.default_rng(171200+i);data=[load(j,l) for j in range(len(M))]
 rows=[];cr=[]
 for m,a in zip(M,data):rows+=within(a,m,l,rng)
 save(l+'_within',rows)
 for j,k in itertools.combinations(range(len(M)),2):
  cr+=cross(data[j],data[k],M[j],M[k],l,rng)
  print(l,j,k,len(cr),flush=True)
 if cr:save(l+'_cross',cr)
if __name__=='__main__':main(int(os.environ['SLURM_ARRAY_TASK_ID']))

