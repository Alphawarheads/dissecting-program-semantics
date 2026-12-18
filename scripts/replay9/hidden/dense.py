from hidden_stats import *
def dense(i):
 l=L[i];data=[load(j,l) for j in range(len(M))];rows=[]
 def features(d):
  x=matrix(d,keys).transpose(2,0,1,3)
  def sub(y):
   y=y-y.mean(1,keepdims=True);g=y@y.transpose(0,2,1)
   e,v=np.linalg.eigh(g);b=v[:,:,-5:];z=b@b.transpose(0,2,1)
   return u(g).reshape(len(g),-1),z.reshape(len(g),-1)/np.sqrt(5),e[:,-5:].sum(1)/e.sum(1)
  return [sub(y) for y in [x[:,:,0],x[:,:,1],x[:,:,0]-x[:,:,1]]]
 for j,k in itertools.combinations(range(len(M)),2):
  keys=sorted(data[j].keys()&data[k].keys())
  if len(keys)<20:continue
  for cond,(a,b,e),(c,d,f) in zip(['CC','EE','delta'],features(data[j]),features(data[k])):
   g=a@c.T;h=b@d.T
   for x,y in np.ndindex(g.shape):
    rows.append(dict(A=M[j],B=M[k],language=l,n=len(keys),condition=cond,layerA=x+1,layerB=y+1,cka=g[x,y],overlap=h[x,y],pc5A=e[x],pc5B=f[y]))
 if rows:save(l+'_dense',rows)
if __name__=='__main__':dense(int(os.environ['SLURM_ARRAY_TASK_ID']))
