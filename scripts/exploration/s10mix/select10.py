from cfg9b import *
import random
ROOT=P('s10mix')
caps=[0,1,2,3,4,5,6,8,10,12,15,20,25]
fixed=['random','gap','mlp','head','both','cross','structure']
gated=['lowgap','agree','matched_gap']
rules=fixed+gated
def source(k):
 # Deliberate allowlist. No original next token, suffix, verdict, donor or branch result.
 gen=read(D/f'gen{k}.json')
 assert gen['cell']==k
 return [(v['i'],v['logits'],v['features']) for v in gen['decisions']]
def select(k,data):
 rng=random.Random(100042+k)
 perm=list(range(25,50));rng.shuffle(perm)
 rows={}
 for i,logits,features in data:
  assert 25<=i<50 and i not in rows
  arr=np.asarray(features,dtype=float)
  assert arr.shape==(5,2,2) and np.isfinite(arr).all()
  assert len(logits)==5 and sorted(logits,reverse=True)==logits and np.isfinite(logits).all()
  gap=logits[0]-logits[1]
  z=(arr-arr.mean(axis=0))/np.maximum(arr.std(axis=0),1e-6)
  delta=z[1]-z[0] # MLP, head by local and cross-language source
  m,h=delta[:,0];p=-gap/.7
  rows[i]=dict(random=-perm.index(i),gap=p,mlp=p+m,head=p+h,both=p+(m+h)/2,
   cross=p+delta.mean(),structure=(m+h)/2,lowgap=gap<=1.8,agree=(gap<=1.8 and m>0 and h>0))
 def ranked(a):
  return sorted(rows,key=lambda t:(-rows[t][a],perm.index(t)))
 seq={a:ranked(a) for a in fixed}
 seq['lowgap']=[i for i in seq['gap'] if rows[i]['lowgap']]
 seq['agree']=[i for i in seq['both'] if rows[i]['agree']]
 seq['matched_gap']=seq['gap'][:len(seq['agree'])]
 for a in rules:
  assert len(set(seq[a]))==len(seq[a]) and set(seq[a])<=set(rows)
  if a in fixed:assert len(seq[a])==len(rows)
 return seq
def freeze(smoke):
 keys=pilot if smoke else order
 out={}
 for k in keys:
  data=source(k);q=select(k,data)
  assert q==select(k,data[::-1])
  for b in caps:
   assert 25<=50-len(q['both'][:b])<=50
   assert len(q['matched_gap'][:b])==len(q['agree'][:b])
  out[str(k)]=q
 n=sum(len(x['gap']) for x in out.values())
 assert n==(46 if smoke else 1086)
 dest=ROOT/('pilot_plan.json' if smoke else 'plan.json')
 save(dest,out)
 print('FROZEN',len(out),n,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':freeze(sys.argv[1]=='pilot')
