from engine8 import features,generate,model,net,tok,torch,ban,tensor,prompt
from run9b import locate
from config12 import *
import time
@torch.no_grad()
def logits(ids):
 kv=net(tensor([ids[:-1]]),use_cache=True).past_key_values
 x=model.get_input_embeddings()(tensor([[ids[-1]]]))
 w=model(inputs_embeds=x,past_key_values=kv,use_cache=True,logits_to_keep=1).logits[0,-1].float()
 u=w.topk(5)
 return u.indices.tolist(),u.values.tolist(),np.zeros((5,2,2))
def run(k,check):
 assert (k in smoke_keys if check else k in held)
 data=plan(k);ce=data['ce'];f=H/f'bank{k}.npz';base=C/f'{k}.json'
 assert digest(base)==data['cache'] and digest(f)==data['bank']
 b=read(base)[:50];p=prompt(0,k,tok)
 assert all(n==len(p) and s==42000000+100*k+i for i,(s,y,c,n) in enumerate(b))
 dst=H/f'gen{k}.json'
 if dst.exists():
  assert read(dst)['lock']==digest(H/'lock.json')
  return
 with np.load(f) as h:bank={key:torch.as_tensor(h[key],device='cuda') for key in ('mlp','head')}
 decisions=[];cached={};raw=[]
 for i in range(25,50):
  seed,y,c,n=b[i];a=locate(k,p,y,i)
  if not a:continue
  j,ts,kind=a;prefix=tuple(y[:j]);ids=p+list(prefix)
  if prefix not in cached:
   if ce>=20 or check:
    v=features(ids,bank,check)
    if check:
     t=logits(ids)
     assert v[0]==t[0] and np.max(np.abs(np.array(v[1])-t[1]))<.001
   else:v=logits(ids)
   cached[prefix]=v
  top,w,x=cached[prefix]
  if set(top)!=set(ts) or top[:2]!=ts[:2] or ban.intersection(top):continue
  if check:
   d=locate(k,p,y[:j]+[0]*6,i)
   assert d and d[0]==j and set(d[1])==set(ts) and d[2]==kind
  raw.append((i,w,x))
  decisions.append(dict(i=i,j=j,kind=kind,ids=top,logits=w,features=x.tolist() if ce>=20 else None))
 sel=policies(k,raw,ce)
 assert sel==policies(k,raw[::-1],ce)
 if check:
  old=read('s11dynamic/frozen.json')[str(k)]['slots']['compiler']
  old_gap=read('s11dynamic/logits_only_plan.json')[str(k)]['compiler']
  assert sel['frozen114']==old and sel['logits_only']==old_gap,(k,sel,old,old_gap)
 union=set(sel['frozen114']+sel['logits_only'])
 print('selected',k,T[k]['language'],ce,len(decisions),[len(sel[a]) for a in arms],len(union))
 # Only after both policies are fixed may the archived sampled suffix be consulted.
 jobs=[];ans={}
 for x in decisions:
  i,j=x['i'],x['j']
  if i not in union:continue
  seed,y,c,n=b[i];target=x['ids'][1]
  if target==y[j]:ans[str(i)]=None
  else:jobs.append((p,y[:j]+[target],seed,i))
 jobs.sort(key=lambda v:len(v[1]))
 for off in range(0,len(jobs),8):
  batch=jobs[off:off+8];out=generate([v[:3] for v in batch],check)
  for (_,pr,seed,i),y in zip(batch,out):
   assert y[:len(pr)]==pr and len(y)<=512
   ans[str(i)]=dict(seed=seed,code=tok.decode(y,skip_special_tokens=True).strip(),n=len(y))
 assert set(map(int,ans))==union
 if check:assert len(jobs)>0
 save(dst,dict(k=k,ce=ce,lock=digest(H/'lock.json'),decisions=decisions,sel=sel,answers=ans))
 print('generation PASS',k,len(jobs),torch.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':
 guard()
 check=sys.argv[1]=='pilot'
 for k in cases(check):run(k,check)
