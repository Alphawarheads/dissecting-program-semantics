from engine8 import *
from cfg9b import *
from sites9b import kind,test
@torch.no_grad()
def locate(k,p,y,i):
 # Decisions use only prefix and next-token predictions. Masked, batched replay.
 n=min(384,len(y))
 if n<10:return
 h=net(tensor([p+y[:n-1]]),use_cache=False).last_hidden_state[0,len(p)-1:]
 valid=allowed(i,k)
 for off in range(8,n,32):
  w=model.lm_head(h[off:off+32]).float().topk(5,dim=-1)
  for j,(vs,ts) in enumerate(zip(w.values.tolist(),w.indices.tolist()),off):
   if ban.intersection(ts):continue
   if not tok.decode([ts[0]]).strip():continue
   src0=tok.decode(y[:j],skip_special_tokens=True)
   cat=kind(src0,T[k]['language'],T[k]['entry_point'],[tok.decode([t]) for t in ts])
   if cat in valid:return j,ts,cat
def run(k,check):
 dest=D/f'gen{k}.json'
 if dest.exists():return
 test()
 b=read(C/f'{k}.json')[:50];p=prompt(0,k,tok)
 assert all(n==len(p) and seed==42000000+100*k+i for i,(seed,y,c,n) in enumerate(b))
 with np.load(O/f'bank{k}.npz') as h:
  bank={key:torch.as_tensor(h[key],device='cuda') for key in ('mlp','head')}
 prev=read(O/f'gen{k}.json')
 reuse={}
 for x in prev['decisions']:
  for a,v in x['refs'].items():
   if v>=0:reuse[x['i'],x['j'],x['ids'][x['pick'][a]]]=prev['answers'][v]
 decisions=[];jobs=[];answers=[];cached={};reused=0
 for i in range(25,50):
  s,y,c,n=b[i];a=locate(k,p,y,i)
  if not a:continue
  j,ts,cat=a;prefix=tuple(y[:j])
  if prefix not in cached:cached[prefix]=features(p+list(prefix),bank,check)
  ids,vals,f=cached[prefix]
  if ids!=ts or ban.intersection(ids):
   if set(ids)!=set(ts) or ids[:2]!=ts[:2] or ban.intersection(ids):continue
  assert len(set(ids))==5 and f.shape==(5,2,2)
  sel=choose(vals,f,s)
  assert set(sel)==set(choices)
  if check:
   other=locate(k,p,y[:j]+[0]*6,i)
   assert other and other[0]==j and set(other[1])==set(ids) and other[2]==cat
   assert choose(vals,f,s)==sel
   print('site',k,i,j,cat,repr(tok.decode(y[max(0,j-13):j])),[tok.decode([t]) for t in ids])
  r=dict(i=i,j=j,kind=cat,ids=ids,logits=vals,features=f.tolist(),pick=sel,refs={},original=y[j])
  decisions.append(r)
  for pos,t in enumerate(ids):
   if t==y[j]:r['refs'][str(pos)]=-1
   elif (i,j,t) in reuse:
    v=reuse[i,j,t];assert v['seed']==s
    r['refs'][str(pos)]=len(answers);answers.append(v);reused+=1
   else:jobs.append((p,list(prefix)+[t],s,r,str(pos)))
 print('plan',k,len(decisions),collections.Counter(x['kind'] for x in decisions),'new',len(jobs),'cached',reused,flush=True)
 if check:assert decisions and jobs
 queue=sorted(jobs,key=lambda x:len(x[1]))
 for off in range(0,len(queue),8):
  batch=queue[off:off+8];res=generate([x[:3] for x in batch],check and off==0)
  for (_,prefix,seed,r,pos),yout in zip(batch,res):
   assert yout[:len(prefix)]==prefix and len(yout)<=512 and prefix[-1]==r['ids'][int(pos)]
   r['refs'][pos]=len(answers)
   answers.append(dict(code=tok.decode(yout,skip_special_tokens=True).strip(),seed=seed,n=len(yout)))
  print('batch',off,len(batch),flush=True)
 assert all(len(r['refs'])==5 for r in decisions)
 print('PASS',k,'bytes',torch.cuda.max_memory_allocated(),flush=True)
 save(dest,dict(cell=k,decisions=decisions,answers=answers,reused=reused))
if __name__=='__main__':
 check=sys.argv[1]=='pilot'
 run((pilot if check else order)[idx],check)
