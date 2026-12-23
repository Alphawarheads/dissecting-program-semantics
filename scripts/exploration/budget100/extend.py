from data100 import *
import gc
mi=int(sys.argv[2]);sm=sys.argv[1]=='pilot'
guard()
if mi==0:
 from run12 import features,generate,locate,logits,torch,tok,ban,prompt
else:
 from other114 import features,generate,locate,clean,torch,tok,ban,encode,dims,units,cache
 def logits(ids):
  v=clean(ids).topk(5)
  return v.indices.tolist(),v.values.tolist(),np.zeros((5,2,2))
out=B/(('pilot' if sm else '')+str(mi));out.mkdir(exist_ok=True,parents=True)
def run(k,b,bank,ce):
 dst=out/f'gen{k}.json'
 if dst.exists():
  check_plan(k,read(dst));return
 p=prompt(0,k,tok) if not mi else encode(T[k]['prompt'])
 assert len(b)==50 and all(n==len(p) and s==42000000+100*k+j for j,(s,y,c,n) in enumerate(b,50))
 cached={};dec=[];slots={a:[] for a in arms}
 for start in (50,75):
  data=[]
  for i in range(start,start+25):
   s,y,c,n=b[i-50];a=locate(k,p,y,i)
   if not a:continue
   j,ts,kind=a;pr=tuple(y[:j]);seq=p+list(pr)
   if pr not in cached:cached[pr]=features(seq,bank,sm and not cached) if ce>=20 else logits(seq)
   top,w,x=cached[pr]
   if set(top)!=set(ts) or top[:2]!=ts[:2] or ban.intersection(top):continue
   data.append((25+i-start,w,x))
   dec.append(dict(i=i,j=j,kind=kind,ids=top,logits=w,features=x.tolist() if ce>=20 else None))
  sel=policies(k,data,ce)
  for a in arms:slots[a].extend([t+start-25 for t in sel[a]])
 union=set(sum(slots.values(),[]));answers={};jobs=[]
 for r in dec:
  i,j=r['i'],r['j']
  if i not in union:continue
  s,y,c,n=b[i-50];token=r['ids'][1]
  if token==y[j]:answers[str(i)]=None
  else:jobs.append((p,y[:j]+[token],s,i))
 jobs.sort(key=lambda t:len(t[1]))
 for t in range(0,len(jobs),8):
  batch=jobs[t:t+8];ys=generate([r[:3] for r in batch],sm and t==0)
  for (_,pr,s,i),y in zip(batch,ys):
   assert y[:len(pr)]==pr and len(y)<=512
   answers[str(i)]=dict(code=tok.decode(y,skip_special_tokens=True).strip(),seed=s,n=len(y))
 g=dict(k=k,model=M[mi],decisions=dec,sel=slots,answers=answers,ce=ce,lock=digest(H/'lock.json'))
 check_plan(k,g)
 if sm:assert jobs
 save(dst,g)
 print('GEN100 PASS',mi,k,len(dec),len(jobs),flush=True)
def banks(ks):
 if mi==0:return {}
 return {k:frequ(cache,k,units/f'{k}.npz',dims) for k in ks}
if sm:groups=[[smoke_keys[idx]]] if not mi else [[504]]
elif mi:groups=[targets(q) for q in (test+train+dev)[idx::38]]
else:groups=[targets(q) for q in (train+dev+test)[idx::76]]
center=banks(calibration)
with ThreadPoolExecutor(1) as pool:
 jobs=[]
 for ks in groups:
  allbanks=dict(center)
  if mi:allbanks.update(banks(ks))
  for k in ks:
   prior=old(mi,k,sm)
   ce=observe(k)['compile_fail'] if not mi else read(prior/f'public{k}.json')['ce']
   bank=None
   if ce>=20:
    if mi:raw=makebank(allbanks,ks,k)
    else:
     with np.load(prior/f'bank{k}.npz') as h:raw={m:h[m] for m in ['mlp','head']}
    bank={m:torch.as_tensor(v,device='cuda') for m,v in raw.items()}
   b,grades=archive(mi,k)
   run(k,b,bank,ce)
   jobs.append(pool.submit(evaluate,mi,k,out,b,grades,sm))
  gc.collect()
 for f in jobs:f.result()
print('SHARD100 PASS',mi,idx,sm,flush=True)
