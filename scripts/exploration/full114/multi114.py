from other114 import *
from concurrent.futures import ThreadPoolExecutor
stage=sys.argv[1]
assert read(work/'pilot.json')['revision']==manifest(mi)['revision']
assert sum(sum(read(work/f'ready{x}').values()) for x in range(4))==53200
def prepare(k):
 extract(k,read(cache/f'{k}.json'),read(cache/f'{k}.lp'))
if stage=='center':
 for k in calibration[idx::4]:prepare(k)
 print('CENTER PASS',mi,idx)
 sys.exit()
assert stage=='main'
def public(k):
 f=work/f'public{k}.json'
 if f.exists():return read(f)['ce']
 a=read(cache/f'{k}.json')[:25]
 j=Judge(k);memo={};flags=[]
 try:
  for seed,y,c,n in a:
   if c not in memo:memo[c]=j.score(c,False)['status']
   flags.append(memo[c])
 finally:j.close()
 ce=flags.count('compile_error')
 save(f,dict(k=k,ce=ce,flags=flags))
 print('public',k,ce,flush=True)
 return ce
def generate_cell(k,ce,bank):
 dst=work/f'gen{k}.json'
 if dst.exists():return
 b=read(cache/f'{k}.json');p=encode(T[k]['prompt'])
 assert len(b)==50 and all(n==len(p) and s==42000000+100*k+i for i,(s,y,c,n) in enumerate(b))
 decisions=[];raw=[];cached={};skip=0
 for i in range(25,50):
  s,y,c,n=b[i];a=locate(k,p,y,i)
  if not a:continue
  j,ts,cat=a;pre=tuple(y[:j])
  if pre not in cached:
   if ce>=20:cached[pre]=features(p+list(pre),bank,False)
   else:
    w=clean(p+list(pre)).topk(5)
    cached[pre]=w.indices.tolist(),w.values.tolist(),np.zeros((5,2,2))
  top,w,x=cached[pre]
  if set(top)!=set(ts) or top[:2]!=ts[:2] or ban.intersection(top):
   skip+=1;continue
  raw.append((i,w,x));decisions.append(dict(i=i,j=j,kind=cat,ids=top,logits=w,features=x.tolist() if ce>=20 else None))
 sel=policies(k,raw,ce)
 assert sel==policies(k,raw[::-1],ce)
 union=set(sel['frozen114']+sel['logits_only']);jobs=[];ans={}
 for r in decisions:
  i,j=r['i'],r['j']
  if i not in union:continue
  s,y,c,n=b[i];target=r['ids'][1]
  if y[j]==target:ans[str(i)]=None
  else:jobs.append((p,y[:j]+[target],s,i))
 jobs.sort(key=lambda a:len(a[1]))
 for off in range(0,len(jobs),8):
  batch=jobs[off:off+8];ys=generate([v[:3] for v in batch],False)
  for (_,pr,s,i),y in zip(batch,ys):
   assert y[:len(pr)]==pr and len(y)<=512
   ans[str(i)]=dict(seed=s,n=len(y),code=tok.decode(y,skip_special_tokens=True).strip())
 assert set(map(int,ans))==union
 save(dst,dict(k=k,ce=ce,decisions=decisions,sel=sel,answers=ans,skip=skip,model=M[mi],lock=digest(H/'lock.json')))
 print('GEN PASS',k,ce,len(decisions),len(jobs),skip,torch.cuda.max_memory_allocated(),flush=True)
def get(k):return frequ(cache,k,units/f'{k}.npz',dims)
center={k:get(k) for k in calibration}
# One CPU lane for public checks and one for final grades. No label enters the policy.
with ThreadPoolExecutor(1) as vis,ThreadPoolExecutor(1) as final:
 done=[]
 for q in (test+train+dev)[idx::38]:
  ks=targets(q)
  pub={k:vis.submit(public,k) for k in ks[::-1]}
  for k in ks:prepare(k)
  banks=dict(center)
  for k in ks:banks[k]=get(k)
  for k in ks[::-1]:
   ce=pub[k].result()
   bank={m:torch.as_tensor(v,device='cuda') for m,v in makebank(banks,ks,k).items()} if ce>=20 else None
   generate_cell(k,ce,bank)
   done.append(final.submit(grade,work,cache,k))
  gc.collect()
 for f in done:f.result()
print('MAIN PASS',M[mi],idx,flush=True)
