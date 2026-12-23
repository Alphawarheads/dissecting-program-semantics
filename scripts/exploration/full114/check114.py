from other114 import *
from prep import readpred
k=0
with readpred(src(mi)/'predictions'/'000.jsonl') as h:
 rows=sorted([r for r in map(json.loads,h) if r['cell']==k and r['repeat']<50],key=lambda r:r['repeat'])
b=[[r['seed'],r['answer_token_ids'],r['response'],r['input_tokens']] for r in rows]
p=encode(T[k]['prompt'])
assert len(b)==50 and all(len(p)==x[3] for x in b)
extract(k,b,[r['attribution'].get('answer_mean_logprob') for r in rows],True)
bank={a:torch.rand((2,n),device='cuda') for a,n in dims.items()}
jobs=[];data=[]
for i in range(25,50):
 s,y,c,n=b[i];a=locate(k,p,y,i)
 if a is None:continue
 j,ts,cat=a;ids,w,x=features(p+y[:j],bank,True)
 if ids[:2]!=ts[:2]:continue
 data.append((i,w,x))
 jobs.append((p,y[:j]+[ids[1]],s))
 if len(jobs)==2:break
if mi==7:assert jobs,'no match with answer delimiter'
if not jobs:
 print('No matching site in pilot, using hook test prefix')
 for i in (0,1):
  s,y,c,n=b[i];j=min(10,len(y)-1)
  ids,w,x=features(p+y[:j],bank,True);data.append((25+i,w,x));jobs.append((p,y[:j]+[ids[1]],s))
assert policies(k,data,20)==policies(k,data[::-1],20)
ys=generate(jobs,True)
j=Judge(k)
try:
 assert j.info['cell']==k
 print('smoke status',j.score(b[0][2])['status'],j.score(tok.decode(ys[0],skip_special_tokens=True).strip(),True)['status'])
finally:j.close()
print('PILOT PASS',mi,torch.cuda.max_memory_allocated(),[len(y) for y in ys])
save(work/'pilot.json',dict(revision=manifest(mi)['revision'],mlp=nm,head=nh,smoke=len(ys)))
