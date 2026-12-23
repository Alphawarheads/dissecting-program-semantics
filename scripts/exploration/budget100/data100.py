from common114 import *
from prep import readpred
import fcntl
B=P('budget100')
def old(i,k,sm=False):
 if sm and not i:return ROOT/'pilot0'
 return H if i==0 and k in held else ROOT/str(i)
def archive(i,k):
 if not i:
  a=read(C/f'{k}.json');s=read(C/f'{k}.grade')
  assert len(a)==len(s)==100
  return a[50:],s[50:]
 sh=k%128;folder=B/str(i)/'raw';folder.mkdir(exist_ok=True,parents=True)
 path=folder/f'{sh}.json'
 with (folder/f'{sh}.lock').open('a') as fp:
  fcntl.flock(fp,fcntl.LOCK_EX)
  if not path.exists():
   p=src(i);f=f'{sh:03d}';m=read(p/'predictions'/(f+'.meta.json'))
   assert m['model']['revision']==manifest(i)['revision'] and m['task_sha256']==digest(R/'data/full_repeat/tasks.jsonl')
   grades={r['sample_id']:r['status'] for r in map(json.loads,open(p/'scores_wrapped_v2'/(f+'.jsonl')))}
   z={h:[None]*50 for h in range(sh,1064,128)}
   with readpred(p/'predictions'/(f+'.jsonl')) as stream:
    for r in map(json.loads,stream):
     j=r['repeat'];h=r['cell']
     if j<50:continue
     assert r['seed']==42000000+100*h+j and r['sample_id']==str(h)+':'+str(j) and z[h][j-50] is None
     assert T[h]['problem_id']==r['problem_id'] and T[h]['language']==r['language'] and 0<len(r['answer_token_ids'])<=512
     z[h][j-50]=[r['seed'],r['answer_token_ids'],r['response'],r['input_tokens'],grades[r['sample_id']]]
   assert all(all(v) for v in z.values())
   save(path,z)
 z=read(path)[str(k)]
 return [r[:4] for r in z],[r[4] for r in z]
def check_plan(k,g):
 assert g['k']==k and set(g['sel'])==set(arms)
 allsel={a:[] for a in arms}
 for start in (50,75):
  z=[(x['i']-start+25,x['logits'],np.zeros((5,2,2)) if x['features'] is None else x['features']) for x in g['decisions'] if start<=x['i']<start+25]
  slots=policies(k,z,g['ce'])
  assert slots==policies(k,z[::-1],g['ce'])
  for a in arms:allsel[a].extend([i-25+start for i in slots[a]])
 assert g['sel']==allsel and set(map(int,g['answers']))==set(sum(allsel.values(),[]))
def evaluate(i,k,out,b,grades,sm):
 f=out/f'gen{k}.json';g=read(f);check_plan(k,g)
 ref=old(i,k,sm);oscore=ref/f'score{k}.json';prior=read(oscore)
 assert prior['k']==k and prior['generation']==digest(ref/f'gen{k}.json') and prior['ce']==g['ce']
 cache=C if not i else ROOT/str(i)/'cache'
 orig=read(cache/f'{k}.json')[:50];base=read(cache/f'{k}.grade')[:50]
 assert prior['status']['baseline']==base and len(grades)==len(b)==50
 assert len(set(x[0] for x in orig+b))==100
 memo={x[2]:s for x,s in zip(orig+b,base+grades)}
 unique=list(dict.fromkeys(x['code'] for x in g['answers'].values() if x and x['code'] not in memo))
 if unique:
  j=Judge(k)
  try:
   for c in unique:memo[c]=j.score(c,True)['status']
  finally:j.close()
 s={};sel={};ed={}
 for a in arms:
  v=prior['status'][a]+grades
  sel[a]=prior['slots'][a]+g['sel'][a];ed[a]=prior['edits'][a].copy()
  for t in g['sel'][a]:
   x=g['answers'][str(t)]
   if x is None:continue
   assert x['seed']==b[t-50][0] and 50<=t<100 and 0<x['n']<=512
   ed[a].append(t);v[t]=memo[x['code']]
  assert len(v)==100 and v[:50]==prior['status'][a] and set(v)<={'passed','test_or_runtime_failure','timeout','compile_error'}
  s[a]=v
 assert s['baseline']==base+grades
 if g['ce']<20:assert s['logits_only']==s['frozen114']
 save(out/f'score{k}.json',dict(k=k,model=M[i],status=s,slots=sel,edits=ed,ce=g['ce'],first50=digest(oscore),generation=digest(f),calls=len(unique)))
 print('SCORE100 PASS',k,len(unique),flush=True)
