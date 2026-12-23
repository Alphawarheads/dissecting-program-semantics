from core18 import *
from prep import src,readpred,save
import hashlib,collections
i=int(sys.argv[1]);root=P('full114')/str(i);o=root/'cache';o.mkdir(parents=True,exist_ok=True)
p=src(i);h=hashlib.sha256((R/'data/full_repeat/tasks.jsonl').read_bytes()).hexdigest()
c=collections.Counter()
for sh in range(idx,128,4):
 f=f'{sh:03d}'
 meta=read(p/'predictions'/(f+'.meta.json'))
 assert meta['model']['revision']==manifest(i)['revision'] and meta['dtype']=='float32' and meta['task_sha256']==h and meta['attention']=='sdpa'
 labels={r['sample_id']:r['status'] for r in map(json.loads,open(p/'scores_wrapped_v2'/(f+'.jsonl')))}
 rows={}
 with readpred(p/'predictions'/(f+'.jsonl')) as stream:
  for r in map(json.loads,stream):
   k=r['cell'];j=r['repeat']
   if j>=50:continue
   assert k%128==sh and r['problem_id']==T[k]['problem_id'] and r['language']==T[k]['language']
   assert r['seed']==42000000+100*k+j and r['sample_id']==str(k)+':'+str(j)
   assert 0<len(r['answer_token_ids'])<=512
   rows.setdefault(k,{})[j]=r
 for k in range(sh,1064,128):
  a=[];g=[];lp=[]
  for j in range(50):
   r=rows[k][j]
   a.append([r['seed'],r['answer_token_ids'],r['response'],r['input_tokens']])
   g.append(labels[r['sample_id']]);lp.append(r['attribution'].get('answer_mean_logprob'))
  c.update(g)
  save(o/f'{k}.json',a);save(o/f'{k}.grade',g);save(o/f'{k}.lp',lp[:25])
 if sh%16==idx:print(i,sh,c)
assert sum(c.values())==13300
save(root/f'ready{idx}',dict(c));print('READY',M[i],c)
