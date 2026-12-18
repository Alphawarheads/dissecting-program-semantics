import json,os
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parents[1]
M=['qwen25-coder-05b', 'qwen25-general-05b', 'qwen3-06b', 'lfm2-700m', 'gemma3-270m', 'granite-4.0-350m', 'lfm2-350m', 'Hunyuan-0.5B-Instruct', 'ERNIE-4.5-0.3B-PT']
import gzip
def home(m):
 return R/('extension_350_v1' if m in M[5:7] else 'trio17') if m in M[5:] else R
def readpred(p):
 return p.open() if p.exists() else gzip.open(str(p)+'.gz','rt')

T={z['cell']:z for z in map(json.loads,open(R/'data/full_repeat/tasks.jsonl'))}
def src(i):
 return home(M[i])/'results'/('full_repeat' if i==0 else 'cross_model_repeat_v1/'+M[i])
def manifest(i):
 return json.load(open(home(M[i])/('model_manifest.json' if i==2 else 'models/'+M[i]+'.json')))
def save(dest,data):
 tmp=dest.with_suffix('.temp')
 tmp.write_text(json.dumps(data));tmp.replace(dest)
def prep(i):
 m=M[i];o=D/m;o.mkdir(exist_ok=True);p=src(i)
 pairs=json.load(open(D.parent/'hidden'/m/'pairs.json'))
 n=0
 for sh in range(128):
  ids={s:j for k,ps in pairs.items() if int(k)%128==sh for pair in ps for j,s in enumerate(pair)}
  if not ids:continue
  f=f'{sh:03d}'
  assert json.load(open(p/'predictions'/(f+'.meta.json')))['model']['revision']==manifest(i)['revision']
  scores={z['sample_id']:z['correct'] for z in map(json.loads,open(p/'scores_wrapped_v2'/(f+'.jsonl')))}
  rows={}
  for z in map(json.loads,readpred(p/'predictions'/(f+'.jsonl'))):
   sid=z['sample_id']
   if sid not in ids:continue
   k=z['cell'];a=z['attribution']
   assert sid not in rows and scores[sid]==(ids[sid]==0) and z['problem_id']==T[k]['problem_id'] and z['language']==T[k]['language']
   assert a['status']=='ok' and len(z['answer_token_ids'])>=2
   rows[sid]=[z['input_tokens'],z['answer_token_ids'],a['head_scores'],a['answer_mean_logprob']]
  assert rows.keys()==ids.keys()
  for k,ps in pairs.items():
   if int(k)%128==sh:
    save(o/(k+'.json'),dict(pairs=ps,rows={s:rows[s] for pair in ps for s in pair}))
  n+=len(rows)
 assert n==2*sum(map(len,pairs.values()))
 save(o/'ready',dict(n=n,cells=len(pairs)))
 print(m,n,len(pairs))
if __name__=='__main__':prep(int(os.environ['SLURM_ARRAY_TASK_ID']))
