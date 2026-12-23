from config8 import *
import subprocess
class Judge:
 def __init__(self,k):
  env=dict(os.environ);env.pop('PYTHONPATH',None);env['CUDA_VISIBLE_DEVICES']=''
  self.p=subprocess.Popen(['../runtime/eval-env/bin/python','-Bu','judge47.py',str(k)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
  self.info=json.loads(self.p.stdout.readline());assert self.info['cell']==k
 def score(self,c,final=False):
  print(json.dumps(dict(code=c,final=final)),file=self.p.stdin,flush=True)
  return json.loads(self.p.stdout.readline())
 def close(self):
  self.p.stdin.close();assert self.p.wait()==0

def evaluate(k,check):
 dest=D/f'score{k}.json'
 if dest.exists():return
 r=read(D/f'gen{k}.json')
 assert k==r['cell']
 b=read(C/f'{k}.json')[:50]
 orig=read(C/f'{k}.grade')[:50]
 assert len(orig)==len(b)==50
 statuses={name:orig.copy() for name in ['baseline']+arms}
 sizes={name:[len(x[1]) for x in b] for name in statuses}
 memo={x[2]:g for x,g in zip(b,orig)}
 j=Judge(k);calls=0;seq=[]
 for x in r['answers']:
  c=x['code']
  if c not in memo:
   memo[c]=j.score(c,True)['status'];calls+=1
  seq.append(memo[c])
 j.close()
 trials=set()
 for x in r['decisions']:
  i=x['i'];assert 25<=i<50 and i not in trials
  trials.add(i)
  assert len(set(x['ids']))==5 and b[i][1][x['j']]==x['original']
  for name in arms:
   z=x['refs'][name];assert 0<=x['pick'][name]<5
   assert (z==-1)==(x['ids'][x['pick'][name]]==x['original'])
   if z!=-1:
    assert 0<=z<len(seq) and r['answers'][z]['seed']==b[i][0]
    statuses[name][i]=seq[z]
    sizes[name][i]=r['answers'][z]['n']
 assert all(v[:25]==orig[:25] and len(v)==50 for v in statuses.values())
 assert all(s in ['passed','compile_error','test_or_runtime_failure','timeout'] for v in statuses.values() for s in v)
 if check:assert calls>0 and trials
 print('score PASS',k,calls,len(trials),[len(v) for v in statuses.values()])
 save(dest,dict(k=k,status=statuses,tokens=sizes,calls=calls))
if __name__=='__main__':
 check=sys.argv[1]=='pilot'
 evaluate((pilot if check else order)[idx],check)
