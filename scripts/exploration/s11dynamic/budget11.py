from select10 import *
from collections import Counter
dest=P('s11dynamic')
def observe(k):
 # Extract public signals only. Never pass the original grade or remaining draws to the selector.
 d=read(f's5q/cell{k}.json')
 audit=read(f'adaptive47/audit/{k}.json')
 assert d['public']==bool(audit['tests'])
 warm=d['arms']['plain'][:25]
 assert [x['seed'] for x in warm]==list(range(42000000+k*100,42000025+k*100))
 f=Counter(x['feedback'] for x in warm)
 return dict(public=bool(audit['tests']),visible=f['passed'],compile_fail=f['compile_error'])
def allocate(k,data,f):
 q=select(k,data)
 low=q['lowgap'][:12];cross=q['cross'][:6]
 scores={};hi=set()
 for i,logits,v in data:
  if logits[0]-logits[1]>1.8:hi.add(i)
  a=np.array(v);z=(a-a.mean(0))/np.maximum(a.std(0),1e-6)
  scores[i]=(z[1]-z[0]).mean(axis=1)
 assert hi.isdisjoint(low)
 high=[i for i in cross if i in hi]
 def merge(x):return sorted(set(low+x))
 # Prespecified direct hybrid and softer ablation. No public feedback in either.
 plan=dict(base=[],low=sorted(low),cross=sorted(cross),all=merge(high),
           neural=merge([i for i in high if min(scores[i])>0]),
           neural_mean=merge([i for i in high if scores[i].mean()>0]))
 # Feedback-adaptive expansion: first 25 visible checks all failed or >=80% compiler failures.
 # With no public examples 'visible' is compilation only.
 flags={'feedback':f['visible']==0 or f['compile_fail']>=20,
        'zero':f['visible']==0,'compiler':f['compile_fail']>=20,
        'rare':f['visible']<=1 or f['compile_fail']>=20}
 for key,trigger in flags.items():
  plan[key]=merge(high if trigger else [])
  plan[key+'_gap']=merge([i for i in q['gap'] if i in hi][:len(high)] if trigger else [])
  plan[key+'_random']=merge([i for i in q['random'] if i in hi][:len(high)] if trigger else [])
  assert len(plan[key])==len(plan[key+'_gap'])==len(plan[key+'_random'])
 plan['feedback_neural']=plan['feedback'] if flags['feedback'] else plan['neural']
 for key,v in plan.items():
  assert len(v)==len(set(v)) and set(v)<=set(q['gap']) and len(v)<=18
  assert all(25<=i<50 for i in v)
  if key not in ('base','cross'):assert set(low)<=set(v) and set(v).difference(low)<=hi
 return dict(signals=f,flags=flags,slots=plan)
def freeze(smoke):
 cells=pilot if smoke else order
 frozen=read(ROOT/('pilot_plan.json' if smoke else 'plan.json'))
 out={}
 for k in cells:
  v=source(k);f=observe(k)
  a=allocate(k,v,f);assert a==allocate(k,list(reversed(v)),f)
  for name,old,b in [('low','lowgap',12),('cross','cross',6)]:
   assert a['slots'][name]==sorted(frozen[str(k)][old][:b])
  assert allocate(k,v,dict(public=True,visible=25,compile_fail=0))['slots']['feedback']==a['slots']['low']
  assert allocate(k,v,dict(public=True,visible=0,compile_fail=0))['slots']['feedback']==a['slots']['all']
  out[str(k)]=a
 path=dest/('pilot.json' if smoke else 'frozen.json')
 save(path,out)
 print('FROZEN',len(out),hashlib.sha256(path.read_bytes()).hexdigest())
 print('triggers',Counter(k for row in out.values() for k,s in row['flags'].items() if s))
 print('slots',Counter({a:sum(len(r['slots'][a]) for r in out.values()) for a in next(iter(out.values()))['slots']}))
if __name__=='__main__':freeze(sys.argv[1]=='pilot')
