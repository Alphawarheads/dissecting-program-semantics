from budget11 import *
import csv
from score11 import sig
plan=read(dest/'frozen.json')
# Remove any structural influence even from per-cell counts. Use the same nominal cap.
def control(k,f):
 data=source(k)
 q=select(k,[(i,w,np.zeros((5,2,2))) for i,w,z in data])
 return {rule:sorted(set(q['lowgap'][:12]+(q['gap'][:6] if enabled else []))) for rule,enabled in f.items()}
p={k:control(k,plan[str(k)]['flags']) for k in order}
save(dest/'logits_only_plan.json',p)
check=list(csv.DictReader(open(dest/'by_cell.csv')))
for x in check:
 if x['method']=='feedback' and x['new']=='1':print('gain',x['language'],x['question'],x['correct'])
rows=[]
for flag in ['feedback','compiler','zero','rare']:
 a=Counter();ds=Counter();dc=Counter()
 for k in order:
  q=T[k]['problem_id'];m=plan[str(k)]['slots'];s=read(D/f'score{k}.json')['status']
  old=set(m[flag]);gap=set(p[k][flag]);base=s['baseline']
  def state(records):
   return [s['rank2' if i in records else 'baseline'][i] for i in range(50)]
  b=state(old);v=state(gap)
  assert len(b)==len(v)==50 and len(old)==len(gap)
  a.update(dict(n=len(gap),different_sets=int(old!=gap),changed_slots=len(old^gap),correct=v.count('passed'),compiled=sum(x in ['passed','test_or_runtime_failure'] for x in v),coverage=int('passed' in v),wins=sum(z=='passed' and t!='passed' for z,t in zip(v,base)),losses=sum(z!='passed' and t=='passed' for z,t in zip(v,base)),neural_win=sum(z=='passed' and t!='passed' for z,t in zip(b,v)),neural_loss=sum(z!='passed' and t=='passed' for z,t in zip(b,v))))
  ds[q]+=b.count('passed')-v.count('passed');dc[q]+=int('passed' in b)-int('passed' in v)
 print(flag,a)
 rows.append(dict(trigger=flag,**a,neural_vs_gap_p=sig(ds),coverage_p=sig(dc)))
table(dest/'no_structure.csv',rows)
for l in L:
 v=[x for x in check if x['method']=='feedback' and x['language']==l]
 print(l,*[sum(int(x[m]) for x in v) for m in ('wins','losses','new','lost')])
