from budget11 import *
from check10 import inspect_cell
def sig(d):
 a=Counter({0:1})
 for v in d.values():
  h=Counter()
  for i,j in a.items():h[i+v]+=j;h[i-v]+=j
  a=h
 return sum(j for i,j in a.items() if abs(i)>=abs(sum(d.values())))/sum(a.values())
def evaluate(smoke):
 path=dest/('pilot.json' if smoke else 'frozen.json')
 assert hashlib.sha256(path.read_bytes()).hexdigest()==('61fac09b7a68c992cbe337ebff8a8380b2da084720d7ab707b2324a770d2b2b9' if smoke else '10fe5e65e4a26d82ede4b9dc4ddd6937b670223f728e0f63ac5c8bbcd1eb7ff7')
 plan=read(path);ks=pilot if smoke else order;cells=[];results={};metrics=[];pairs=[]
 for k in ks:
  p=plan[str(k)];assert p==allocate(k,source(k),observe(k))
  r=inspect_cell(k);ss=r['status'];b=ss['baseline'];t=ss['rank2']
  by={x['i']:x for x in read(D/f'gen{k}.json')['decisions']}
  for name,slots in p['slots'].items():
   use=set(slots)
   v=[t[i] if i in use else b[i] for i in range(50)]
   assert len(v)==50 and b[:25]==v[:25]
   assert all(i in by for i in slots)
   ok=v.count('passed');cov=int(ok>0)
   win=sum(w=='passed' and u!='passed' for w,u in zip(v,b));loss=sum(w!='passed' and u=='passed' for w,u in zip(v,b))
   assert ok==b.count('passed')+win-loss
   results[name,k]=v
   cells.append(dict(method=name,cell=k,question=T[k]['problem_id'],language=T[k]['language'],public=p['signals']['public'],visible_pass=p['signals']['visible'],compile_fail=p['signals']['compile_fail'],used=len(use),changed=sum(by[i]['refs']['1']!=-1 for i in use),correct=ok,compiled=sum(w in ('passed','test_or_runtime_failure') for w in v),wins=win,losses=loss,coverage=cov,new=int(cov and 'passed' not in b),lost=int(not cov and 'passed' in b),tokens=sum(r['tokens']['rank2' if i in use else 'baseline'][i] for i in range(50)),slots=' '.join(map(str,slots))))
  results['prob9',k]=ss['prob']
 if smoke:print('PILOT PASS',len(cells));return
 for name in plan[str(ks[0])]['slots']:
  a=[x for x in cells if x['method']==name]
  assert len(a)==56
  sums={f:sum(x[f] for x in a) for f in ['used','changed','correct','compiled','wins','losses','coverage','new','lost','tokens']}
  assert sums['coverage']==37+sums['new']-sums['lost']
  if name in ('base','low','cross'):assert (sums['correct'],sums['coverage'])=={'base':(868,37),'low':(875,39),'cross':(855,41)}[name]
  metrics.append(dict(method=name,top2_pct=round(sums['used']/28,5),acc_pct=round(sums['correct']/28,5),compile_pct=round(sums['compiled']/28,5),pass50_pct=round(100*sums['coverage']/56,5),meets=int(sums['correct']>=868 and sums['coverage']>=41),**sums))
  for control in ['base','low','cross','prob9','feedback_gap','feedback_random','feedback']:
   if control==name:continue
   delta=Counter();cover=Counter();win=loss=0
   for k in ks:
    q=T[k]['problem_id'];u=results[name,k];v=results[control,k]
    delta[q]+=u.count('passed')-v.count('passed');cover[q]+=int('passed' in u)-int('passed' in v)
    win+=sum(x=='passed' and y!='passed' for x,y in zip(u,v));loss+=sum(x!='passed' and y=='passed' for x,y in zip(u,v))
   pairs.append(dict(method=name,control=control,clusters=len(delta),wins=win,losses=loss,net=sum(delta.values()),p_raw=sig(delta),net50=sum(cover.values()),p50_raw=sig(cover)))
 for f,a in [('overall',metrics),('by_cell',cells),('paired',pairs)]:table(dest/(f+'.csv'),a)
 print('PASS',len(ks),len(metrics),len(cells))
if __name__=='__main__':evaluate(sys.argv[1]=='pilot')
