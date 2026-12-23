from common114 import *
i=int(sys.argv[1]);root=ROOT/str(i)
partial='partial' in sys.argv
by={};rows=[];meta=[];paired=[]
for k in range(1064):
 o=H if i==0 and k in held else root
 f=o/f'score{k}.json'
 if partial and not f.exists():continue
 a=read(f)
 assert a['k']==k and set(a['status'])==set(arms)
 b=a['status']['baseline']
 assert len(b)==50 and b==read((C if not i else root/'cache')/f'{k}.grade')[:50]
 assert a['generation']==digest(o/f'gen{k}.json')
 for m in arms:
  v=a['status'][m]
  assert len(v)==50 and b[:25]==v[:25]
  q=T[k]['problem_id'];l=T[k]['language']
  r=dict(model=M[i],k=k,problem=q,language=l,split='dev' if q in dev else 'held' if q in test else 'train',method=m,correct=v.count('passed'),compiled=sum(t in ('passed','test_or_runtime_failure') for t in v),p25=int('passed' in v[:25]),p50=int('passed' in v),wins=sum(t=='passed' and z!='passed' for t,z in zip(v,b)),loss=sum(t!='passed' and z=='passed' for t,z in zip(v,b)),new=int('passed' in v and 'passed' not in b),lost=int('passed' not in v and 'passed' in b),selected=len(a['slots'][m]),changed=len(a['edits'][m]),expand=int(a['ce']>=20))
  rows.append(r);by[k,m]=r
ks=[r['k'] for r in rows if r['method']=='baseline']
assert partial or len(ks)==1064
for group in ['all','train','dev','held']+L:
 kk=[k for k in ks if group in ('all',by[k,'baseline']['language'],by[k,'baseline']['split'])]
 if not kk:continue
 for m in arms:
  v=[by[k,m] for k in kk]
  d=dict(model=M[i],group=group,method=m,cells=len(v),samples=50*len(v))
  for name in ('correct','compiled','p25','p50','wins','loss','new','lost','selected','changed','expand'):d[name]=sum(t[name] for t in v)
  for key in ('correct','compiled','p25','p50'):d[key+'_pct']=100*d[key]/(d['samples'] if key in ('correct','compiled') else d['cells'])
  if group=='all':print(d)
  meta.append(d)
 if partial:continue
 questions=sorted(set(T[k]['problem_id'] for k in kk))
 g=np.array([questions.index(T[k]['problem_id']) for k in kk])
 rng=np.random.default_rng(114)
 w=rng.multinomial(len(questions),[1/len(questions)]*len(questions),size=10000)
 for m,c in [(arms[2],arms[0]),(arms[1],arms[0]),(arms[2],arms[1])]:
  for metric in ['correct','compiled','p50']:
   z=np.array([by[k,m][metric]-by[k,c][metric] for k in kk]);delta=np.bincount(g,weights=z)
   count=np.bincount(g)*(1 if metric=='p50' else 50)
   lo,hi=np.percentile(100*(w@delta)/(w@count),[2.5,97.5])
   paired.append(dict(model=M[i],group=group,method=m,control=c,metric=metric,delta=int(z.sum()),delta_pp=100*z.sum()/count.sum(),lo=lo,hi=hi))
if not partial:
 table(root/'cells.csv',rows);table(root/'overall.csv',meta);table(root/'paired.csv',paired)
 print('REPORT PASS',M[i],len(ks))
