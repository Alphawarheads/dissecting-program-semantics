from pathlib import Path
from statistics import median
from itertools import product, combinations
import csv
root=Path(__file__).resolve().parents[1]/'tables/nine'
rows=list(csv.DictReader((root/'E25.csv').open()))
models=sorted({r['model'] for r in rows})
assert len(models)==9 and len(rows)==2268
out=[]
for m in models:
 for cohort in ['common4','pairwise']:
  f=[r for r in rows if r['model']==m and r['cohort']==cohort]
  assert len(f)==126 and {(r['language'],r['left'],r['right'],r['outcome']) for r in f}=={(l,a,b,k) for l,(a,b),k in product('python cpp java javascript go rust haskell'.split(),combinations(['P1','P2','P3','P4'],2),['CC','EE','CE'])}
  q=1
  for rank,r in reversed(list(enumerate(sorted(f,key=lambda z:float(z['problem_p'] or 1)),1))):
   q=min(q,float(r['problem_p'] or 1)*126/rank)
   if r['problem_p']:assert abs(q-float(r['problem_q']))<1e-8
   if int(r['n'])>=20:assert (r['support']=='True')==(q<.05 and float(r['problem_lo'])>0)
  if cohort!='common4':continue
  a=[r for r in f if int(r['n'])>=20]
  def med(k,col='problem'):
   x=[100*float(r[col]) for r in a if r['outcome']==k and r[col]]
   return round(median(x),3) if x else ''
  assert len(a)==18*len(set(r['language'] for r in a))
  out.append(dict(model=m,languages=len(a)//18,supported=sum(r['support']=='True' for r in a),eligible=len(a),CC=med('CC'),EE=med('EE'),CE=med('CE'),CC_unique=med('CC','problem_no_equal_code'),CC_opening=med('CC','prompt')))
with (root/'E25_summary.csv').open('w',newline='') as h:
 w=csv.DictWriter(h,fieldnames=list(out[0]),lineterminator='\n')
 w.writeheader()
 w.writerows(out)
