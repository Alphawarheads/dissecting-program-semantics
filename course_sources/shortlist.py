"""Choose a representative with evidence, preserving every variant in the manifest."""
import csv,json,sys
from pathlib import Path
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'local'
rows=list(csv.DictReader((p/'manifest.csv').open(encoding='utf8')))
assert len({r['id'] for r in rows})==len(rows)
assert all(r['url'].startswith('https://') for r in rows)
for col in ('evaluable','eligible','local_tests','canonical3'):
 groups={}
 for r in rows:
  if r[col]=='1':groups.setdefault(r['family'],[]).append(r)
 with (p/(col+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['family','representative','source','url','original_difficulty','evidence','rights','variants','languages'])
  w.writeheader()
  for key,vs in sorted(groups.items()):
   best=max(vs,key=lambda r:(int(r['local_tests']),int(r['eligible']),int(r['pairs'])))
   w.writerow(dict(family=key,representative=best['id'],variants=len(vs),languages='|'.join(sorted(set(r['language'] for r in vs))),**{k:best[k] for k in ('source','url','original_difficulty','evidence','rights')}))
 print(col,len(groups))
print('Canonical sample language coverage',sum(len(set(r['language'] for r in vs))==16 for vs in groups.values()))
