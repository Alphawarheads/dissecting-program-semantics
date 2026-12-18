import csv, numpy as np,sys
from pathlib import Path
D=Path(__file__).resolve().parent
T=D.parents[1]/'tables' if (D.parents[1]/'tables').exists() else D
def load(name):
 return list(csv.DictReader((T/('H9_'+name+'.csv')).open()))
def merge(name):
 rows=[r for p in sorted((D/'study17').glob('*_'+name+'.csv')) for r in csv.DictReader(p.open())]
 assert rows and all(int(r["n"])>=20 for r in rows)
 if name!='dense':
  for group in set(r.get('condition','delta') for r in rows):
   b=sorted([z for z in rows if z.get('condition','delta')==group],key=lambda z:float(z['p']),reverse=True)
   q=1
   for i,z in enumerate(b):
    q=min(q,float(z['p'])*len(b)/(len(b)-i));z['q']=q;z['support']=int(q<.05 and (float(z['lo'])>0 or float(z['hi'])<0))
 with (T/('H9_'+name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

for name in ('within','cross','dense'):merge(name)
