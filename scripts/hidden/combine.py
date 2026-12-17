import csv, numpy as np,sys
from pathlib import Path
D=Path(__file__).resolve().parent
T=D.parents[1]/'tables' if (D.parents[1]/'tables').exists() else D
def load(name):
 return list(csv.DictReader((T/('H5_'+name+'.csv')).open()))
def merge(name):
 rows=[r for p in sorted((D/'results17').glob('*_'+name+'.csv')) for r in csv.DictReader(p.open())]
 assert len(rows)==dict(within=500,cross=510,dense=26688)[name],len(rows)
 if name!='dense':
  for group in set(r.get('condition','delta') for r in rows):
   b=sorted([z for z in rows if z.get('condition','delta')==group],key=lambda z:float(z['p']),reverse=True)
   q=1
   for i,z in enumerate(b):
    q=min(q,float(z['p'])*len(b)/(len(b)-i));z['q']=q;z['support']=int(q<.05 and (float(z['lo'])>0 or float(z['hi'])<0))
 with (T/('H5_'+name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def med(r,k):return np.median([float(z[k]) for z in r])
def stats():
 w=load('within');c=load('cross')
 for g in ['CC','EE','gap']:
  a=[z for z in c if z['condition']==g]
  print(g,[(round(med(b,'cka'),3),round(med(b,'raw'),3),sum(int(x['support']) for x in b)) for b in [[z for z in a if int(z['depth'])==j] for j in range(5,100,10)]])
 for m in sorted(set(z['model'] for z in w)):
  a=[z for z in w if z['model']==m]; b=[[z for z in a if int(z['layer'])==j] for j in range(1,int(a[0]['layers'])+1)]
  print(m,len(b[0]),[round(float(med(t,'delta_cos')),3) for t in b])
  for l in sorted(set(z['language'] for z in a)):
   h=[int(z['layer']) for z in a if z['language']==l and int(z['support'])]
   print(l,len(h),h[:3],h[-2:])
 print('within',len(w),sum(int(x['support']) for x in w))
if __name__=='__main__':
 if '--merge' in sys.argv:
  for name in ['within','cross','dense']:merge(name)
 stats()
