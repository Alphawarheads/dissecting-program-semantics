from pathlib import Path
import json,csv,statistics as st
d=Path(__file__).resolve().parents[2]/'results'
rows=[json.loads((d/f'row{i}.json').read_text()) for i in range(35)]
assert len(set((r['model'],r['language']) for r in rows))==35
for keys in [['CC','EE','CE'],['gap']]:
 a=sorted([(r.get('p_'+k,1),i,k) for i,r in enumerate(rows) for k in keys])
 q=1.
 for i in range(len(a),0,-1):
  p,j,k=a[i-1];q=min(q,p*len(a)/i)
  r=rows[j]
  if 'p_'+k not in r:continue
  r['q_'+k]=q
  r['support_'+k]=r['eligible'] and q<.05 and (r['lo_'+k]>0 or (k=='gap' and r['hi_gap']<0))
with (d/'summary.csv').open('w',newline='') as h:
 w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
valid=[r for r in rows if r['eligible']]
print('eligible',len(valid))
for m in dict.fromkeys(r['model'] for r in rows):
 print(m,[(r['language'],r['n']) for r in valid if r['model']==m])
for k in ['CC','EE','CE','gap']:
 print(k, [round(st.median(r[j+'_'+k] for r in valid)*100,3) for j in ['A','B','C','delta']] if k!='gap' else round(st.median(r['gap'] for r in valid)*100,3),sum(r['gap' if k=='gap' else 'delta_'+k]>0 for r in valid),sum(r['support_'+k] for r in valid))
 if k!='gap':print('ordered',sum(r['A_'+k]>r['B_'+k]>r['C_'+k] for r in valid))
