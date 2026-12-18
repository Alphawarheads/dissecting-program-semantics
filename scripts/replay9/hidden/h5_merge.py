from h5_run import *
import csv
for name in ['coverage','pca','pairs']:
 rows=[]
 for l in L:
  for r in csv.DictReader((D/('analysis_'+l)/(name+'.csv')).open()):rows.append(dict(language=l,**r))
 if name=='coverage':assert len(rows)==9576
 if name=='pairs':assert len(rows)==1764
 with (D/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(name,len(rows))

