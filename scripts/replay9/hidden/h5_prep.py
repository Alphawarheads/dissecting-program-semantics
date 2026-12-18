from h5_run import *
sys.path.insert(0,str(R/'scripts/cross_model_stats'))
from analysis import cohorts
i=int(os.environ['SLURM_ARRAY_TASK_ID']);m=M[i];o=D/m;o.mkdir(exist_ok=True)
p=home(m)/'results'/('statistical_review_v1' if i==0 else 'cross_model_repeat_v1/'+m+'/statistics')
pairs={}
for l in L:
 with np.load(p/(l+'.npz')) as f:d={k:f[k] for k in ['q','sid','seed','length','cut','y','codehash']}
 for a,b in cohorts(d)[1]:
  x,y=map(str,d['sid'][[a,b]]);k=x.split(':')[0]
  assert y.split(':')[0]==k and T[int(k)]['language']==l
  pairs.setdefault(k,[]).append([x,y])
(o/'pairs.json').write_text(json.dumps(pairs));print(m,len(pairs))

