import csv,json,numpy as np
from pathlib import Path
from collections import Counter
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
T=Path('tables/nine')
def read(f):return list(csv.DictReader((T/(f+'.csv')).open()))
def key(r):return r['model'],r['language']
a=read('units/comparison');mods={key(r):r for r in read('E1_language')}
u={(key(r),r['kind']):r for r in a}
M=['qwen25-coder-05b','qwen25-general-05b','qwen3-06b','lfm2-700m','gemma3-270m','granite-4.0-350m','lfm2-350m','Hunyuan-0.5B-Instruct','ERNIE-4.5-0.3B-PT']
ms=['Qwen2.5-Coder','Qwen2.5','Qwen3','LFM2-700M','Gemma 3','Granite','LFM2-350M','Hunyuan','ERNIE']
ll=['python','cpp','java','haskell','javascript','go','rust']
langs=['Python','C++','Java','Haskell','JavaScript','Go','Rust']
g=[(m,l) for m in M for l in ll]
def med(b,k):return np.median([float(r[k]) for r in b]).item()
for m in M+[None]:
 b=[r for r in a if r['kind']=='MLP' and (not m or r['model']==m)]
 e=[r for r in b if int(r['n'])>=20]
 h=[u[key(r),'Head'] for r in e]
 print(m,sum(int(r['pairs']) for r in b),sum(int(r['pairs']) for r in e),sum(int(r['n']) for r in e),[(sum(r['D_support']=='True' for r in t),sum(float(r['D'])>0 for r in t),med(t,'D')) for t in [e,h] if t])
for b in [e,h]:
 print([med(b,k) for k in 'CC EE CE gain_CC gain_EE gain_CE D S'.split()],sum(r['S_support']=='True' for r in b),min(float(r[k+'_lo']) for r in b for k in ['gain_CC','gain_EE','gain_CE']))
print('modules', [med([mods[key(r)] for r in e],'matched_W_'+k) for k in ['CC','EE','CE']])
z=read('hidden/coverage');print(len(z),sum(int(r['C'])+int(r['E']) for r in z),sum(int(r['empty']) for r in z))
c=read('hidden/H9_cross');w=read('hidden/H9_within');d=read('hidden/H9_dense')
for k in ['CC','EE','gap']:
 b=[r for r in c if r['condition']==k]
 print(k,len(b),sum(int(r['support']) for r in b),min(float(r['q']) for r in b),[med([r for r in b if int(r['depth'])==x],'cka') for x in range(5,100,10)])
print(len(w),sum(int(r['support']) for r in w),med(w,'delta_cos'),Counter(r['language'] for r in c if r['condition']=='CC' and r['depth']=='95'))
print([med([r for r in w if r['model']==m],'delta_cos') for m in M if m!=M[4]])
print('ranges',[(k,min(float(r[k]) for r in a if r['eligible']=='True'),max(float(r[k]) for r in a if r['eligible']=='True')) for k in ['D_lo','D_hi']],min(float(r['D']) for r in a),max(float(r['D']) for r in a))
assert len(z)==9576 and len(c)==2490 and len(w)==880 and len(a)==124
assert all(int(r['n'])==int(mods[key(r)]['matched_ids']) and int(r['pairs'])==int(mods[key(r)]['matched_pairs']) for r in a)
for group in [e,h]:
 for k in ['D','S']:
  b=sorted(a,key=lambda r:float(r[k+'_p']))
  q=1
  for i in reversed(range(len(b))):
   q=min(q,126*float(b[i][k+'_p'])/(i+1))
   assert np.isclose(q,float(b[i][k+'_q']))
for k in ['CC','EE','delta']:
 b=[r for r in d if r['condition']==k]
 print(k,len(b),med(b,'overlap'),med(b,'cka'))
for k in ['MLP','Head']:
 cells=[r for r in read('units/cells') if r['kind']==k and int(mods[key(r)]['matched_ids'])>=20]
 avg={}
 for r in cells:avg.setdefault(r['problem'],[]).append(float(r['D']))
 vals=np.array([np.mean(t) for t in avg.values()])
 print(k,len(cells),sum(float(r['D'])>0 for r in cells),len(vals),sum(vals>0),vals.mean(),np.quantile(np.random.default_rng(18).choice(vals,(5000,len(vals))).mean(1),[.025,.975]))
print('negative',[(key(r),r['D']) for r in h if float(r['D'])<0])
print('pairs',len(set((r['A'],r['B']) for r in c)))
fig,axs=plt.subplots(1,3,figsize=(9,11.35),sharey=True)
fig.subplots_adjust(left=.325,right=.99,bottom=.075,top=.97,wspace=.08)
rows=[]
for i,(ax,t,col) in enumerate(zip(axs,['Modules','MLP neurons','Attention heads'],['#36577a','#007367','#a45015'])):
 ax.set_title(t,fontsize=12,weight='bold',color=col,pad=8)
 ax.set(xlim=(-6.3,10.9),ylim=(62.6,-.6),xticks=[-5,0,5,10],yticks=[])
 ax.tick_params(length=0,labelsize=10)
 for s in ax.spines.values():s.set_visible(False)
 for y in range(0,63,14):ax.axhspan(y-.5,y+6.5,color='#eff4f7',xmin=(-1.55 if i==0 else 0),clip_on=False)
 ax.axvline(0,lw=.9,color='#718398',ls='--')
 def label(x,y,s,**kw):ax.text(x,y,s,transform=ax.get_yaxis_transform(),va='center',**kw)
 if not i:
  for x,s in [(-1.51,'Model'),(-.75,'Language'),(-.16,'n')]:label(x,-1.8,s,weight='bold',size=10,color='#364e61')
 for y,k in enumerate(g):
  r=mods[k];n=int(r['matched_ids']);good=n>=20
  if not i:
   if y%7==0:label(-1.51,y,ms[y//7],size=9.6,weight='bold',color='#172d40')
   label(-.75,y,langs[y%7],size=9.4,color='#24394c')
   label(-.06,y,str(n),ha='right',size=9.4,color='#263c50' if good else '#656b73')
  if not n:
   ax.text(3,y,'NA',color='#606878',size=8,va='center');continue
  if not i:
   singleton={(M[4],'java'):-0.05069599151611329,(M[6],'haskell'):0.27535612535612536-0.25008892342225675}
   v=singleton[k] if n==1 else float(r['correct_minus_error'])
   if good:lo,hi=json.loads(r['correct_error_ci']);ok=r['correct_error_assessment']=='correct_higher'
  else:
   r=u[k,['','MLP','Head'][i]];v,lo,hi=[float(r[z]) for z in ('D','D_lo','D_hi')];ok=r['D_support']=='True'
  assert -6.3<100*v<10.9
  if good:
   assert lo*100>=-6.3 and hi*100<=10.9
   ax.plot([100*lo,100*hi],[y,y],color=col,lw=1.3)
   ax.plot(100*v,y,'o',ms=4.7,mec=col,mfc=col if ok else 'white',mew=1.2)
  else:ax.plot(100*v,y,'^',ms=5.8,mec='white',mew=.45,mfc='#636770')
  rows.append(dict(model=k[0],language=k[1],n=n,unit=t,D_pp=100*v,lo_pp=100*lo if good else '',hi_pp=100*hi if good else '',support=ok if good else 'descriptive'))
fig.text(.65,.036,'Pass minus fail overlap (percentage points)',ha='center',size=11)
fig.savefig('figures/effects63.pdf',bbox_inches='tight',pad_inches=.05)
fig.savefig('figures/effects63.png',dpi=155,bbox_inches='tight',pad_inches=.05)
with (T/'effects63.csv').open('w',newline='') as out:
 writer=csv.DictWriter(out,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
fig,(ax,ay)=plt.subplots(2,1,figsize=(8,5.3),layout='constrained',height_ratios=[1,1.3])
x=np.arange(5,100,10)
for k,name,col in [('CC','Pass','#007367'),('EE','Fail','#ae5105')]:
 vals=np.array([[float(r['cka']) for r in c if r['condition']==k and int(r['depth'])==j] for j in x])
 lo,y,hi=np.quantile(vals,[.25,.5,.75],axis=1)
 ax.fill_between(x,lo,hi,color=col,alpha=.13)
 ax.plot(x,y,'o-' if k=='CC' else 's--',color=col,label=name,ms=4)
ax.set(xticks=x,xlim=(0,100),ylabel='Adjusted CKA',xlabel='Relative depth (%)')
ax.legend(ncol=2,frameon=False,loc='upper left')
ax.spines[['top','right']].set_visible(False)
ax.set_title('A    Cross-model alignment by outcome',loc='left',weight='bold')
matrix=np.full((9,7),np.nan)
for i,m in enumerate(M):
 for j,l in enumerate(ll):
  v=[r for r in w if key(r)==(m,l)]
  if v:matrix[i,j]=med(v,'delta_cos')
im=ay.imshow(matrix,aspect='auto',cmap='YlGnBu',vmin=min(0,np.nanmin(matrix)))
ay.set(xticks=range(7),xticklabels=langs,yticks=range(9),yticklabels=ms)
ay.set_title('B    Pass–fail direction across problems (median cosine over layers)',loc='left',weight='bold')
ay.set_facecolor('#edf0f2')
for (i,j),val in np.ndenumerate(matrix):
 ay.text(j,i,'—' if np.isnan(val) else f'{val:.3f}',ha='center',va='center',color='white' if im.norm(val)>.55 else '#193047',fontsize=9)
fig.savefig('figures/geometry9.pdf',bbox_inches='tight')
fig.savefig('figures/geometry9.png',dpi=160,bbox_inches='tight')

t=[r for r in read('E22') if int(r['n'])>=20]
fig,axs=plt.subplots(1,2,figsize=(9,4.6),layout='constrained')
for ax,k,title in zip(axs,['CC','EE'],['Two passes','Two failures']):
 mat=np.full((7,7),np.nan)
 counts=np.zeros_like(mat,int)
 for i,l in enumerate(ll):
  for j,o in enumerate(ll):
   rows=[r for r in t if {r['left'],r['right']}=={l,o}]
   if rows:mat[i,j]=100*med(rows,'delta_'+k);counts[i,j]=len(rows)
 print(k,counts[0],np.nanmin(mat),np.nanmax(mat),med(t,'delta_'+k),sum(float(r['q_length_'+k])<.05 for r in t))
 ax.imshow(mat,cmap='BrBG',vmin=-1.2,vmax=1.2)
 labels=['Py','C++','Java','Hs','JS','Go','Rust']
 ax.set(xticks=range(7),xticklabels=labels,yticks=range(7),yticklabels=labels,title=title)
 ax.set_facecolor('#edf0f2')
 for (i,j),v in np.ndenumerate(mat):
  if i!=j:ax.text(j,i,'NA' if np.isnan(v) else f'{v:+.2f}\n({counts[i,j]})',ha='center',va='center',size=9,color='white' if abs(v)>.73 else '#152635')
fig.savefig('figures/language9.pdf',bbox_inches='tight')
print('CE',med(t,'delta_CE'))
for m in M:
 rows=[r for r in read('E25') if r['model']==m and r['cohort']=='common4' and int(r['n'])>=20]
 if rows:print(m,len(rows)//18,[round(100*med([r for r in rows if r['outcome']==o],k),3) for o,k in [('CC','problem'),('EE','problem'),('CE','problem'),('CC','problem_no_equal_code'),('CC','prompt')]])
for policy in ['correct','normalized_correct']:
 for j in range(2,6):
  rows=[r for r in read('E24_outcomes') if r['policy']==policy and r['task']=='T'+str(j)]
  print(policy,j,[sum(int(r[k]) for r in rows) for k in ['correct','incorrect','missing']])



