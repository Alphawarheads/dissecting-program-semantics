from combine import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from itertools import combinations
out=D.parents[1]/'figures' if (D.parents[1]/'figures').exists() else D
M=['qwen25-coder-05b','qwen25-general-05b','qwen3-06b','lfm2-700m','gemma3-270m']
names=['Qwen2.5-Coder','Qwen2.5','Qwen3','LFM2','Gemma 3'];L=['python','cpp','java','haskell','javascript','go','rust'];langs=['Python','C++','Java','Haskell','JS','Go','Rust']
w=load('within');c=load('cross');d=load('dense')
matplotlib.rcParams.update({'pdf.fonttype':42,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.bottom':False,'axes.spines.left':False,'text.color':'#102c43','xtick.color':'#102c43','ytick.color':'#102c43'})
teal=LinearSegmentedColormap.from_list('c',['#f4f8fa','#b3dfdc','#439e9c','#075c70','#092946'])
orange=LinearSegmentedColormap.from_list('o',['#f9f5ee','#ffcf92','#dd743d','#933041','#55112b'])
fig=plt.figure(figsize=(11,8.3))
def txt(x,y,s,size=12):fig.text(x,y,s,weight='bold',fontsize=size)
def heat(ax,g,cm,lo,hi,ys,xs):
 cm.set_bad('#e2e6eb');im=ax.imshow(g,vmin=lo,vmax=hi,aspect='auto',cmap=cm,interpolation='nearest')
 ax.set_xticks(range(len(xs)),xs);ax.set_yticks(range(len(ys)),ys)
 ax.set_xticks(np.arange(g.shape[1]+1)-.5,minor=True);ax.set_yticks(np.arange(g.shape[0]+1)-.5,minor=True)
 ax.grid(which='minor',color='white',linewidth=.7);ax.tick_params(which='both',length=0)
 return im
txt(.025,.956,'A    Cross-model alignment by relative depth')
a=fig.add_axes([.205,.804,.765,.118])
g=np.array([[med([r for r in c if int(r['depth'])==j and r['condition']==k],'cka') for j in range(5,100,10)] for k in ['CC','EE']])
heat(a,g,teal,.48,.79,['Pass / pass','Fail / fail'],[str(x)+'%' for x in range(5,100,10)])
for (i,j),v in np.ndenumerate(g):a.text(j,i,'%.3f'%v,ha='center',va='center',color='white' if v>.615 else '#102c43',weight='bold')
fig.text(.205,.748,'Median adjusted CKA across 17 matched comparisons. No pass–fail gap survives FDR correction.',fontsize=10)
txt(.025,.69,'B    Within-model agreement of pass-minus-fail directions')
rows=[(m,l) for m in M for l in L if any(z['model']==m and z['language']==l for z in w)]
g=np.full((len(rows),28),np.nan);a=fig.add_axes([.205,.14,.765,.515])
for z in w:g[rows.index((z['model'],z['language'])),int(z['layer'])-1]=float(z['delta_cos'])
im=heat(a,g,orange,0,.14,[langs[L.index(l)] for m,l in rows],[str(j) if j%2==0 or j==1 else '' for j in range(1,29)])
for z in w:
 i=rows.index((z['model'],z['language']));j=int(z['layer'])-1
 if z['support']=='1':a.plot(j,i,'o',color='white' if g[i,j]>.067 else '#231e24',ms=3.3)
for m,name in zip(M,names):
 ix=[i for i,p in enumerate(rows) if p[0]==m]
 if ix:a.text(-7,np.mean(ix),name,ha='left',va='center',weight='bold',fontsize=9);a.axhline(max(ix)+.5,c='white',lw=2.4)
a.set_xlabel('Decoder block (1-based)',labelpad=2)
cb=fig.colorbar(im,cax=fig.add_axes([.205,.046,.31,.014]),orientation='horizontal',ticks=[0,.035,.07,.105,.14]);cb.ax.tick_params(labelsize=8)
fig.text(.205,.071,'Mean cosine across distinct problems (clipped)',fontsize=9)
fig.text(.555,.068,'Dots mark q < .05 and a positive 95% interval.',fontsize=9)
fig.text(.555,.042,'Gray marks absent blocks. Rows require at least 20 IDs.',fontsize=9)
fig.text(.555,.016,'Gemma 3 has no eligible language.',fontsize=9)
def save(n):
 for ext in ['pdf','png']:fig.savefig(out/(n+'.'+ext),dpi=200)
save('hidden_layers')
fig.savefig(out/'small.png',dpi=82) if out==D else None
fig=plt.figure(figsize=(11,6.8))
for j,key in enumerate(['CC','EE','delta']):
 arr=[];ov=[];pc=[]
 for m,h in combinations(M,2):
  for l in L:
   s=[z for z in d if (z['A'],z['B'],z['language'],z['condition'])==(m,h,l,key)]
   if not s:continue
   p,q=max(int(z['layerA']) for z in s),max(int(z['layerB']) for z in s)
   idx=lambda n:np.floor((np.arange(20)+.5)*n/20).astype(int)
   for field,v in [('cka',arr),('overlap',ov)]:v.append(np.array([float(z[field]) for z in s]).reshape(p,q)[np.ix_(idx(p),idx(q))])
   pc.append([np.mean([float(z['pc5A']) for z in s]),np.mean([float(z['pc5B']) for z in s])])
 print(key,len(arr),np.median(pc),np.median([np.diag(x) for x in ov]),np.median([np.diag(x) for x in arr]))
 for i,v in enumerate([arr,ov]):
  a=fig.add_axes([.088+j*.283,.558-i*.435,.243,.34])
  im=a.imshow(np.median(v,0),cmap=teal if i==0 else orange,vmin=0,vmax=.85,aspect='auto')
  for f in [a.set_xticks,a.set_yticks]:f([0,9.5,19],['early','mid','late'],fontsize=9)
  if j==0:a.set_ylabel(['CKA','Top-5 subspace overlap'][i],weight='bold')
  if i==0:a.set_title(['Passing','Failing','Pass minus fail'][j],weight='bold')
  if j==2:fig.colorbar(im,cax=fig.add_axes([.913,.558-i*.435,.013,.34]))
fig.text(.088,.038,'Rows and columns index relative depth in models A and B. Each cell is the median of 17 comparisons.',fontsize=10)
save('hidden_grids')
