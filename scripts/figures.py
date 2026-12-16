from pathlib import Path
import csv
root = Path(__file__).resolve().parents[1]
D = root/'figures'
D.mkdir(exist_ok=True)
def read(name):
    with (root/'tables'/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
s = read('E21_across_IDs.csv')
h = read('E23_category.csv')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np, math
navy='#193451';teal='#087d77';orange='#bd5324';slate='#526375'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'text.color':navy,'axes.labelcolor':navy,'xtick.color':slate,'ytick.color':slate,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0,'axes.titleweight':'bold','axes.titlesize':9,'pdf.fonttype':42})

runs = np.loadtxt(root/'figures'/'module_selection.tsv', delimiter='\t', dtype=int)
d = {'x': runs[:,1:], 'y': runs[:,0]}
raw = np.arange(100)
assert d['x'].shape == (100,48) and np.all(d['x'].sum(1)==10)
c,e = np.zeros((2,24,14))
for row in read('E1_heatmap.csv'):
    if row['component'] == 'attention_head':
        i, j = int(row['layer']), int(row['head'])
        c[i,j] = int(row['pass_n']) / int(row['per_group'])
        e[i,j] = int(row['fail_n']) / int(row['per_group'])
assert (c[19,9]*31,e[19,9]*31)==(18,9)
def save(fig,name):
 fig.savefig(D/(name+'.png'),dpi=360,facecolor='white',bbox_inches='tight',pad_inches=.025)
 plt.close(fig)
fig=plt.figure(figsize=(6.3,4.65))
fig.text(.002,.970,'A    Module selection across 100 generations',fontsize=9.5,weight='bold')
for j,name in enumerate(['Attention','MLP']):
 for ok,bot,height,color in [(True,.765,.092,teal),(False,.592,.163,orange)]:
  ax=fig.add_axes([.133+.441*j,bot,.421,height])
  a=d['x'][raw[d['y'][raw]==ok],j::2]
  ax.imshow(a,aspect='auto',interpolation='nearest',cmap=LinearSegmentedColormap.from_list('c',['#e7edf2',color]))
  ax.set_yticks([])
  if j==0:ax.text(-.031,.5,('Pass\n36' if ok else 'Fail\n64'),transform=ax.transAxes,ha='right',va='center',color=color,weight='bold')
  if ok:ax.set_title(name+'  /  layer',pad=3,fontsize=8);ax.set_xticks([])
  else:ax.set_xticks([0,4,8,12,16,20,23])
fig.text(.002,.482,'B    Attention head selection in 31 matched pairs',fontsize=9.5,weight='bold')
freq=LinearSegmentedColormap.from_list('freq',['#eef3f6','#7cc9bf','#197970','#132e50'])
diff=LinearSegmentedColormap.from_list('diff',['#aa3915','#efa574','#f8f8f7','#68b7c9','#003f76'])
lim=math.ceil(abs(c-e).max()*10)*10
for j,(v,title) in enumerate([(c,'Pass (%)'),(e,'Fail (%)'),(c-e,'Pass minus fail (pp)')]):
 left=.094+.313*j
 ax=fig.add_axes([left,.124,.276,.284])
 im=ax.imshow(v*100,cmap=freq if j<2 else diff,vmin=0 if j<2 else -lim,vmax=100 if j<2 else lim,aspect='auto',interpolation='nearest')
 ax.set_title(title,pad=4,fontsize=8)
 ax.set_xticks([0,3,6,9,13]);ax.set_yticks([0,5,10,15,20,23] if not j else [])
 ax.tick_params(labelsize=7)
 if j==0:ax.set_ylabel('Layer')
 if j==2:
  for a,b in [(19,9),(14,8)]:ax.add_patch(plt.Rectangle((b-.5,a-.5),1,1,edgecolor='#141d2f',lw=.85,facecolor='none'))
 fig.colorbar(im,cax=fig.add_axes([left,.051,.276,.018]),orientation='horizontal',ticks=[0,50,100] if j<2 else [-lim,0,lim]).ax.tick_params(labelsize=7,pad=2)
fig.text(.002,.072,'Head',fontsize=7)
save(fig,'recurrence')
v=read('E22_cross_language.csv')
fig,axes=plt.subplots(1,3,figsize=(6.3,1.82))
fig.subplots_adjust(left=.066,right=.99,top=.8,bottom=.19,wspace=.54)
for idx,(ax,src,cols,labels,title) in enumerate(zip(axes,[s,v,h],[['gap'],['CC','EE','CE'],['CC','EE','CE']],[['C − E'],['CC','EE','CE'],['CC','EE','CE']],['2.1   Across IDs','2.2   Across languages','2.3   Within category'])):
 a=[i for i in src if int(i['n'])>=20 and i.get('eligible','True')=='True']
 ax.axvline(0,ls='--',color='#9eacb8',lw=.8,zorder=0)
 for pos,col in enumerate(cols):
  key='gap' if col=='gap' else 'delta_'+col
  g=sorted(a,key=lambda r:float(r[key]))
  xx=np.array([100*float(r[key]) for r in g])
  sup=np.array([r['support_'+col]=='True' for r in g])
  offsets=[]
  for j,t in enumerate(xx):
   for dy in [0,.12,-.12,.24,-.24,.36,-.36,.48,-.48]:
    if all(abs(dy-oy)>.09 or t-ox>([.11,.12,.077][idx]) for ox,oy in zip(xx[:j],offsets)):break
   offsets.append(dy)
  y=np.array(offsets)*(.84 if idx else 2)+pos
  for b in [False,True]:
   ax.scatter(xx[sup==b],y[sup==b],s=10 if b else 8,facecolor=teal if b else 'white',edgecolor=teal if b else '#8096ac',lw=.62)
  ax.plot([np.median(xx)]*2,[pos-.30,pos+.30],lw=1.6,color=orange)
 ax.set_title(title,fontsize=8.1,pad=7)
 ax.set_yticks(range(len(cols)),labels,fontsize=7.2);ax.set_ylim(len(cols)-.46,-.54)
 ax.tick_params(axis='x',labelsize=7.1)
 ax.spines['bottom'].set_visible(True);ax.spines['bottom'].set_color('#bac8d2')
 ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
save(fig,'contrasts')
