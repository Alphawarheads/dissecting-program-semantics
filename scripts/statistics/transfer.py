"""Paired descriptive and permutation analyses of top-module Jaccard overlap."""
import os,sys,csv,json,itertools
from pathlib import Path
for k in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[k]='1'
import numpy as np
from analysis import cohorts,LANGS,crossmean
def bh(p):
 order=sorted(range(len(p)),key=lambda i:p[i]);q=[1.]*len(p);last=1.
 for rank in range(len(p),0,-1):
  i=order[rank-1];last=min(last,p[i]*len(p)/rank);q[i]=last
 return q
R=Path(__file__).resolve().parents[2]
base=R/'results'
out=base/'transfer'
out.mkdir(exist_ok=True,parents=True)
models=['qwen25-coder-05b','qwen25-general-05b','qwen3-06b','lfm2-700m','gemma3-270m']
old={(r['model'],r['language']):r for r in csv.DictReader((R/'tables/E1_robustness.csv').open())}
N=9999
def load(src,lang):
    with np.load(src/(lang+'.npz'),allow_pickle=False) as z:
        d={k:z[k] for k in ('q','seed','length','y','codehash','cut','x')}
    _,pairs,c=cohorts(d)
    groups={}
    for q in c['retained_question_ids']:
        ids=np.array([(a,b) for a,b in pairs if d['q'][a]==q]).T
        assert np.all(d['y'][ids[0]]) and not d['y'][ids[1]].any()
        groups[q]=(d['x'][ids],d['length'][ids],d['codehash'][ids])
    return groups

def stack(g,qs):
    n=np.array([g[q][0].shape[1] for q in qs])
    start=np.r_[0,np.cumsum(n)[:-1]]
    return np.concatenate([g[q][0] for q in qs],axis=1).astype(float),n,start

def jac(a,b):
    z=a@b.T
    return z/(a.sum(1)[:,None]+b.sum(1)[None,:]-z)

def matrix(a,b,i,j):
    x,n,s=a
    y,m,t=b
    z=jac(x[i],y[j])
    return np.add.reduceat(np.add.reduceat(z,s,axis=0),t,axis=1)/(n[:,None]*m)

def interval(vals):
    return np.nanpercentile(vals,[2.5,97.5]).tolist()

def boot_between(z,w):
    a=z.copy()
    np.fill_diagonal(a,0)
    den=w.shape[1]**2-(w*w).sum(1)
    return np.divide(((w@a)*w).sum(1),den,out=np.full(len(w),np.nan),where=den>0)

def flip_test(coeff,rng):
    obs=abs(coeff.sum())
    return (1+sum(np.sum(np.abs((2*rng.integers(2,size=(min(128,N-i),len(coeff)))-1)@coeff)>=obs-1e-12) for i in range(0,N,128)))/(1+N)

def contrast(a,b,same_language,rng):
    # CC minus EE is linear in within-pair label signs. The two mixed terms cancel.
    x,n,s=a
    y,m,t=b
    h=len(n)
    ix=np.repeat(np.arange(h),n)
    iy=np.repeat(np.arange(h),m)
    z=jac(x[0],y[0])-jac(x[1],y[1])
    if same_language:
        z*=ix[:,None]!=iy
        coeff=((z+jac(x[0],y[1]) - jac(x[1],y[0]))*(ix[:,None]!=iy)@(1/m[iy]))/n[ix]/(h*(h-1))
    else:
        mix=jac(x[0],y[1])-jac(x[1],y[0])
        mask=ix[:,None]==iy
        coeff=np.r_[((z+mix)*mask).sum(1)/(n*m)[ix],((z-mix)*mask).sum(0)/(n*m)[iy]]/(2*h)
    return coeff.sum(),flip_test(coeff,rng)

def same(model,l,g,rng):
    qs=sorted(g)
    r=dict(model=model,language=l,n=len(qs),ids=' '.join(map(str,qs)))
    ref=old[model,l]
    assert len(qs)==int(ref['questions'])
    h=len(qs)
    if h<2:return r
    a=stack(g,qs)
    cc,ee,ce=[matrix(a,a,i,j) for i,j in [(0,0),(1,1),(0,1)]]
    for k,z in [('CC',cc),('EE',ee),('CE',ce)]:
        r['B_'+k]=crossmean(z)
        assert abs(float(ref['B_'+k])-r['B_'+k])<1e-6
    r['gap'],r['p_gap']=contrast(a,a,True,rng)
    assert abs(r['gap']-crossmean(cc-ee))<1e-8
    w=rng.multinomial(h,np.full(h,1/h),size=5000).astype(float)
    r['lo_gap'],r['hi_gap']=interval(boot_between(cc-ee,w))
    for key in ('cross_observed','cross_null','cross_panel_excess','cross_q','cross_assessment'):
        r[key]=ref[key]
    # Leave one question out. Test the most frequent module from the other questions.
    for i,k in enumerate(['C','E']):
        f=np.array([g[q][0][i].mean(0) for q in qs])
        choice=(f.sum(0)-f).argmax(1)
        r['heldout_top1_'+k]=f[np.arange(h),choice].mean()
        r['uniform_rate']=f.mean()
    return r

def cross(model,l,u,g,h,rng):
    qs=sorted(g.keys()&h.keys())
    n=len(qs)
    r=dict(model=model,left=l,right=u,n=n,ids=' '.join(map(str,qs)))
    if n<2:return r
    a,b=stack(g,qs),stack(h,qs)
    cc,ee,ce,ec=[matrix(a,b,i,j) for i,j in [(0,0),(1,1),(0,1),(1,0)]]
    w=rng.multinomial(n,np.full(n,1/n),size=5000).astype(float)
    p=rng.random((N,n)).argsort(axis=1)
    idx=np.arange(n)
    for k,z in [('CC',cc),('EE',ee),('CE',(ce+ec)/2)]:
        d=z.diagonal().mean()
        r['same_'+k]=d
        r['other_'+k]=crossmean(z)
        r['delta_'+k]=d-crossmean(z)
        r['lo_'+k],r['hi_'+k]=interval(w@z.diagonal()/n-boot_between(z,w))
        r['p_'+k]=(1+np.sum(z[idx,p].mean(1)>=d-1e-12))/(N+1)
        if k=='CE':continue
        # Sensitivity: shuffle only within adjacent length-ranked blocks in each direction.
        for side,group,arr in [('left',g,z.T),('right',h,z)]:
            rank=np.argsort([group[q][1][int(k=='EE')].mean() for q in qs],kind='stable')
            perm=np.empty_like(p)
            for block in np.array_split(rank,max(1,n//4)):
                perm[:,block]=block[rng.random((N,len(block))).argsort(axis=1)]
            scores=arr[idx,perm].mean(1)
            r['length_p_'+side+'_'+k]=(1+np.sum(scores>=d-1e-12))/(N+1)
            r['length_excess_'+side+'_'+k]=d-scores.mean()
        r['p_length_'+k]=max(r['length_p_left_'+k],r['length_p_right_'+k])
    r['gap'],r['p_gap']=contrast(a,b,False,rng)
    assert abs(r['gap']-np.diag(cc-ee).mean())<1e-8
    r['lo_gap'],r['hi_gap']=interval(w@np.diag(cc-ee)/n)
    return r

def adjust(rows,keys):
    tests=[(r,k) for r in rows for k in keys]
    for (r,k),q in zip(tests,bh([r.get('p_'+k,1) for r,k in tests])):
        if r['n']<2:continue
        r['q_'+k]=q
        if k.startswith('length'):continue
        r['support_'+k]=bool(r['n']>=20 and q<.05 and (r['lo_'+k]>0 or (k=='gap' and r['hi_gap']<0)))
def save(rows,file):
    with (out/file).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':
    s=[];c=[]
    for i,m in zip([0,1,2,3,5],models):  # Preserve original RNG streams
        root=base/('statistical_review_v1' if not i else 'cross_model_repeat_v1/'+m+'/statistics')
        groups={l:load(root,l) for l in LANGS}
        for j,l in enumerate(LANGS):
            s.append(same(m,l,groups[l],np.random.default_rng(1312000+i*100+j)))
        for j,(l,u) in enumerate(itertools.combinations(LANGS,2)):
            c.append(cross(m,l,u,groups[l],groups[u],np.random.default_rng(1312050+i*100+j)))
        print(m,'done',flush=True)
    adjust(s,['gap'])
    adjust(c,['CC','EE','CE'])
    adjust(c,['length_CC','length_EE'])
    adjust(c,['gap'])
    save(s,'same_language.csv')
    save(c,'cross_language.csv')
