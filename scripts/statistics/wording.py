import os
"""Same-problem vs different-problem module overlap under changed instructions."""
import csv,itertools,json,sys
from pathlib import Path
import numpy as np
from analysis import cohorts,LANGS,crossmean
R=Path(__file__).resolve().parents[2]
O=R/'results/multi_prompt_v1'/os.environ['MODEL_KEY']
variants=['P1','P2','P3','P4']

def load(path):
    with np.load(path,allow_pickle=False) as z:
        d={k:z[k] for k in ('x','y','q','length','seed','codehash','cut')}
    assert np.all(d['x'].sum(1)==int(np.ceil(.2*d['x'].shape[1])))
    _,pairs,info=cohorts(d)
    return {q:np.array([(c,e) for c,e in pairs if d['q'][c]==q]).T for q in info['retained_question_ids']},d

def similarity(a,b,i,j,same,exclude_equal):
    x,n,s,h=a
    y,m,t,g=b
    z=x[i]@y[j].T
    z/=2*int(x[i,0].sum())-z
    def blocks(u):
        return np.add.reduceat(np.add.reduceat(u,s,axis=0),t,axis=1)
    totals=blocks(z)
    counts=n[:,None]*m
    for k in range(len(n)):
        if same and i==j:
            totals[k,k]-=n[k]
            counts[k,k]-=n[k]
        elif not same and exclude_equal:
            a1=slice(s[k],s[k]+n[k])
            b1=slice(t[k],t[k]+m[k])
            eq=h[i,a1,None]==g[j,None,b1]
            totals[k,k]-=z[a1,b1][eq].sum()
            counts[k,k]-=eq.sum()
    assert counts.min()>0
    return totals/counts

def matrices(d,g,qs):
    n=np.array([g[q].shape[1] for q in qs])
    idx=np.concatenate([g[q] for q in qs],axis=1)
    return d['x'][idx].astype(float),n,np.r_[0,n.cumsum()[:-1]],d['codehash'][idx]

def contrast(a,b,qs,rng,exclude_equal):
    n=len(qs)
    w=rng.multinomial(n,np.full(n,1/n),size=5000).astype(float)
    denom=n*n-(w*w).sum(1)
    def boot(z):
        z=z.copy()
        diag=z.diagonal().copy()
        np.fill_diagonal(z,0)
        return w@diag/n,np.divide(((w@z)*w).sum(1),denom,out=np.full(len(w),np.nan),where=denom>0)
    perm=rng.random((9999,n)).argsort(axis=1)
    for label,pairs in [('CC',[(0,0)]),('EE',[(1,1)]),('CE',[(0,1),(1,0)])]:
        def sim(x,y,within):
            return np.mean([similarity(x,y,i,j,within,exclude_equal) for i,j in pairs],axis=0)
        u=(sim(a,a,True)+sim(b,b,True))/2
        v=sim(a,b,False)
        A,B,C,D=u.diagonal().mean(),crossmean(u),v.diagonal().mean(),crossmean(v)
        result=dict(outcome=label,A=A,B=B,C=C,D=D)
        aa,bb=boot(u)
        cc,dd=boot(v)
        for key,val,z in [('problem',C-D,cc-dd),('prompt',B-D,bb-dd),('interaction',A-B-C+D,aa-bb-cc+dd)]:
            result[key]=val
            result[key+'_lo'],result[key+'_hi']=np.nanpercentile(z,[2.5,97.5])
        if not exclude_equal:
            result['problem_p']=(1+np.sum(v[np.arange(n),perm].mean(1)>=C-1e-12))/10000
        yield result

def main():
    rows=[]
    for il,l in enumerate(LANGS):
        loaded={k:load((R/'results/cross_model_repeat_v1'/os.environ['MODEL_KEY']/'statistics' if k=='P1' else O/k/'statistics')/(l+'.npz')) for k in variants}
        common=sorted(set.intersection(*(set(v[0]) for v in loaded.values())))
        for ix,(j,k) in enumerate(itertools.combinations(variants,2)):
            for mode,qs in [('common4',common),('pairwise',sorted(loaded[j][0].keys()&loaded[k][0].keys()))]:
                base=dict(language=l,left=j,right=k,cohort=mode,n=len(qs),ids=' '.join(map(str,qs)))
                if len(qs)<2:
                    rows.extend(dict(**base,outcome=o) for o in ['CC','EE','CE'])
                    continue
                a,b=[matrices(loaded[v][1],loaded[v][0],qs) for v in (j,k)]
                seed=20261213+il*100+ix
                plain=contrast(a,b,qs,np.random.default_rng(seed),False)
                sensitivity=contrast(a,b,qs,np.random.default_rng(seed),True)
                for z,z2 in zip(plain,sensitivity):
                    rows.append(dict(**base,**z,C_no_equal_code=z2['C'],problem_no_equal_code=z2['problem'],sensitivity_lo=z2['problem_lo'],sensitivity_hi=z2['problem_hi']))
        print(l,len(common),flush=True)
    for mode in ['common4','pairwise']:
        block=sorted([r for r in rows if r['cohort']==mode],key=lambda r:r.get('problem_p',1))
        q=1.
        for i in reversed(range(len(block))):
            r=block[i]
            q=min(q,r.get('problem_p',1)*len(block)/(i+1))
            if 'problem_p' in r:
                r['problem_q']=q
                r['support']=r['n']>=20 and q<.05 and r['problem_lo']>0
    assert len(rows)==252
    with (O/'prompt_contrasts.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
if __name__=='__main__':main()
