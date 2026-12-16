import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import argparse,json,math,collections,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];O=Path(os.environ.get('STATS_DIR',str(R/'results/cross_model_repeat_v1'/os.environ.get('MODEL_KEY','unset')/'statistics')))
LANGS=['python','cpp','java','haskell','javascript','go','rust']

def match_lengths(d,ids,caliper=8):
 pairs=[]
 for q in np.unique(d['q'][ids]):
  ix=ids[d['q'][ids]==q];c=ix[d['y'][ix]];e=ix[~d['y'][ix]];edges=[]
  for i in c:
   for j in e:
    gap=abs(int(d['length'][i])-int(d['length'][j]))
    if gap<=caliper and d['length'][i]//32==d['length'][j]//32 and d['cut'][i]==d['cut'][j]:edges.append((gap,int(d['seed'][i]),int(d['seed'][j]),int(i),int(j)))
  used=set();local=[]
  for _,_,_,i,j in sorted(edges):
   if i not in used and j not in used:used.update([i,j]);local.append((i,j))
  if len(local)>=5:pairs.extend(local)
 return pairs

def cohorts(d):
 buckets=collections.defaultdict(list)
 for i,(q,h) in enumerate(zip(d['q'],d['codehash'])):buckets[(int(q),str(h))].append(i)
 unique=[];conflicts=0
 for ix in buckets.values():
  if len(set(d['y'][ix]))>1:conflicts+=len(ix);continue
  unique.append(min(ix,key=lambda i:d['seed'][i]))
 unique=np.array(sorted(unique),dtype=int);pairs=match_lengths(d,unique)
 matched=np.array(sorted({i for p in pairs for i in p}),dtype=int);qs=np.unique(d['q'][matched])
 raw=np.flatnonzero(np.isin(d['q'],qs));dedup=unique[np.isin(d['q'][unique],qs)]
 return dict(raw=raw,dedup=dedup,dedup_length=matched),pairs,dict(total_questions=len(np.unique(d['q'])),retained_questions=len(qs),retained_question_ids=qs.tolist(),unique_answers=len(unique),conflicting_duplicate_records_excluded=conflicts,matched_pairs=len(pairs),matching='Greedy closest length, caliper 8 tokens, same 32-token bin and cutoff status; >=5 pairs/question')

def crossmean(b):
 n=len(b);return float((b.sum()-np.trace(b))/(n*(n-1))) if n>1 else None

def metrics(d,ids):
 qs=np.unique(d['q'][ids]);order=sorted(ids,key=lambda i:(int(d['q'][i]),not bool(d['y'][i]),int(d['seed'][i])))
 ids=np.array(order);qid=np.searchsorted(qs,d['q'][ids]);gid=2*qid+(~d['y'][ids]).astype(int)
 starts=np.r_[0,np.flatnonzero(np.diff(gid))+1];counts=np.diff(np.r_[starts,len(ids)]);assert len(counts)==2*len(qs) and counts.min()>=5
 a=d['x'][ids].astype(np.float32);k=int(a[0].sum());assert np.all(a.sum(1)==k);j=a@a.T;j/=2*k-j
 sums=np.add.reduceat(np.add.reduceat(j,starts,axis=0),starts,axis=1).astype(np.float64)
 mean=sums/counts[:,None]/counts[None,:]
 w=(np.diag(sums)-counts)/(counts*(counts-1));wc=w[::2];we=w[1::2];wce=mean[np.arange(0,len(counts),2),np.arange(1,len(counts),2)]
 bc=mean[::2,::2];be=mean[1::2,1::2];bce=(mean[::2,1::2]+mean[1::2,::2])/2
 bp=(bc+be+2*bce)/4;wp=(wc+we+2*wce)/4
 point=dict(W_CC=float(wc.mean()),W_EE=float(we.mean()),W_CE=float(wce.mean()),B_CC=crossmean(bc),B_EE=crossmean(be),B_CE=crossmean(bce),W_pool=float(wp.mean()),B_pool=crossmean(bp),correct_minus_error=float((wc-we).mean()))
 point['same_minus_cross']=point['W_pool']-point['B_pool'] if len(qs)>1 else None
 return dict(ids=ids,qs=qs,gid=gid,starts=starts,counts=counts,j=j,x=a.astype(np.uint8),wc=wc,we=we,wce=wce,wp=wp,bc=bc,be=be,bce=bce,bp=bp,point=point)

def bootstrap(m,rng,n=5000):
 q=len(m['qs']);w=rng.multinomial(q,np.full(q,1/q),size=n).astype(float);out={}
 for name,vals in [('W_CC',m['wc']),('W_EE',m['we']),('W_CE',m['wce']),('W_pool',m['wp']),('correct_minus_error',m['wc']-m['we'])]:out[name]=w@vals/q
 for name,b in [('B_CC',m['bc']),('B_EE',m['be']),('B_CE',m['bce']),('B_pool',m['bp'])]:
  b=b.copy();np.fill_diagonal(b,0);den=q*q-(w*w).sum(1);out[name]=np.divide(np.einsum('ij,ij->i',w@b,w),den,out=np.full(n,np.nan),where=den>0)
 out['same_minus_cross']=out['W_pool']-out['B_pool']
 return {k:np.nanquantile(v,[.025,.975]).tolist() for k,v in out.items()}

def strata(d,m):
 bags=collections.defaultdict(list)
 for pos,i in enumerate(m['ids']):bags[(bool(d['y'][i]),int(d['length'][i])//32,bool(d['cut'][i]))].append(pos)
 return [np.array(v,dtype=int) for v in bags.values()]

def cross_panel(m,rng,n):
 q=len(m['qs']);qa=rng.integers(q,size=n);qb=(qa+rng.integers(1,q,size=n))%q
 ga=2*qa+rng.integers(2,size=n);gb=2*qb+rng.integers(2,size=n)
 a=m['starts'][ga]+(rng.random(n)*m['counts'][ga]).astype(int);b=m['starts'][gb]+(rng.random(n)*m['counts'][gb]).astype(int)
 return a,b

def within_panel(m):
 aa=[];bb=[];ww=[];q=len(m['qs'])
 for qi in range(q):
  c=np.arange(m['starts'][2*qi],m['starts'][2*qi]+m['counts'][2*qi]);e=np.arange(m['starts'][2*qi+1],m['starts'][2*qi+1]+m['counts'][2*qi+1])
  for ix in [c,e]:
   u,v=np.triu_indices(len(ix),1);aa.extend(ix[u]);bb.extend(ix[v]);ww.extend(np.full(len(u),.25/q/len(u)))
  u=np.repeat(c,len(e));v=np.tile(e,len(c));aa.extend(u);bb.extend(v);ww.extend(np.full(len(u),.5/q/len(u)))
 return np.array(aa),np.array(bb),np.array(ww)

def membership_test(m,groups,rng,nperm,panel):
 a,b,w=within_panel(m);ca,cb=panel;j=m['j'];obs=float(w@j[a,b]-j[ca,cb].mean());null=np.empty(nperm)
 for t in range(nperm):
  p=np.arange(len(j))
  for ix in groups:p[ix]=rng.permutation(ix)
  null[t]=w@j[p[a],p[b]]-j[p[ca],p[cb]].mean()
 return dict(observed_panel_delta=obs,null_mean=float(null.mean()),p=float((1+(null>=obs).sum())/(nperm+1)),permutations=nperm,definition='Whole activation sets shuffled between sample slots within outcome, length bin and cutoff strata; module frequencies and coactivation preserved exactly'),null

def label_test(m,pairs,rng,nperm):
 pos={int(i):k for k,i in enumerate(m['ids'])};coeff=[];q=len(m['qs'])
 for qi in range(q):
  start=m['starts'][2*qi];n=int(m['counts'][2*qi]);end=start+2*n
  assert n==m['counts'][2*qi+1]
  rows=m['j'][start:end,start:end].sum(1,dtype=np.float64)-1
  for c,e in pairs:
   if c in pos and start<=pos[c]<end:coeff.append((rows[pos[c]-start]-rows[pos[e]-start])/(n*(n-1)*q))
 coeff=np.array(coeff);obs=float(coeff.sum());assert abs(obs-m['point']['correct_minus_error'])<1e-6
 null=np.empty(nperm)
 for s in range(0,nperm,100):
  size=min(100,nperm-s);null[s:s+size]=(2*rng.integers(2,size=(size,len(coeff)))-1)@coeff
 return dict(observed=obs,p=float((1+(np.abs(null)>=abs(obs)-1e-12).sum())/(nperm+1)),permutations=nperm,definition='Two-sided sign permutations swapping correct/error labels within same-question length-matched answer pairs'),null

def curveball_sweep(a,groups,rng):
 for ix in groups:
  p=rng.permutation(ix);p=p[:len(p)//2*2];left=p[::2];right=p[1::2]
  if not len(left):continue
  x=a[left];y=a[right];common=x&y;exclusive=x^y;take=exclusive.sum(1)//2
  ranks=np.argsort(np.where(exclusive,rng.random(exclusive.shape),2.),axis=1)
  chosen=np.zeros_like(x);rr=np.arange(len(left))[:,None];chosen[rr,ranks]=np.arange(a.shape[1])[None,:]<take[:,None]
  a[left]=common|chosen;a[right]=common|(exclusive&~chosen)

def fixed_margin_test(m,groups,seed,draws,burn,thin,panel):
 ca,cb=panel;obs=float(m['j'][ca,cb].mean());chains=[];base=m['x'].astype(bool)
 for chain in range(4):
  rng=np.random.default_rng(seed+chain*100003);a=base.copy()
  for _ in range(burn):curveball_sweep(a,groups,rng)
  vals=[]
  for _ in range(draws):
   for __ in range(thin):curveball_sweep(a,groups,rng)
   overlap=np.logical_and(a[ca],a[cb]).sum(1);vals.append(float((overlap/(2*int(base[0].sum())-overlap)).mean()))
  assert np.all(a.sum(1)==base.sum(1))
  for ix in groups:assert np.array_equal(a[ix].sum(0),base[ix].sum(0))
  chains.append(vals);print('fixed-margin chain',chain+1,'done',flush=True)
 c=np.array(chains);null=c.ravel();half=draws//2
 if half>=2:
  split=np.concatenate([c[:,:half],c[:,-half:]],axis=0);within=np.var(split,axis=1,ddof=1).mean();between=half*np.var(split.mean(1),ddof=1);rhat=float(np.sqrt(((half-1)/half*within+between/half)/within)) if within>0 else None
 else:rhat=None
 lag=[float(np.corrcoef(v[:-1],v[1:])[0,1]) if len(v)>2 and np.std(v[:-1])>1e-15 and np.std(v[1:])>1e-15 else None for v in c]
 mixing_ok=rhat is not None and rhat<1.1 and all(v is not None and abs(v)<.8 for v in lag)
 return dict(observed_panel_B=obs,exact_B=m['point']['B_pool'],null_mean=float(null.mean()),excess_over_null=float(obs-null.mean()),p=float((1+(null>=obs).sum())/(len(null)+1)),draws=len(null),burn_sweeps=burn,thin_sweeps=thin,split_rhat=rhat,lag1_by_chain=lag,mixing_ok=mixing_ok,definition='Four conditional fixed-margin Curveball chains, preserving the selected module count per row and each module count within outcome/length/cutoff strata; Monte Carlo approximation, not independent exact permutations'),null

def run(lang,args):
 d=dict(np.load(O/(lang+'.npz'),allow_pickle=False));seed=202612070+LANGS.index(lang)*100000;rng=np.random.default_rng(seed)
 views,pairs,coverage=cohorts(d);result=dict(language=lang,seed=seed,coverage=coverage,views={},status='complete',smoke=args.smoke)
 if args.smoke:
  qs=coverage['retained_question_ids'][:3];views={k:v[np.isin(d['q'][v],qs)] for k,v in views.items()};pairs=[p for p in pairs if d['q'][p[0]] in qs]
 if len(np.unique(d['q'][views['dedup_length']]))<2:
  result['status']='insufficient_matched_questions'
 else:
  for name,ids in views.items():
   m=metrics(d,ids);result['views'][name]=dict(samples=len(ids),questions=len(m['qs']),point=m['point'],ci95=bootstrap(m,rng,100 if args.smoke else 5000));print(name,len(ids),len(m['qs']),flush=True)
   if name!='dedup_length':del m
  groups=strata(d,m);panel=cross_panel(m,rng,1000 if args.smoke else 100000);panel2=cross_panel(m,rng,1000 if args.smoke else 100000)
  result['cross_panel']=dict(pairs=len(panel[0]),first=float(m['j'][panel].mean()),second=float(m['j'][panel2].mean()),exact=m['point']['B_pool'])
  result['cross_panel']['max_abs_error']=max(abs(result['cross_panel'][k]-m['point']['B_pool']) for k in ['first','second'])
  result['length_balance']=dict(mean_C=float(d['length'][m['ids']][d['y'][m['ids']]].mean()),mean_E=float(d['length'][m['ids']][~d['y'][m['ids']]].mean()),max_pair_gap=max(abs(int(d['length'][c])-int(d['length'][e])) for c,e in pairs))
  t1,n1=membership_test(m,groups,rng,19 if args.smoke else 1999,panel);print('membership done',flush=True)
  t2,n2=label_test(m,pairs,rng,99 if args.smoke else 9999);print('labels done',flush=True)
  t3,n3=fixed_margin_test(m,groups,seed+77,5 if args.smoke else 250,5 if args.smoke else 100,2 if args.smoke else 10,panel)
  result['tests']=dict(same_question=t1,correct_vs_error=t2,cross_fixed_margin=t3)
  result['small_cohort_warning']=len(m['qs'])<20
  np.savez_compressed(O/((lang+'_smoke' if args.smoke else lang)+'_nulls.npz'),same_question=n1,correct_vs_error=n2,cross_fixed_margin=n3)
 out=O/((lang+'_smoke' if args.smoke else lang)+'_analysis.json');out.write_text(json.dumps(result,indent=2,allow_nan=False));print('DONE',lang,flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--language',choices=LANGS,required=True);ap.add_argument('--smoke',action='store_true');run(**dict(lang=(a:=ap.parse_args()).language,args=a))
