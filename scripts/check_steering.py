"""Run with Python 3 and NumPy from the repository root."""
import csv
from collections import Counter
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
folder=root/'tables'/'steering'
def read(name):
    with (folder/name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
models=['granite-4.0-350m','qwen25-coder-05b','qwen25-general-05b','qwen3-06b','lfm2-700m','lfm2-350m','gemma3-270m','Hunyuan-0.5B-Instruct','ERNIE-4.5-0.3B-PT']
names=['Granite','Qwen2.5-Coder','Qwen2.5','Qwen3','LFM2-700M','LFM2-350M','Gemma 3','Hunyuan','ERNIE']
methods=['baseline','random','single_pass8','static_pair_pass8','joint_pass8']
rows=read('by_cell.csv')
def line(a):
    if str(a[-1]).startswith('+') and float(a[-1]) > 0:
        a = a[:-1] + [r'\textbf{' + a[-1] + '}']
    return ' & '.join(map(str,a))+r'\\'
a=[]
for m,n in zip(models[:4],names):
    v=[]
    for method in methods:
        z=[r for r in rows if r['model']==m and r['method']==method]
        assert len(z)==len(set((r['problem'],r['language']) for r in z))==192
        v.append(100*sum(float(r['pass8']) for r in z)/192)
    a.append(line([n]+[f'{s:.2f}' for s in v]+[f'{v[-1]-v[0]:+.2f}']))
results={}
report=[]
for ds in ['MBPP','HumanEval']:
    rows=[r for r in read('full_cells.csv') if r['dataset']==ds and r['matched']!='']
    rows += [r for r in read('cells.csv') if r['dataset']==('mb' if ds=='MBPP' else 'he')]
    ids=sorted(set(r['problem'] for r in rows))
    assert len(ids)==32
    ms=models if ds=='MBPP' else models[4:]
    data={(r['problem'],r['lang'],r['model']):(int(r['plain']),int(r['matched'])) for r in rows}
    assert len(data)==len(rows)==192*len(ms)
    weights=np.random.default_rng(257).multinomial(32,[1/32]*32,10000)
    for m in ms+['Pooled']:
        z=np.array([[data[p,l,k] for l in ['cpp','java','haskell','javascript','go','rust'] for k in (ms if m=='Pooled' else [m])] for p in ids])
        x,y=z[:,:,0],z[:,:,1]
        d=(y-x).sum(1)
        c=Counter({0:1})
        for t in d:
            nxt=Counter()
            for h,v in c.items():
                nxt[h+t]+=v
                nxt[h-t]+=v
            c=nxt
        p=sum(v for h,v in c.items() if abs(h)>=abs(d.sum()))/2**32
        lo,hi=np.quantile(100*(weights@d)/x.size,[.025,.975])
        res=[x.sum(),y.sum(),(y>x).sum(),(x>y).sum()]
        results[ds,m]=res
        report.append([ds,m,x.size,*res,100*d.sum()/x.size,lo,hi,p])
    print(report[-1])
assert results['MBPP','Pooled']==[895,912,61,44]
assert results['HumanEval','Pooled']==[207,211,30,26]
with (folder/'paired.csv').open('w',newline='') as f:
    writer=csv.writer(f,lineterminator='\n')
    writer.writerow('dataset model n plain matched gained lost delta_pp lo95 hi95 signflip_p'.split())
    writer.writerows(report)
b=[]
for m,n in zip(models+['Pooled'],names+['Pooled']):
    x,y,g,l=results['MBPP',m]
    k=1728 if m=='Pooled' else 192
    if k==1728:b.append(r'\midrule')
    b.append(line([n,f'{100*x/k:.2f}',f'{100*y/k:.2f}',f'{100*(y-x)/k:+.2f}']))
tex=(root/'paper'/'steering.tex').read_text(encoding='utf8')
if 'ROWS8' in tex:
    (root/'paper'/'steering.tex').write_text(tex.replace('ROWS8','\n'.join(a)).replace('ROWS44','\n'.join(b)),encoding='utf8')
else:
    assert all(row in tex for row in a+b)
print('\n'.join(a+b))


# Table 6 uses ordered slots from experiment 11.4, including the held subset.
with (root/'tables/exploration/paired_summary.csv').open() as f:
    ordered={(r['split'],r['model'],r['metric'],r['arm']):r
             for r in csv.DictReader(f) if r['reference']=='baseline'}
main=(root/'paper/neurips_2026.tex').read_text(encoding='utf8')
panel=main.split(r'\label{tab:dynamic}')[1].split(r'\end{table}')[0]
for m,n,split in [(m,n,'all') for m,n in zip(models,names)]+[('all','All problems','all'),('all','Reserved subset','held')]:
    row=[n]
    for k in ('p50','p100'):
        full=ordered[split,m,k,'frozen114']
        logits=ordered[split,m,k,'logits_only']
        assert full['ref_total']==logits['ref_total']
        values = [float(v) for v in (full['ref_pct'], logits['rate_pct'], full['rate_pct'])]
        row.extend(r'\textbf{' + f'{v:.2f}' + '}' if v == max(values) else f'{v:.2f}' for v in values)
    assert line(row) in panel,row
print('Tables 6, 7 and 8 verified.')
