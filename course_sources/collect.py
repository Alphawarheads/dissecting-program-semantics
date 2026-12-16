from pathlib import Path
import csv,json,re,hashlib,collections,sys
R=Path(__file__).resolve().parent
D=Path(sys.argv[1]) if len(sys.argv)>1 else R/'inventory'
A=Path(sys.argv[2]) if len(sys.argv)>2 else R/'local'
A.mkdir(exist_ok=True,parents=True)
def read(n):return list(csv.DictReader((D/'catalog'/n).open(encoding='utf-8-sig')))
a=read('catalog.csv');e=read('exercism.csv')
def hashof(b):return hashlib.sha256(b).hexdigest()
def name(r):return hashof(r['url'].encode())[:24]
import requests,concurrent.futures as cf,time,threading
from urllib.parse import urlparse
s=threading.local()
def get(pair):
 k,u=pair
 if (A/k).exists():return
 if not hasattr(s,'client'):s.client=requests.Session()
 for i in range(3):
  try:
   r=s.client.get(u,timeout=32)
   if r.ok:
    (A/k).write_bytes(r.content);return
   if r.status_code in (403,404):break
   time.sleep(15 if r.status_code==429 else 2)
  except requests.RequestException:time.sleep(2)
 print('unavailable',k,u,flush=True)
def batch(tasks,n,delay):
 def one(kv):
  if not (A/kv[0]).exists():
   time.sleep(delay);get(kv)
 with cf.ThreadPoolExecutor(n) as pool:list(pool.map(one,tasks.items()))
 print('cached',sum((A/k).exists() for k in tasks),len(tasks),next(iter(tasks.values())),flush=True)
tasks=collections.defaultdict(dict)
for r in a:
 if r['source'].startswith(('Harvard','AOJ','CodingBat','CSES')) or r['group']=='bundle':
  tasks[urlparse(r['url']).netloc][name(r)]=r['url']
repos=['exercism/'+l for l in sorted(set(x['track'] for x in e))]+['exercism/problem-specifications','rust-lang/rustlings','moocfi/haskell-mooc']
with (R/'archives.csv').open(encoding='utf8') as f:
 pins={r['repo']:r['revision'] for r in csv.DictReader(f)}
tasks['github']={repo.replace('/','_')+'.zip':'https://codeload.github.com/'+repo+'/zip/'+pins[repo] for repo in repos}
with cf.ThreadPoolExecutor(10) as p:
 jobs=[p.submit(batch,t,4 if 'aizu' in k else 2,.46 if 'aizu' in k else .35) for k,t in tasks.items()]
 for j in jobs:j.result()
