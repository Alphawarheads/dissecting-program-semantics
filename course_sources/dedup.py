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

from itertools import combinations
def save(file,rows):
 with (A/file).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
  w.writeheader();w.writerows(rows)
v={x['id']:x for x in csv.DictReader((A/'versions.csv').open(encoding='utf8'))}
assert len(v)==len(a)+len(e)
titles={x['id']:x['title'] for x in a}
titles.update({'Exercism:'+x['track']+'/'+x['kind']+'/'+x['slug']:x['name'] for x in e})
def key(x):return re.sub(r'[\W_]+','',x.lower())
parent={i:i for i in v};log=[]
def root(i):
 while i!=parent[i]:i=parent[i]
 return i
def merge(i,j,reason):
 p,q=sorted([root(i),root(j)])
 if p!=q:
  parent[q]=p;log.append(dict(left=i,right=j,reason=reason))
seen={}
def link(i,reason,value):
 if value:merge(i,seen.setdefault((reason,value),i),reason)
def norm(t):return ' '.join(t.lower().split())
docs={}
for line in (A/'corpus.jsonl').open(encoding='utf8'):
 x=json.loads(line);i=x['id'];t=norm(x['text']);docs[i]=t
 if len(t)>64:link(i,'same text',t)
 if i.startswith('Exercism:'):link(i,'canonical slug',i.split('/')[-1])
 if i.startswith('CodingBat:'):link(i,'function',key(titles[i]))
 if i.startswith('Harvard CS50X:') and i.split(':')[1][0] in '126':
  link(i,'CS50 port',i.split('/',1)[1].replace('world','hello'))
 if i.startswith('AOJ'):
  body=re.split(r'sample\s*input|入力例',t)[0]
  if len(body)>160:link(i,'same statement',body)
for pair in json.loads((R/'merge.json').read_text('utf8')):merge(*pair,'manual')
save('merges.csv',log)
# Exact prefix filtering of shingle sets for near matches.
idx=collections.defaultdict(list);sets={};near=[];titles_seen=collections.defaultdict(list)
for i,t in docs.items():
 if root(i)!=i:continue
 ts=key(titles[i]);tok=re.findall(r'\w+|[^\w\s]',t)
 sh={hash(tuple(tok[n:n+5])) for n in range(len(tok)-4)}
 if not sh:continue
 sets[i]=sh;pool=set()
 if len(ts)>3:
  pool.update(titles_seen[ts]);titles_seen[ts].append(i)
 for g in sorted(sh)[:len(sh)-int(.70*len(sh))+1]:
  pool.update(idx[g]);idx[g].append(i)
 for j in sorted(pool):
  same=ts==key(titles[j]);b=sets[j]
  if not same and min(len(sh),len(b))<.70*max(len(sh),len(b)):continue
  n=len(sh&b);sim=n/(len(sh)+len(b)-n)
  if same or sim>=.70:near.append(dict(left=j,right=i,title_match=int(same),jaccard=round(sim,4)))
if near:save('review.csv',near)
for i,r in v.items():
 r['family']=root(i);r['evaluable']=int(r['evidence'] in ('test_files','judge','check50','tmc_id'))
 r['eligible']=int(r['evaluable'] and r['policy']=='conditional')
 r['local_tests']=int(r['eligible'] and r['evidence']=='test_files')
 r['canonical3']=int(r['local_tests'] and int(r['pairs'])>=3)
save('manifest.csv',list(v.values()))
def counts(rows):
 def num(f):return len({x['family'] for x in rows if f(x)})
 return dict(records=len(rows),indexed=num(lambda x:True),signal=num(lambda x:x['evaluable']),hold=num(lambda x:x['evaluable'] and not x['eligible']),conditional=num(lambda x:x['eligible']),local_tests=num(lambda x:x['local_tests']),canonical3=num(lambda x:x['canonical3']),canonical20=num(lambda x:x['canonical3'] and int(x['pairs'])>=20),judge_examples=num(lambda x:x['evidence']=='judge' and int(x['pairs'])>0),difficulty_versions=sum(bool(x['original_difficulty']) for x in rows))
stats=[dict(source=s,**counts([x for x in v.values() if x['source']==s])) for s in sorted({x['source'] for x in v.values()})]
stats.append(dict(source='TOTAL',**counts(list(v.values()))));save('counts.csv',stats)
print(stats[-1],len(near))
