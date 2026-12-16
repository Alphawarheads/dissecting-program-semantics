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

import zipfile
from bs4 import BeautifulSoup
def save(file,rows):
 with (A/file).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
  w.writeheader();w.writerows(rows)
def raw(k):return (D/'raw'/k).read_text('utf8',errors='replace')
z={p.stem:zipfile.ZipFile(p) for p in A.glob('*.zip')}
def get(repo,path):
 archive=z[repo]
 try:return archive.read(archive.namelist()[0]+path).decode('utf8','replace')
 except KeyError:return ''
archives=[]
for repo,v in sorted(z.items()):
 lic=next(n for n in v.namelist() if n.count('/')==1 and '/LICENSE' in n)
 archives.append(dict(repo=repo.replace('_','/',1),revision=v.comment.decode(),license_file=lic.split('/')[1],license_sha256=hashof(v.read(lic))))
save('archives.csv',archives)
def walk(x):
 if x.get('properties',{}).get('tmcname'):yield x
 for y in x.get('children',[]):yield from walk(y)
def content(x):return '' if x.get('type')=='comment' else x.get('value','')+' '.join(map(content,x.get('children',[])))
tmc={}
for k in read('snapshots.csv'):
 if k['local'].startswith(('hel_','jav_')):
  for x in walk(json.loads(raw(k['local']))['result']['data']['page']['htmlAst']):
   tmc[x['properties']['tmcname']]=content(x).strip()
def cases(d):
 if 'input' in d and 'expected' in d:yield d
 for c in d.get('cases',[]):yield from cases(c)
def exact(x):
 if isinstance(x,list):return all(map(exact,x))
 if isinstance(x,dict):return 'error' not in x and all(map(exact,x.values()))
 return type(x) in [bool,int,str]
def canonical(slug):
 d=get('exercism_problem-specifications','exercises/'+slug+'/canonical-data.json')
 out={}
 if d:
  for c in cases(json.loads(d)):
   if not exact(c['input']) or not exact(c['expected']):continue
   k=json.dumps([c.get('property'),c['input']],sort_keys=True)
   if k in out and json.dumps(out[k]['expected'],sort_keys=True)!=json.dumps(c['expected'],sort_keys=True):return []
   out[k]={x:c.get(x) for x in ('property','input','expected','uuid')}
 return list(out.values())
def examples(t):
 io=[];pending=None
 for p in t.select('pre'):
  h=p.find_previous(['h1','h2','h3','h4','p','pre','strong','b'])
  tag=re.sub(r'\s+','',h.get_text().lower()) if h else ''
  val=p.get_text().replace('\r','').strip('\n')
  if not val.strip() or re.search(r'\n\.\n',val):continue
  if re.fullmatch(r'(?:sampleinput|inputsample|入力例|入力サンプル|input)[#.:：0-9()]*',tag):pending=val
  elif pending is not None and re.fullmatch(r'(?:sampleoutput|outputsample|出力例|出力サンプル|output)[#.:：0-9()]*',tag):
   io.append(dict(input=pending,expected=val));pending=None
 return io
prolog=(D/'raw/prolog99').read_text('latin1')
licenses=json.loads((R/'rights.json').read_text('utf8'))
rows=[];docs={};groups={};samples={}
cache=A
if len(sys.argv)>3:
 A=Path(sys.argv[3]);A.mkdir(parents=True,exist_ok=True)
prior={}
if len(sys.argv)>4:
 old=Path(sys.argv[4])
 assert old.resolve()!=A.resolve()
 prior={x['id']:x for x in csv.DictReader((old/'versions.csv').open(encoding='utf8')) if x['source'].startswith('AOJ') and x['evidence']=='judge'}
 olddocs={x['id']:x for x in map(json.loads,(old/'corpus.jsonl').open(encoding='utf8')) if x['id'] in prior}
local=(A/'corpus.jsonl').open('w',encoding='utf8')
def norm(t):return ' '.join(t.lower().split())
for r in a+[dict(source='Exercism',id='Exercism:'+x['track']+'/'+x['kind']+'/'+x['slug'],language=x['language'],url=x['url'],section=x['kind'],original_difficulty=x['difficulty'],group='practice',**{k:x[k] for k in ('track','slug','kind')}) for x in e]:
 s=r['source'];i=r['id'];uid=i.split(':',1)[1];family=i;diff=r['original_difficulty']
 t=proof=sha='';status='no_grader';pairs=[];test='';path=cache/name(r)
 if i in prior and path.exists() and hashof(path.read_bytes())==prior[i]['page_sha256'] and '...' not in olddocs[i]['text']:
  rows.append(prior[i]);print(json.dumps(olddocs[i],ensure_ascii=False),file=local);continue
 if s=='Exercism':
  repo='exercism_'+r['track'];slug=r['slug'];base='exercises/'+r['kind']+'/'+slug+'/'
  family='Exercism:'+slug
  t=get(repo,base+'.docs/instructions.md')
  cfg=json.loads(get(repo,base+'.meta/config.json') or '{}')
  files=cfg.get('files',{}).get('test',[])
  if files and all(get(repo,base+f).strip() for f in files) and t.strip():
   status='test_files';test='|'.join(base+f for f in files)
   if r['kind']=='practice':pairs=canonical(slug)
 elif s=='Rustlings':
  test='exercises/'+(r['section']+'/' if r['section'] else '')+uid+'.rs'
  t=get('rust-lang_rustlings',test)
  if re.search(r'#\s*\[\s*test\s*\]\s*(?:#.*\s*)*fn ',t):status='test_files'
  elif t:status='compile_only'
 elif s=='Helsinki Haskell MOOC':
  p,num=uid.split('-');test='exercises/'+p.replace('.hs','Test.hs')
  t=re.split(r'^--\s*Ex\s*\d+\b',raw('hs_'+p).split('\n',int(r['url'].split('#L')[1])-1)[-1][3:],flags=re.M|re.I)[0]
  if re.search(r'\(\s*'+num+r'\s*,\s*"',get('moocfi_haskell-mooc',test)) and t.strip():status='test_files'
 elif s.startswith('Helsinki'):
  t=tmc.get(uid,'')
  if t and 'sandbox' not in r['title'].lower():status='tmc_id';test=uid
 elif s.startswith('Prolog'):
  m=re.search('>'+uid+r'<[^>]+>\s*\((\*+)\)',prolog,re.I)
  if m:diff=m[1]
 elif r['group']=='bundle':status='bundle'
 elif r['group']!='textbook':
  status='missing'
  if path.exists():
   data=path.read_bytes();sha=hashof(data);page=data.decode('utf8','replace')
   if s.startswith('AOJ'):
    start=page.find('<div class="description">')
    if start>=0:page=page[start:].split('<div class="spacer60">')[0]
   html=BeautifulSoup(page,'html.parser')
   if s.startswith('AOJ') or s=='CSES':
    b=html.select_one('.description' if s!='CSES' else '.md')
    if b:
     t=b.get_text(' ',strip=True)
     if len(t)>50:
      status='judge';pairs=examples(b)
   elif s=='CodingBat':
    m=re.search(r'Difficulty:\s*([\d.]+)',html.get_text())
    if m:diff=m[1]
    b=html.select_one('.minh')
    if b:
     t=b.get_text(' ',strip=True)
     family=s+':'+re.sub(r'[^a-z0-9]','',r['title'].lower())
     if t and ('→' in html.get_text() or '->' in html.get_text()):status='judge'
   else:
    t=(html.select_one('main') or html).get_text(' ',strip=True)
    m=re.search(r'check50(?:\s+|\(\s*["\x27])([a-zA-Z0-9_.-]+/[\w/.-]+)',t)
    status='check50' if m else 'no_grader'
    if m:test=m[1]
    if s=='Harvard CS50X' and uid.startswith(('1/','6/')):family=s+':'+uid[2:].replace('world','hello')
 license,url=licenses[s];policy='hold' if license=='unresolved' or 'ND' in license else 'conditional'
 if path.exists() and not sha:sha=hashof(path.read_bytes())
 digest=hashof(norm(t).encode()) if t.strip() else ''
 if digest and len(norm(t))>64:docs[i]=norm(t)
 groups[i]=family
 if pairs:samples[i]=pairs
 rows.append(dict(id=i,source=s,language=r['language'],section=r['section'],original_difficulty=diff,url=r['url'],rights=license,policy=policy,evidence=status,test=test,pairs=len(pairs),text_sha256=digest,page_sha256=sha))
 if t:print(json.dumps(dict(id=i,text=t,cases=pairs),ensure_ascii=False),file=local)
local.close()
save('versions.csv',rows)
