"""Smoke checks against independently written functions, never execute fetched code."""
import sys,json,math,calendar,string,collections,unicodedata
from pathlib import Path
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'local'
def collatz(n):
 steps=0
 while n>1:
  n=n//2 if n%2==0 else 3*n+1
  steps+=1
 return steps
def factors(n):
 out=[];d=2
 while d*d<=n:
  while n%d==0:out.append(d);n//=d
  d+=1
 return out+([n] if n>1 else [])
def primes(n):
 sieve=[True]*(n+1)
 for i in range(2,math.isqrt(n)+1):
  if sieve[i]:
   for j in range(i*i,n+1,i):sieve[j]=False
 return [i for i in range(2,n+1) if sieve[i]]
def iso(s):
 t=[c for c in s.lower() if c.isalpha()]
 return len(t)==len(set(t))
def reverse(value):
 groups=[]
 for c in value:
  if groups and unicodedata.category(c).startswith('M'):groups[-1]+=c
  else:groups.append(c)
 return ''.join(reversed(groups))
func={
 'leap':lambda year:calendar.isleap(year),
 'collatz-conjecture':lambda number:collatz(number),
 'reverse-string':reverse,
 'armstrong-numbers':lambda number:sum(int(d)**len(str(number)) for d in str(number))==number,
 'hamming':lambda strand1,strand2:sum(a!=b for a,b in zip(strand1,strand2,strict=True)),
 'pangram':lambda sentence:set(string.ascii_lowercase)<=set(sentence.lower()),
 'isogram':lambda phrase:iso(phrase),
 'prime-factors':lambda value:factors(value),
 'sieve':lambda limit:primes(limit),
 'raindrops':lambda number:''.join(s for d,s in [(3,'Pling'),(5,'Plang'),(7,'Plong')] if number%d==0) or str(number),
}
result={}
for line in (root/'corpus.jsonl').open(encoding='utf8'):
 x=json.loads(line);slug=x['id'].split('/')[-1]
 if not x['id'].startswith('Exercism:python/practice/') or slug not in func:continue
 counts=collections.Counter()
 for c in x['cases']:
  y=func[slug](**c['input'])
  counts['passed' if json.dumps(y)==json.dumps(c['expected']) else 'failed']+=1
 result[slug]=dict(counts)
print(result)
(root/'smoke.json').write_text(json.dumps(result,indent=2)+'\n')
if set(result)!=set(func) or any(c.get('failed') or c.get('passed',0)<3 for c in result.values()):sys.exit(1)
