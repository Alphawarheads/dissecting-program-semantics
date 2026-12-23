import re
def gate(src,l,name):
 # Online prefix only. Ignore leading Markdown, reject after a closing fence.
 s=src.lstrip()
 if s.startswith(chr(96)*3):
  if '\n' not in s:return False
  s=s.split('\n',1)[1]
 if chr(96)*3 in s:return False
 n=re.escape(name)
 if l=='python':
  m=re.search(r'(?m)^[ \t]*(?:async\s+)?def\s+'+n+r'\s*\([^)]*\)\s*(?:->[^:\n]+)?:',s)
  if not m:return False
  rem=s[m.end():]
  if re.search(r'\n[^ \t\n#]',rem):return False
  marker='#'
 elif l=='haskell':
  m=re.search(r'(?m)^[ \t]*'+n+r'\b(?![ \t]*::)[^=\n]*(?:=(?!=)|\|)',s)
  if not m:return False
  rem=s[m.end():];marker='--'
 else:
  m=re.search(r'\b'+n+r'\b\s*\([^;{}]*?\)[^;{}]*?\{',s)
  if not m:return False
  rem=s[m.end():];marker='//'
  if rem.count('}')>rem.count('{'):return False
  if rem.rfind('/*')>rem.rfind('*/'):return False
 line=rem.rsplit('\n',1)[-1]
 if marker in line:return False
 if l=='haskell' and rem.rfind('{-')>rem.rfind('-}'):return False
 if l=='python' and any(rem.count(q*3)%2 for q in ['"',chr(39)]):return False
 return True
def test():
 for l,head,comment in [('python','def f(x):\n    ','#'),('haskell','f :: Int -> Int\nf x = ','--'),('cpp','int f(int x) {','//'),('rust','fn f(x:i32)->i32 {','//'),('java','public static int f(int x) {','//'),('javascript','function f(x){','//'),('go','func f(x int) int {','//')]:
  assert not gate(head.split('(')[0].split('::')[0],l,'f')
  assert gate(head+'return ',l,'f') and not gate(head+comment+' foo',l,'f')
  assert not gate(head+'return '+chr(96)*3,l,'f')
if __name__=='__main__':test();print('gate PASS')
