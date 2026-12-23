import re
from s6fast.gate6 import gate
kinds=['boundary','compare','loop','return']
op=re.compile(r'^(?:===?|!==?|<=?|>=?|/=|is|in|not)$')
bound=re.compile(r'^(?:-?\d+|len|length|size|count|nil|None|null|nullptr|false|true|True|False|empty|isEmpty|is_empty|end|n|m|max|min|limit|threshold|xs|[A-Za-z_]\w*)\b')
def kind(src,l,name,candidates):
 if not gate(src,l,name):return None
 if l not in ('python','haskell'):
  # Check the first closing brace of the requested function, not the net balance.
  clean=re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'',lambda m:' '*len(m[0]),src,flags=re.S)
  header=re.search(r'\b'+re.escape(name)+r'\b\s*\([^;{}]*?\)[^;{}]*?\{',clean)
  if not header:return None
  depth=1
  for c in re.findall(r'[{}]',clean[header.end():]):
   depth+=1 if c=='{' else -1
   if depth==0:return None
 s=src.rstrip(' \t');line=s.split('\n')[-1]
 if l=='python' and re.search(r"(?m)^\s*(?:#|>>>|\x60)",line):return None
 if any(len(re.findall(r'(?<!\\)'+q,line))%2 for q in ('"',"'")):return None
 vals=[v.strip() for v in candidates]
 if any(not v or v.startswith(('//','#','--','/*','\x60')) for v in vals[:2]):return None
 expr=bool(re.match(r'^[\w(\[\-+!*&]',vals[0]))
 # Operators are identified from the predicted alternatives, never the recorded next token.
 if op.fullmatch(vals[0]) and re.search(r'[\w\]\)]$',s) and not re.search(r'\b(?:return|let|const|new|for|if|while|case|else|match|def|func|static|pub|fn|class|import|type|int|long|double|float|bool|char|void|vector|Vec|List|ArrayList|Map|Set|HashMap|String|Option|Result)$',s):
  if vals[0] in ('in','not','is') and l!='python':return None
  if vals[0]=='/=' and l!='haskell':return None
  if re.search(r'\bfor\s+\w+\s*$',line) and vals[0]=='in':return None
  return 'compare'
 if not expr:return None
 # An explicit range bound, loop condition, or iterable.
 if re.search(r'\b(?:range|xrange)\s*\(\s*(?:[^)]*,\s*)?$',line) or re.search(r'\bfor\s+[^{};]*(?:\bin\b|\brange\b|\.\.=?)\s*$',line) or re.search(r'\bfor\s*\([^;()]*;\s*(?:[\w.]+\s*[<>]=?\s*)?$',line) or re.search(r'\bwhile\s*\(?\s*$',line) or (l=='go' and re.search(r'\bfor\s+[^{};]*;\s*(?:[\w.]+\s*[<>]=?\s*)?$',line)) or (l in ('rust','haskell') and re.search(r'\.\.=?\s*$',line)):
  return 'loop'
 # The operand of a comparison in a guard, including empty and sentinel checks.
 if re.search(r'(?:\b(?:if|elif|unless|while|guard)\b|^\s*\|)',line) and re.search(r'(?:[<>]=?|==={0,1}|!==?|/=|\bis(?: not)?)\s*$',line) and bound.match(vals[0]):return 'boundary'
 if re.search(r'\breturn\s*(?:\(\s*)?$',line):return 'return'
 if l=='haskell' and re.search(r'(?m)^\s*'+re.escape(name)+r'\b(?!\s*::)[^=\n]*=\s*$',s) and vals[0] not in ('let','where','do'):return 'return'
 if l=='rust' and re.search(r'\bfn\s+'+re.escape(name)+r'\s*\([^{}]*\)\s*->\s*[^{}]+\{\s*$',s) and vals[0] not in ('let','for','while','return','use','const','loop') and not re.match('^//',vals[0]):return 'return'
 return None
def allowed(i,seed):
 # Rotate admissible classes independently of outcomes, including draws that skip earlier sites.
 return [set(['loop','return']),set(['compare','return']),set(['boundary','return']),set(['loop','compare']),set(['boundary']),set(['return'])][(i+seed)%6]
def test():
 tests=[
 ('python','def f(x):\n    if x < ',['0','1'],'boundary'),
 ('python','def f(x):\n    if x ',['<=','>'],'compare'),
 ('python','def f(x):\n    for i in range(',['x','1'],'loop'),
 ('python','def f(x):\n    return ',['x','0'],'return'),
 ('cpp','int f(int x){ if (x == ',['0','1'],'boundary'),
 ('java','int f(int x){ for (int j=0; j < ',['n','x'],'loop'),
 ('javascript','function f(x){ return x ',['===','!=='],'compare'),
 ('haskell','f :: Int -> Int\nf x = ',['x','0'],'return'),
 ('rust','fn f(x:i32) -> i32 {\n    ',['x','0'],'return'),
 ('go','func f(x int) int { for j := range ',['x','arr'],'loop'),
 ('python','def f(x):\n    # return ',['x','0'],None),
 ('cpp','int f(int x){ return x; }\nint main(){ return ',['x','0'],None),
 ('rust','fn f(x:i32) -> i32 {\n    let x = ',['x','0'],None),
 ('javascript','function f(x){ let y = "return ',['x','0'],None)]
 for l,s,v,g in tests:assert kind(s,l,'f',v)==g,(l,s,v,g,kind(s,l,'f',v))
 print('semantic tests PASS',len(tests))
if __name__=='__main__':test()
