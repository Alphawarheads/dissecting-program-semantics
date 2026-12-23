from common114 import *
import run12 as run
guard()
check=sys.argv[1]=='pilot'
root=ROOT/('pilot0' if check else '0');root.mkdir(exist_ok=True)
run.H=root
run.held=list(range(1064))
lock=root/'lock.json'
if not lock.exists():
 import shutil
 tmp=root/f'lock{idx}.tmp';shutil.copyfile(H/'lock.json',tmp);tmp.replace(lock)
assert digest(lock)==digest(H/'lock.json')
if check:
 k=smoke_keys[idx];ks=[k]
else:ks=targets((train+dev)[idx])
bank={}
for h in dict.fromkeys(calibration+ks):
 bank[h]=frequ(C,h,P(f'rank41/units/{h}.npz'),dict(mlp=24*4864,head=24*14))
plans={}
run.plan=lambda k:plans[k]
with ThreadPoolExecutor(1) as pool:
 futures=[]
 for k in ks:
  path=root/f'bank{k}.npz'
  if check:
   import shutil
   shutil.copyfile(H/path.name,path)
  else:np.savez_compressed(path,**makebank(bank,ks,k))
  ce=observe(k)['compile_fail']
  plans[k]=dict(ce=ce,cache=digest(C/f'{k}.json'),bank=digest(path))
  run.run(k,check)
  futures.append(pool.submit(grade,root,C,k))
  if check:
   peers=targets(T[k]['problem_id'])
   for h in peers:
    if h not in bank:bank[h]=frequ(C,h,P(f'rank41/units/{h}.npz'),dict(mlp=24*4864,head=24*14))
   assert all(np.isfinite(v).all() for v in makebank(bank,peers,k).values())
 for f in futures:f.result()
 if check:
  assert read(root/f'score{k}.json')['status']==read(H/f'score{k}.json')['status']
print('PASS Qwen',idx,ks)
