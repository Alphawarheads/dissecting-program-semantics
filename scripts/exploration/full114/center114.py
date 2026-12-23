from other114 import *
assert read(work/'pilot.json')['revision']==manifest(mi)['revision']
import subprocess
env=dict(os.environ)
job=subprocess.Popen([sys.executable,'-Bu','full114/part114.py',str(mi)],env=env)
try:
 for k in sorted([h for h in calibration if h%4==idx],key=lambda h:h%128):
  f=cache/f'{k}.lp'
  while not f.exists():
   assert job.poll() is None or f.exists(),(k,job.returncode)
   time.sleep(.3)
  extract(k,read(cache/f'{k}.json'),read(f))
 assert job.wait()==0
finally:
 if job.poll() is None:job.terminate();job.wait()
print('CENTER PASS',mi,idx)
