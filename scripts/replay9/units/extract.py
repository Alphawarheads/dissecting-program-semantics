from unit import *
rank=int(os.environ['SLURM_ARRAY_TASK_ID'])
i=5+rank%4
o=D/M[i]
assert (o/'PASS').exists()
keys=sorted(int(f.stem) for f in o.glob('*.json'))
assert len(keys)==json.load(open(o/'ready'))['cells']
keys=sorted(keys,key=lambda k:-len(json.load(open(o/f'{k}.json'))['pairs']))[rank//4::12]
fn=attach(i,False)
for k in keys:
 if not (o/f'{k}.npz').exists():fn(k)
print('complete',M[i],len(keys))
