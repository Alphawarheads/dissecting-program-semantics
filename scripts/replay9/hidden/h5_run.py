import os,sys,json
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;R=D.parents[1]
M=['qwen25-coder-05b', 'qwen25-general-05b', 'qwen3-06b', 'lfm2-700m', 'gemma3-270m', 'granite-4.0-350m', 'lfm2-350m', 'Hunyuan-0.5B-Instruct', 'ERNIE-4.5-0.3B-PT']
import gzip
def home(m):
 return R/('extension_350_v1' if m in M[5:7] else 'trio17') if m in M[5:] else R
def readpred(p):
 return p.open() if p.exists() else gzip.open(str(p)+'.gz','rt')

L=['python','cpp','java','haskell','javascript','go','rust']
T={z['cell']:z for z in map(json.loads,open(R/'data/full_repeat/tasks.jsonl'))}
def run(i,sm):
 import torch
 from transformers import AutoTokenizer,AutoModelForCausalLM
 torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
 mi=5+i%4;m=M[mi];o=D/m;o.mkdir(exist_ok=True)
 p=home(m)/'results'/('full_repeat' if mi==0 else 'cross_model_repeat_v1/'+m)
 manifest=json.load(open(home(m)/('model_manifest.json' if mi==2 else 'models/'+m+'.json')))
 path=manifest['snapshot_path']
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').eval().to('cuda')
 net=model.model
 print(m,manifest['revision'],len(net.layers),torch.cuda.get_device_name(),flush=True)
 eos=model.generation_config.eos_token_id
 stop=set(eos if isinstance(eos,list) else [eos]);stop.add(tok.eos_token_id)
 hs=[];outputs=[]
 def take(module,args,out):
  x=out[0] if isinstance(out,tuple) else out
  outputs.append(((x[:,start:]*mask).sum(1)/denom))
 for layer in net.layers:hs.append(layer.register_forward_hook(take))
 @torch.inference_mode()
 def forward(prom,seq):
  nonlocal start,mask,denom
  start=len(prom);width=max(map(len,seq))
  ids=torch.tensor([prom+s+[tok.eos_token_id]*(width-len(s)) for s in seq],device='cuda')
  denom=torch.tensor([[len(s)] for s in seq],device='cuda')
  mask=(torch.arange(width,device='cuda')[None,:]<denom).unsqueeze(-1)
  outputs.clear();net(input_ids=ids,use_cache=False,output_hidden_states=False)
  assert len(outputs)==len(net.layers)
  z=torch.stack(outputs,1).cpu().numpy()
  assert np.isfinite(z).all()
  return z
 start=mask=denom=None
 pairs=json.load(open(o/'pairs.json')) if not sm else {}
 for sh in ([0] if sm else range(i//4,128,32)):
  f=f'{sh:03d}';base=p/'predictions'
  assert json.load(open(base/(f+'.meta.json')))['model']['revision']==manifest['revision']
  scores={z['sample_id']:z['correct'] for z in map(json.loads,open(p/'scores_wrapped_v2'/(f+'.jsonl')))}
  groups={k:{} for k in T if k%128==sh}
  for line in readpred(base/(f+'.jsonl')):
   z=json.loads(line);k=z['cell'];r=T[k];sid=z['sample_id']
   assert z['problem_id']==r['problem_id'] and sid==str(k)+':'+str(z['repeat']) and sid in scores
   a=z['answer_token_ids'][:]
   while a and a[-1] in stop:a.pop()
   groups[k][sid]=(a,z['input_tokens'])
  for k,g in groups.items():
   dest=o/f'{k}.npz'
   if dest.exists() and not sm:continue
   assert len(g)==100 and all(s in scores for s in g)
   prom=tok.apply_chat_template([dict(role='user',content=T[k]['prompt'])],tokenize=True,add_generation_prompt=True,**({'enable_thinking':False} if mi else {}))
   assert all(t==len(prom) for a,t in g.values()),(len(prom),next(iter(g.values()))[1])
   ids=sorted([s for s in g if g[s][0]],key=lambda s:len(g[s][0]))
   if sm:
    seq=[g[s][0] for s in [ids[0],ids[len(ids)//2],ids[-1]]]
    z=forward(prom,seq)
    ref=forward(prom,seq[:1])[0]
    err=np.linalg.norm(z[0]-ref)/max(np.linalg.norm(ref),1e-9)
    print('check',z.shape,err,flush=True);assert err<.002
    (o/'PASS').write_text(str(err));return
   assert (o/'PASS').exists()
   arr={}
   for j in range(0,len(ids),6):
    b=ids[j:j+6];seq=[g[s][0] for s in b]
    try:x=forward(prom,seq)
    except torch.cuda.OutOfMemoryError:
     outputs.clear();torch.cuda.empty_cache();x=np.concatenate([forward(prom,[s]) for s in seq])
    arr.update(zip(b,x))
   matched=[(a,b) for a,b in pairs.get(str(k),[]) if a in arr and b in arr]
   assert all(scores[a] and not scores[b] for a,b in matched)
   sets=[[s for s in ids if scores[s]==t] for t in (True,False)]+[[ab[t] for ab in matched] for t in (0,1)]
   means=np.zeros((4,len(net.layers),model.config.hidden_size),dtype=np.float32)
   for j,ss in enumerate(sets):
    if ss:means[j]=np.mean([arr[s] for s in ss],0)
   with dest.with_suffix('.tmp').open('wb') as fp:np.savez(fp,x=means,n=list(map(len,sets)),members=json.dumps(sets),revision=manifest['revision'])
   dest.with_suffix('.tmp').replace(dest);print('saved',k,list(map(len,sets)),flush=True)
if __name__=='__main__':run(int(os.environ['SLURM_ARRAY_TASK_ID']),sys.argv[1]=='smoke')

