from core18 import *
import numpy as np,torch
from transformers import AutoTokenizer,AutoModelForCausalLM
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
def loadnet(i):
 path=manifest(i)['snapshot_path']
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').to('cuda').eval().requires_grad_(False)
 return model,tok
def prompt(i,k,tok):
 return tok.apply_chat_template([dict(role='user',content=T[k]['prompt'])],tokenize=True,add_generation_prompt=True,**({'enable_thinking':False} if i else {}))
@torch.inference_mode()
def build(i):
 model,tok=loadnet(i);net=model.model
 print('model',M[i],len(net.layers),torch.cuda.get_device_name())
 h=[];a=[];handles=[]
 def pool(t):
  return ((t[:,start:start+width]*mask).sum(1)/den)
 def hidden(mod,x,y):h.append(pool(y[0] if isinstance(y,tuple) else y))
 def mlp(mod,x):a.append(pool(x[0]))
 for b in net.layers:
  handles.append(b.register_forward_hook(hidden))
  down=b.shared_mlp.output_linear if hasattr(b,'shared_mlp') else b.mlp.down_proj if hasattr(b,'mlp') else b.feed_forward.w2
  handles.append(down.register_forward_pre_hook(mlp))
 def forward(seq):
  nonlocal width,mask,den
  width=max(map(len,seq));den=torch.tensor([[len(s)] for s in seq],device='cuda')
  mask=(torch.arange(width,device='cuda')[None,:]<den).unsqueeze(-1)
  h.clear();a.clear()
  net(input_ids=torch.tensor([p+s+[tok.eos_token_id]*(width-len(s)) for s in seq],device='cuda'),use_cache=False)
  assert len(h)==len(a)==len(net.layers)
  return [torch.stack(u,1) for u in [h,a]]
 width=den=mask=None
 sums={};count={};n=0
 for k in cells(i,train):
  d=read(folder(i)/f'{k}.json');l=T[k]['language'];p=prompt(i,k,tok);start=len(p)
  ids=[sid for pair in d['pairs'] for sid in pair]
  assert all(d['rows'][sid][0]==start for sid in ids)
  seq=[d['rows'][sid][1][:-1][:32] for sid in ids]
  assert min(map(len,seq))>0
  if not n:
   base=forward(seq[:2])
   for j in range(2):
    for b,c in zip(base,forward([seq[j]])):
     assert float((b[j]-c[0]).norm()/c[0].norm())<.001
   print('prefix replay PASS')
  z=[]
  for j in range(0,len(ids),4):
   y=forward(seq[j:j+4]);z.append([u[::2].sum(0)-u[1::2].sum(0) for u in y])
  for j,name in enumerate(['res','mlp']):
   v=torch.stack([r[j] for r in z]).sum(0)/len(d['pairs'])
   assert v.isfinite().all()
   key=name+'_'+l;sums[key]=sums.get(key,0)+v;count[key]=count.get(key,0)+1
  n+=1
  if n%30==0:print(n)
 avg={k:v/count[k] for k,v in sums.items()}
 for name in ['res','mlp']:
  avg[name]=torch.stack([avg[name+'_'+l] for l in L if name+'_'+l in avg]).mean(0)
 o=P(M[i]);write(o/'counts.json',count)
 np.savez(o/'vectors.npz',**{k:v.cpu().numpy() for k,v in avg.items()})
 print('DONE',n,count)
if __name__=='__main__':build(idx)
