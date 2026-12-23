from core18 import *
from prep import src
import numpy as np,torch,sys,time,gc,math
from transformers import AutoModelForCausalLM,AutoTokenizer
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
device='cuda'
def attach(i,sm):
 m=M[i];o=folder(i);path=manifest(i)['snapshot_path']
 tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
 model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa').to(device).eval().requires_grad_(False)
 print(m,torch.cuda.get_device_name(),flush=True)
 def encode(p):
  return tok.apply_chat_template([dict(role='user',content=p)],tokenize=True,add_generation_prompt=True,**({'enable_thinking':False} if i else {}))
 mlp={};heads={}
 for l,b in enumerate(model.model.layers):
  mlp[l]=b.shared_mlp.output_linear if hasattr(b,"shared_mlp") else b.mlp.down_proj if hasattr(b,'mlp') else b.feed_forward.w2
  if hasattr(b,'self_attn'):
   a=b.self_attn
   heads[l]=a.o_proj if hasattr(a,'o_proj') else a.out_proj
 assert len(heads)==len([k for k in torch.load(src(i)/'calibration.pt',map_location='cpu',weights_only=True)['means'] if k.endswith('.heads')])>0
 assert len(mlp)==model.config.num_hidden_layers
 H=model.config.num_attention_heads
 widths=[z.in_features for z in mlp.values()]
 assert len(set(widths))==1
 def tp(x):return torch.tensor([x],device=device)
 if sm:
  sums={};nt=0;cases=0
  def collect(l,x):
   u=x.detach()[0,start:-1].sum(0)
   sums[l]=sums.get(l,0)+u
  hooks=[z.register_forward_pre_hook(lambda z,a,l=l:collect(l,a[0])) for l,z in mlp.items()]
  with torch.inference_mode():
   for fold in ['pilot10','pilot10_extra']:
    for row in map(json.loads,open(R/'results'/fold/'predictions.jsonl')):
     if row['task']!='T1':continue
     p=encode(row['prompt']);start=len(p);a=tok.encode(row['response'],add_special_tokens=False)+[tok.eos_token_id]
     model.model(tp(p+a),use_cache=False)
     nt+=len(a)-1;cases+=1
  for h in hooks:h.remove()
  assert cases==70 and nt>0
  mu=torch.stack([sums[l] for l in mlp]).cpu()/nt
  assert mu.isfinite().all()
  torch.save(mu,o/'means.tmp');(o/'means.tmp').replace(o/'means.pt')
 mu=torch.load(o/'means.pt',map_location=device,weights_only=True)
 hm=torch.load(src(i)/'calibration.pt',map_location='cpu',weights_only=True)['means']
 mh={l:hm[str(l)+'.heads'].to(device) for l in heads}
 def score(p,a,check=False):
  n=len(p);x=tp(p+a);sc={};hc={};hooks=[]
  def collect(l,t,head):
   saved=t.detach()[0,n:-1]
   def grad(g):
    u=(g[0,n:-1]*(saved-(mh[l] if head else mu[l]))).sum(0)
    if head:hc[l]=u.reshape(H,-1).sum(1)
    else:sc[l]=u
   t.register_hook(grad)
  if check:
   with torch.no_grad():base=model(x,use_cache=False).logits[0,n-1:-1].log_softmax(-1).gather(1,x[0,n:,None]).mean()
  for l,z in mlp.items():hooks.append(z.register_forward_pre_hook(lambda z,args,l=l:collect(l,args[0],False)))
  if check:
   for l,z in heads.items():hooks.append(z.register_forward_pre_hook(lambda z,args,l=l:collect(l,args[0],True)))
  try:
   e=model.get_input_embeddings()(x).detach().requires_grad_(True)
   pred=model(inputs_embeds=e,use_cache=False).logits[0,n-1:-1]
   f=-torch.nn.functional.cross_entropy(pred,x[0,n:]);f.backward()
   if check:assert abs(float(f.detach()-base))<2e-5
  finally:
   for h in hooks:h.remove()
  v=torch.stack([sc[l] for l in mlp]).flatten().cpu().numpy()
  assert np.isfinite(v).all() and np.any(v)
  return v,float(f.detach()),torch.stack([hc[l] for l in heads]).cpu().numpy() if check else None
 # Recompute decoder blocks on long inputs, retaining exact FP32 gradients.
 from torch.utils.checkpoint import checkpoint
 normal=[b.forward for b in model.model.layers]
 def wrap(orig):
  def call(*args,**kw):
   return checkpoint(orig,*args,use_reentrant=False,preserve_rng_state=False,**kw)
  return call
 compact=[wrap(f) for f in normal]
 return score,encode,normal,compact,model,list(heads),math.ceil(.01*sum(widths)),math.ceil(.2*H*len(heads))
