from vec18 import *
from config8 import *
from prep import src
from s6fast.gate6 import gate
import re,math,time,functools
torch.set_num_threads(1)
model,tok=loadnet(0);net=model.model
print('GPU',torch.cuda.get_device_name(),flush=True)
def tensor(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
ban=set(tok.all_special_ids)
eos=model.generation_config.eos_token_id
ban.update(eos if isinstance(eos,list) else [eos])
def clean(ids):return model(tensor([ids]),use_cache=False,logits_to_keep=1).logits[0,-1].float()
mu=torch.load(R/'units5_v1'/M[0]/'means.pt',map_location='cuda',weights_only=True)
hm=torch.load(src(0)/'calibration.pt',map_location='cpu',weights_only=True)['means']
mh=torch.stack([hm[str(i)+'.heads'].reshape(-1) for i in range(24)]).cuda()
assert mu.shape==(24,4864) and mh.shape==(24,896)
@functools.lru_cache(None)
def semantic(t):
 s=tok.decode([t]).strip()
 return bool(s and not s.startswith(('//','#','--','/*')) and re.search(r'[a-zA-Z0-9_+*/%<>=!&|^-]',s))
@torch.no_grad()
def find(k,p,y):
 # A causal replay: only history y[:j] enters the comparison at j.
 n=min(384,len(y))
 if n<10:return
 h=net(tensor([p+y[:n-1]]),use_cache=False).last_hidden_state[0,len(p)-1:]
 for off in range(8,n,32):
  w=model.lm_head(h[off:off+32]).float().topk(5,dim=-1)
  for j,(vs,ts) in enumerate(zip(w.values.tolist(),w.indices.tolist()),off):
   if vs[0]-vs[1]>1.8 or ban.intersection(ts) or not all(semantic(t) for t in ts[:2]):continue
   if gate(tok.decode(y[:j],skip_special_tokens=True),T[k]['language'],T[k]['entry_point']):
    return j,ts,vs
def features(ids,bank,check):
 # Candidate-specific log probability gradient at the final, causally available site.
 with torch.no_grad():
  kv=net(tensor([ids[:-1]]),use_cache=True).past_key_values
 z={};hooks=[]
 def grab(key):
  def h(m,a):z[key]=a[0]
  return h
 for l,b in enumerate(net.layers):
  for typ,mod in [('mlp',b.mlp.down_proj),('head',b.self_attn.o_proj)]:
   hooks.append(mod.register_forward_pre_hook(grab((typ,l))))
 try:
  x=model.get_input_embeddings()(tensor([[ids[-1]]])).detach().requires_grad_(True)
  w=model(inputs_embeds=x,past_key_values=kv,use_cache=True,logits_to_keep=1).logits[0,-1].float()
 finally:
  for h in hooks:h.remove()
 assert len(z)==48
 top=w.detach().topk(5);lp=w.log_softmax(-1)
 if check:
  with torch.no_grad():
   full=clean(ids)
   assert (w.detach()-full).abs().max()<.005
   assert set(full.topk(5).indices.tolist())==set(top.indices.tolist())
 vals=[]
 for i,t in enumerate(top.indices):
  g=torch.autograd.grad(lp[t],list(z.values()),retain_graph=i<4)
  d=dict(zip(z,g));out=[]
  for typ,m,num in [('mlp',mu,1168),('head',mh,68)]:
   grad=torch.stack([d[typ,l][0,-1] for l in range(24)])
   act=torch.stack([z[typ,l][0,-1].detach() for l in range(24)])
   c=(act-m)*grad
   if typ=='head':c=c.view(24,14,-1).sum(-1)
   sites=c.flatten().abs().topk(num)
   if check:assert sites.values.isfinite().all() and float(sites.values[-1])>0
   out.append(bank[typ][:,sites.indices].mean(-1))
  vals.append(torch.stack(out))
 f=torch.stack(vals).cpu().numpy().astype(float)
 assert f.shape==(5,2,2) and np.isfinite(f).all()
 return top.indices.tolist(),top.values.tolist(),f
def choose(logits,f,seed):
 # 5 candidates x (MLP,head) x (local,cross). Same random draws across arms.
 shape=(f-f.mean(0))/np.maximum(f.std(0),1e-6)
 same=shape[:,:,0].mean(1);joint=shape.mean((1,2))
 base=(np.array(logits)-max(logits))/.7
 g=np.random.default_rng(seed+80000000).gumbel(size=5)
 raw=[np.zeros(5),base,base+same,base+joint]
 return {a:int((r+g).argmax()) for a,r in zip(arms,raw)}
@torch.inference_mode()
def generate(rows,check):
 W=max(len(p)+len(y) for p,y,s in rows)
 n=len(rows);pad=tok.pad_token_id or tok.eos_token_id
 xs=[p+y for p,y,s in rows]
 inputs=tensor([[pad]*(W-len(x))+x for x in xs])
 mask=tensor([[0]*(W-len(x))+[1]*len(x) for x in xs])
 gens=[torch.Generator(device='cuda').manual_seed(s+7770000) for p,y,s in rows]
 ys=[list(y) for p,y,s in rows];past=None
 done=[len(y)>=512 or (len(y)>0 and y[-1] in ban) for y in ys]
 for step in range(512):
  if all(done):break
  pos=(mask.cumsum(1)-1).clamp_min(0)[:,-inputs.shape[1]:].contiguous()
  out=model(inputs,attention_mask=mask,position_ids=pos,use_cache=True,past_key_values=past,logits_to_keep=1)
  past=out.past_key_values;w=out.logits[:,-1].float()
  if check and step in (0,1):
   for j,(p,y,s) in enumerate(rows):
    if not done[j]:
     err=float((w[j]-clean(p+ys[j])).abs().max())
     assert err<.005,err
  vals,ii=torch.sort(w/.7,descending=True)
  pr=vals.softmax(-1);pr.masked_fill_(pr.cumsum(-1)-pr>.9,0)
  inputs=ii.gather(1,torch.stack([torch.multinomial(r,1,generator=g) for r,g in zip(pr,gens)]))
  for j,t in enumerate(inputs.flatten().tolist()):
   if not done[j]:
    ys[j].append(t)
    done[j]=t in ban or len(ys[j])>=512
  mask=torch.cat([mask,torch.ones_like(inputs)],dim=1)
  del out
 return ys
