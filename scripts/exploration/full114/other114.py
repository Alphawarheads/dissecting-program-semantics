from common114 import *
from attr43 import attach,torch
from sites9b import kind,allowed
import gc,os
mi=int(sys.argv[2]) if len(sys.argv)>2 else idx+1
work=ROOT/str(mi);cache=work/'cache';units=work/'units'
units.mkdir(exist_ok=True,parents=True)
guard()
score,encode,normal,compact,model,hl,nm,nh=attach(mi,False)
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(manifest(mi)['snapshot_path'],local_files_only=True)
torch.set_num_threads(1)
net=model.model;N=model.config.num_attention_heads
mu=torch.load(folder(mi)/'means.pt',map_location='cuda',weights_only=True)
hm=torch.load(src(mi)/'calibration.pt',map_location='cpu',weights_only=True)['means']
mh=torch.stack([hm[str(l)+'.heads'].reshape(-1) for l in hl]).cuda()
dims=dict(mlp=mu.numel(),head=N*len(hl))
assert nm==math.ceil(.01*dims['mlp']) and nh==math.ceil(.2*dims['head'])
ban=set(tok.all_special_ids)
eos=model.generation_config.eos_token_id
ban.update(eos if isinstance(eos,list) else [eos])
def tensor(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
def switch(short):
 for b,fn in zip(net.layers,normal if short else compact):b.forward=fn
def extract(k,b,lp,sm=False):
 dst=units/f'{k}.npz'
 if dst.exists() and not sm:return
 p=encode(T[k]['prompt']);v=[];u=[];seen={};errs=[]
 for j,(s,y,c,n) in enumerate(b[:25]):
  assert n==len(p) and s==42000000+100*k+j
  if len(y)<2:v.append(np.full(nm,-1));u.append(np.full(nh,-1));continue
  key=tuple(y)
  if key not in seen:
   switch(len(p)+len(y)<=290)
   x,f,h=score(p,y,True)
   assert np.isfinite(x).all() and np.isfinite(h).all() and np.isfinite(f)
   if lp[j] is not None:errs.append(abs(lp[j]-f))
   seen[key]=(np.argsort(-abs(x),kind='stable')[:nm],np.argsort(-abs(h.ravel()),kind='stable')[:nh])
  a,d=seen[key];v.append(a);u.append(d)
  if sm and errs:break
 switch(True)
 if sm:
  assert errs and max(errs)<.003,(mi,k,errs)
  print('pilot attribution',mi,k,nm,nh,max(errs))
 else:
  assert len(v)==25
  with dst.with_suffix('.tmp').open('wb') as fp:np.savez_compressed(fp,mlp=np.array(v,dtype='i'),head=np.array(u,dtype='i'),errors=errs)
  dst.with_suffix('.tmp').replace(dst)
  print('units',k,len(seen),max(errs,default=0))
def clean(ids):
 with torch.no_grad():return model(tensor([ids]),use_cache=False,logits_to_keep=1).logits[0,-1].float()
def features(ids,bank,check):
 z={};hooks=[]
 def grab(key):
  def h(m,a):z[key]=a[0]
  return h
 switch(len(ids)<340)
 for l,b in enumerate(net.layers):
  m=b.shared_mlp.output_linear if hasattr(b,'shared_mlp') else b.mlp.down_proj if hasattr(b,'mlp') else b.feed_forward.w2
  hooks.append(m.register_forward_pre_hook(grab(('mlp',l))))
  if l in hl:
   a=b.self_attn
   hooks.append((a.o_proj if hasattr(a,'o_proj') else a.out_proj).register_forward_pre_hook(grab(('head',l))))
 try:
  x=model.get_input_embeddings()(tensor([ids])).detach().requires_grad_(True)
  w=model(inputs_embeds=x,use_cache=False,logits_to_keep=1).logits[0,-1].float()
 finally:
  for h in hooks:h.remove()
  switch(True)
 assert len(z)==len(net.layers)+len(hl)
 top=w.detach().topk(5);lp=w.log_softmax(-1)
 if check:assert (clean(ids)-w.detach()).abs().max()<.005
 vals=[]
 for i,t in enumerate(top.indices):
  g=torch.autograd.grad(lp[t],list(z.values()),retain_graph=i<4)
  d=dict(zip(z,g));out=[]
  for typ,m,num,ls in [('mlp',mu,nm,range(len(net.layers))),('head',mh,nh,hl)]:
   grad=torch.stack([d[typ,l][0,-1] for l in ls])
   act=torch.stack([z[typ,l][0,-1].detach() for l in ls])
   c=(act-m)*grad
   if typ=='head':c=c.reshape(len(hl),N,-1).sum(-1)
   sites=c.flatten().abs().topk(num)
   assert sites.values.isfinite().all() and float(sites.values[0])>0
   out.append(bank[typ][:,sites.indices].mean(-1))
  vals.append(torch.stack(out))
 f=torch.stack(vals).cpu().numpy().astype(float)
 assert f.shape==(5,2,2) and np.isfinite(f).all()
 return top.indices.tolist(),top.values.tolist(),f
@torch.no_grad()
def locate(k,p,y,i):
 n=min(384,len(y))
 if n<10:return
 # use actual LM logits, including model-specific scaling
 hidden=net(tensor([p+y[:n-1]]),use_cache=False).last_hidden_state[0,len(p)-1:]
 valid=allowed(i,k)
 for off in range(8,n,32):
  ts=model.lm_head(hidden[off:off+32]).float().topk(5,dim=-1).indices.tolist()
  for j,ids in enumerate(ts,off):
   if ban.intersection(ids) or not tok.decode([ids[0]]).strip():continue
   prefix=tok.decode(y[:j],skip_special_tokens=True)
   if mi==7:prefix=prefix.lstrip().removeprefix('<answer>').lstrip()
   cat=kind(prefix,T[k]['language'],T[k]['entry_point'],[tok.decode([t]) for t in ids])
   if cat in valid:return j,ids,cat
def initcache(n):
 if mi==5:
  from transformers.models.granitemoehybrid.modeling_granitemoehybrid import HybridMambaAttentionDynamicCache
  kv=HybridMambaAttentionDynamicCache(model.config,n,model.dtype,device=model.device)
  if kv.get_seq_length()!=0:
   for l in kv.transformer_layers:
    kv.key_cache[l]=torch.empty((n,0,0,0),device=model.device,dtype=model.dtype)
    kv.value_cache[l]=torch.empty_like(kv.key_cache[l])
  assert kv.get_seq_length()==0
  return kv
 return None


@torch.inference_mode()
def generate(rows,check):
 W=max(len(p)+len(y) for p,y,s in rows)
 n=len(rows);pad=tok.pad_token_id or tok.eos_token_id
 xs=[p+y for p,y,s in rows]
 inputs=tensor([[pad]*(W-len(x))+x for x in xs])
 mask=tensor([[0]*(W-len(x))+[1]*len(x) for x in xs])
 gens=[torch.Generator(device='cuda').manual_seed(s+7770000) for p,y,s in rows]
 ys=[list(y) for p,y,s in rows];past=initcache(n)
 done=[len(y)>=512 or (len(y)>0 and y[-1] in ban) for y in ys]
 for step in range(512):
  if all(done):break
  pos=(mask.cumsum(1)-1).clamp_min(0)[:,-inputs.shape[1]:].contiguous()
  out=model(inputs,attention_mask=mask,position_ids=pos,use_cache=True,past_key_values=past,logits_to_keep=1)
  past=out.past_key_values;assert past is not None;w=out.logits[:,-1].float()
  if check and step in (0,1):
   for j,(p,y,s) in enumerate(rows):
    if not done[j]:
     err=float((w[j]-clean(p+ys[j])).abs().max())
     assert err<.01,(mi,step,err)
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

@torch.inference_mode()
def equal_start(rows,check):
 n=len(rows);starts=[len(p)+len(y) for p,y,s in rows]
 full=[p+y for p,y,s in rows];t=min(starts)
 inputs=tensor([x[:t] for x in full])
 ys=[y.copy() for p,y,s in rows]
 done=[len(y)>=512 or y[-1] in ban for y in ys]
 gens=[torch.Generator(device='cuda').manual_seed(s+7770000) for p,y,s in rows]
 past=initcache(n);worst=0.
 while not all(done):
  out=model(inputs,past_key_values=past,use_cache=True,logits_to_keep=1)
  past=out.past_key_values;assert past is not None
  w=out.logits[:,-1].float()
  if check:
   for j,(p,y,s) in enumerate(rows):
    if not done[j] and t-starts[j] in (0,1):
     err=(w[j]-clean(p+ys[j])).abs().max().item()
     worst=max(err,worst)
     assert err<.01,(mi,j,t,err)
  vals,ii=torch.sort(w/.7,descending=True)
  pr=vals.softmax(-1);pr.masked_fill_(pr.cumsum(-1)-pr>.9,0)
  ix=torch.stack([torch.multinomial(r,1,generator=g) if t>=starts[j] and not done[j] else ii.new_zeros(1) for j,(r,g) in enumerate(zip(pr,gens))])
  tokens=ii.gather(1,ix).flatten().tolist()
  for j in range(n):
   if t<starts[j]:tokens[j]=full[j][t]
   elif not done[j]:
    ys[j].append(tokens[j]);done[j]=len(ys[j])>=512 or tokens[j] in ban
  inputs=tensor(tokens).view(n,1);t+=1
  del out
 if check:print('unpadded cache max error',worst)
 return ys
if mi in (3,5,6):generate=equal_start
