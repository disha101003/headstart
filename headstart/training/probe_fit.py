"""Fit routing probes at the selected verifier taps and score native trajectories."""
from collections import Counter
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F

from headstart.eval.probe_trajectories import cycle_batch, generate
from headstart.eval.campaign import read as read
from headstart.checkpoint_io import write as save, file_sha256 as sha
from headstart.models.routing_probe import probability_scores, probe_fingerprint
from headstart.models.routing_probe import PROBE_KEYS
from headstart.training.routing_loss import labels, ranking_loss
from headstart.training.common import configure_stable_numerics as configure_stable_numerics

PLAN = dict(seed=731, budgets=[4, 8, 12], train_cap=128, steps=1000)
BUDGETS = PLAN['budgets']


def prompts(path):
    with path.open() as stream:
        return list(map(json.loads, stream))


class LayerProbe(nn.Module):
    def __init__(self, embedding, base, head, margin):
        super().__init__()
        self.register_buffer('embedding', embedding.detach(), persistent=False)
        self.base = nn.ParameterDict({k.replace('.', '_'): nn.Parameter(base[k].detach().float().clone()) for k in PROBE_KEYS})
        self.head = nn.ParameterDict({k: nn.Parameter(head[k].detach().float().clone())
                                      for k in ('w', 'alpha', 'gap_weight', 'position_weight') if k in head})
        self.margin = margin

    def forward(self, batch, layer):
        h = batch['h'][:,layer]
        b = self.base
        dtype = self.embedding.dtype
        down = F.linear(h.to(dtype), b['probe_down_weight'].to(dtype))
        up = F.linear(down, b['probe_up_weight'].to(dtype))
        keys = F.embedding(batch['tokens'], self.embedding)
        scores = (up.unsqueeze(-2) * keys).float().sum(-1) / h.size(-1)**0.5 + b['probe_bias'].to(dtype)
        alt = scores[...,1:]
        margin = scores[...,0] - alt[...,:self.margin].amax(-1)
        accept = (b['fuse_w1'].to(dtype).float() * margin + batch['confidence'].float() @
                  b['fuse_w2'].to(dtype).float() + b['fuse_b'].to(dtype).float())
        return probability_scores(h, accept, alt, batch['logp'], **self.head)


def counts(accept, scores, batch):
    # Match the published stable probability-space ranking, including ties.
    prob = accept.sigmoid()
    reach = F.pad(prob.cumprod(1)[:,:-1], (1,0), value=1.)
    mass = ((reach * (1-prob)).unsqueeze(-1) * scores.softmax(-1)).flatten(1)
    order = mass.argsort(dim=1,descending=True,stable=True)[:,:max(BUDGETS)]
    positions = order // scores.shape[-1]
    candidates = batch['tokens'][...,1:]
    tokens = candidates.flatten(1).gather(1,order)
    eligible, pool = labels(batch['accepted'],candidates,batch['correction'])[2:4]
    pos = positions == batch['accepted'][:,None]
    joint = pos & (tokens == batch['correction'][:,None])
    values = [eligible.sum(),pool.sum()]
    keys = ['rejections','in_pool']
    for k in BUDGETS:
        keys.extend([f'position{k}',f'joint{k}'])
        values.extend([pos[:,:k].any(1).sum(),joint[:,:k].any(1).sum()])
    return Counter(dict(zip(keys,torch.stack(values).tolist())))


@torch.inference_mode()
def trace(prompt, spec, loaded, cap, parity=False):
    target, stops, native, kind = loaded
    device = target.device
    ids = torch.tensor([prompt['input_ids']],device=device)
    cycles = []
    def capture(block, logits, hidden, accepted, correction):
        layers = spec['layers']
        batch = cycle_batch(block,logits,hidden,accepted,correction,layers[0])
        batch['h'] = torch.stack([hidden[t][:,:-1] for t in layers],dim=1)
        batch['logp'] = logits.float().log_softmax(-1).gather(-1,batch['tokens'][...,1:])
        cycles.append(batch)
    output = generate(native,kind,target,ids,cap,stops,spec['block_size'],capture)
    if parity and not torch.equal(output,generate(native,kind,target,ids,cap,stops,spec['block_size'])):
        raise AssertionError('Tracing changed native output')
    batch = {k:torch.cat([c[k] for c in cycles]) for k in cycles[0]} if cycles else {}
    return batch, hashlib.sha256(output.cpu().numpy().tobytes()).hexdigest()


def subset(data,idx,device,layer):
    return {k:(v[idx,layer:layer+1] if k=='h' else v[idx]).to(device) for k,v in data.items()}


def fit(root, spec, rows, loaded, base, head, selector_fit=None):
    domain_ids={}
    data = {}
    for split, selected in rows.items():
        chunks = []
        domains=[]
        for i,p in enumerate(selected):
            b,_ = trace(p,spec,loaded,PLAN['train_cap'],parity=i==0)
            if b:
                chunks.append({k:v.cpu() for k,v in b.items()})
                if selector_fit:
                    domain=('codealpaca','nemotron-math','nemotron-chat').index(p['source'])
                    domains.append(torch.full((len(b['accepted']),),domain,dtype=torch.long))
            if i%100==0:
                print(spec['name'],split,i,len(selected),flush=True)
        data[split] = {k:torch.cat([b[k] for b in chunks]) for k in chunks[0]}
        if selector_fit:domain_ids[split]=torch.cat(domains)
        del chunks
    embed = loaded[0].get_input_embeddings().weight
    train,dev = data['train'],data['development']
    for col,tap in enumerate(spec['layers']):
        out = root / f'H{tap}.pt'
        model = LayerProbe(embed,base,head,spec['margin_count']).to(embed.device)
        rng = torch.Generator().manual_seed(PLAN['seed'])
        optim = torch.optim.AdamW([{'params':model.base.parameters(),'lr':spec['lr']},
            {'params':[model.head['w']],'lr':1e-4},
            {'params':[v for k,v in model.head.items() if k!='w'],'lr':.015}],weight_decay=.01)
        best = None
        for step in range(PLAN['steps']+1):
            if step:
                idx = torch.randint(len(train['h']),(32,),generator=rng)
                b = subset(train,idx,embed.device,col)
                accept,scores = model(b,0)
                loss = ranking_loss(accept,scores,b['accepted'],b['tokens'][...,1:],b['correction'],8)
                if not torch.isfinite(loss): raise ValueError('Nonfinite fit loss')
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optim.step()
            if step%50==0:
                total = Counter()
                with torch.no_grad():
                    for idx in torch.arange(len(dev['h'])).split(32):
                        b = subset(dev,idx,embed.device,col)
                        total.update(counts(*model(b,0),b))
                score = (total['joint8'],total['joint4']+total['joint12'])
                if best is None or score>best:
                    best = score
                    trained = {k:model.base[k.replace('.','_')].detach().cpu().bfloat16() for k in PROBE_KEYS}
                    state = {k:v.detach().cpu() for k,v in model.head.items()}
                    state.update(tap=tap,margin_count=model.margin,positions=spec['block_size']-1,
                                 selected=spec['head']['selected'],probe_fingerprint=probe_fingerprint(trained))
                    tmp = out.with_suffix('.tmp')
                    torch.save(dict(base=trained,head=state,step=step,development=dict(total)),tmp)
                    tmp.replace(out)
        print(spec['name'],tap,'complete',best,flush=True)
    if selector_fit:
        assert len(spec['layers'])==1
        selector_fit(root,spec,data,base,head,embed,domain_ids)
    save(root/'fits.json',{str(t):sha(root/f'H{t}.pt') for t in spec['layers']})
