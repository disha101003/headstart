"""Load native drafters and capture sequential and packed peer-GPU draft graphs."""
import torch
from dflash.model import DFlashDraftModel


def load_native(pair,cfg):
    if pair in ('4b-dflash','4b-dflash-b16'):
        return DFlashDraftModel.from_pretrained(cfg['native'],dtype=torch.bfloat16,
            attn_implementation='sdpa').eval().to('cuda:0')
    from headstart.models.drafters.generalized_drafter import load_native as load_drafter
    kind='dspark' if pair.endswith('dspark') else 'deepspec_dflash'
    return load_drafter(kind,cfg['native'],'cuda:0')

def propose(model,embed,head,block,pos,context,cache,mask=None):
    if isinstance(model,DFlashDraftModel):
        y=model(position_ids=pos,noise_embedding=embed(block),target_hidden=context,
                past_key_values=cache,use_cache=True,attention_mask=mask)
        q=model.compute_logits(y[:,1:],head)
        return q.argmax(-1),q
    y=model._forward_backbone(position_ids=pos,noise_embedding=model.embed_tokens(block),
        target_hidden_states=context,past_key_values=cache,use_cache=True,attention_mask=mask,is_causal=False)
    return model.sample_draft_tokens(model.compute_logits(y),first_prev_token_ids=block[:,0],
                                     hidden_states=y,temperature=0.)


class _CommittedKV:
    def __init__(self,banks,prior):
        self.banks=banks
        self.prior=prior

    def update(self,key,value,layer_idx,*args,**kwargs):
        stop=self.prior+key.size(2)
        k,v=self.banks[layer_idx]
        k[:,:,self.prior:stop].copy_(key)
        v[:,:,self.prior:stop].copy_(value)
        # Stock attention sees exactly the committed prefix, fresh context and
        # current draft block. The next call overwrites provisional block rows.
        return k[:,:,:stop],v[:,:,:stop]

class SequentialDraftGraphs:
    def __init__(self,draft,embed,head,capacity):
        self.draft,self.embed,self.head=draft,embed,head
        self.graphs={}
        self.replays=0
        self.replay_events=None
        self.banks=[]
        self.storage=None
        for layer in draft.layers:
            att=layer.self_attn
            weight=att.k_proj.weight
            shape=(1,weight.size(0)//att.head_dim,capacity,att.head_dim)
            if self.storage is None:
                self.storage=weight.new_empty((2*len(draft.layers),*shape))
            assert self.storage.shape[1:]==shape
            j=2*len(self.banks)
            self.banks.append((self.storage[j],self.storage[j+1]))

    def run(self,fresh,start,anchor,allow_capture):
        n=fresh.size(1)
        prior=start-n
        key=(prior,n)
        if key not in self.graphs:
            if not allow_capture:
                raise RuntimeError(f'Unexpected timed graph capture for {key}')
            ctx=fresh.clone()
            block=anchor.new_full((1,self.draft.block_size),self.draft.mask_token_id)
            block[:,0]=anchor
            positions=torch.arange(prior,start+self.draft.block_size,device=anchor.device)[None]
            cache=_CommittedKV(self.banks,prior)
            def forward():
                tokens,q=propose(self.draft,self.embed,self.head,block,positions,ctx,cache)
                return torch.cat((block[:,:1],tokens),dim=1),q
            capture=torch.cuda.Stream(device=anchor.device)
            capture.wait_stream(torch.cuda.current_stream(anchor.device))
            with torch.cuda.stream(capture):
                forward()
            capture.synchronize()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=capture):
                tokens,logits=forward()
            self.graphs[key]=(ctx,block,positions,graph,tokens,logits)
        ctx,block,_,graph,tokens,logits=self.graphs[key]
        ctx.copy_(fresh)
        block[:,0].copy_(anchor)
        if self.replay_events is None:
            graph.replay()
        else:
            begin=torch.cuda.Event(enable_timing=True)
            end=torch.cuda.Event(enable_timing=True)
            begin.record(torch.cuda.current_stream(anchor.device))
            graph.replay()
            end.record(torch.cuda.current_stream(anchor.device))
            self.replay_events.append((begin,end))
        self.last_logits=logits
        self.replays+=1
        return tokens


class FixedCache:
    def __init__(self, banks, positions):
        self.banks = banks
        self.positions = positions

    def update(self, keys, values, layer_idx, *args, **kwargs):
        bank_k, bank_v = self.banks[layer_idx]
        bank_k.index_copy_(2, self.positions, keys)
        bank_v.index_copy_(2, self.positions, values)
        return bank_k, bank_v


class FixedDraftGraphs(SequentialDraftGraphs):
    def __init__(self, draft, embed, head, capacity):
        super().__init__(draft, embed, head, capacity)
        self.storage.zero_()
        self.slots = torch.arange(capacity, device=self.storage.device)

    def run(self, fresh, start, anchor, allow_capture):
        n = fresh.size(1)
        width = self.draft.block_size
        if not n <= start <= self.slots.numel() - width:
            raise ValueError(f'Invalid draft position {start=} {n=}')
        if n not in self.graphs:
            if not allow_capture:
                raise RuntimeError(f'Unexpected timed capture for {n} context rows')
            ctx = fresh.clone()
            block = anchor.new_full((1, width), self.draft.mask_token_id)
            block[:, 0].copy_(anchor)
            length = anchor.new_full((), start)
            offsets = torch.arange(-n, width, device=anchor.device)

            def forward():
                positions = length + offsets
                mask = (self.slots < length + width)[None,None,None,:].expand(1,1,width,-1)
                tokens, q = propose(self.draft,self.embed,self.head,block,positions[None],
                                    ctx,FixedCache(self.banks,positions),mask)
                return torch.cat((block[:, :1], tokens), 1), q

            stream = torch.cuda.Stream(device=anchor.device)
            stream.wait_stream(torch.cuda.current_stream(anchor.device))
            with torch.cuda.stream(stream):
                forward()
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                tokens, q = forward()
            self.graphs[n] = ctx, block, length, offsets, graph, tokens, q
        ctx,block,length,_,graph,tokens,self.last_logits = self.graphs[n]
        ctx.copy_(fresh)
        block[:,0].copy_(anchor)
        length.fill_(start)
        if self.replay_events is None:
            graph.replay()
        else:
            begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            graph.replay()
            end.record()
            self.replay_events.append((begin,end))
        self.replays += 1
        return tokens


def capture_inputs(embed, block, advances, length, capacity, fresh_rows, stream, draft=None):
    branches,width=block.shape
    device=block.device
    offsets=torch.arange(width,device=device)
    context_slots=torch.arange(fresh_rows,device=device)
    committed_slots=torch.arange(capacity,device=device)
    rows=torch.arange(branches,device=device).repeat_interleave(width)
    same_branch=rows[:,None]==rows[None,:]

    def prepare():
        block_pos=length+advances[:,None]+offsets
        positions=torch.cat((length+context_slots,block_pos.flatten()))[None]
        committed=(committed_slots<length)[None].expand(branches*width,-1)
        visible=context_slots[None]<advances[rows,None]
        mask=torch.cat((committed,visible,same_branch),1)[None,None]
        noise=embed(block.reshape(1,-1))
        if draft is None:
            return noise,positions,mask
        layer=draft.layers[0]
        assert getattr(layer, 'attention_conv', None) is None
        normalized=layer.input_layernorm(noise)
        att=layer.self_attn
        projections=(normalized,att.q_proj(normalized),att.k_proj(normalized),att.v_proj(normalized))
        cos,sin=draft.rotary_emb(noise,positions)
        return noise,positions,mask,*projections,cos,sin

    prepare()
    stream.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        outputs=prepare()
    # Tensors created before capture must live as long as the captured graph.
    constants=(offsets,context_slots,committed_slots,rows,same_branch)
    return graph,outputs,constants

def use_prepared_layer(draft, outputs, layer_index=0):
    """Substitute captured stock outputs only while recording the consumer graph."""
    from contextlib import ExitStack
    from unittest.mock import patch
    _,_,_,norm,q,k,v,cos,sin=outputs
    layer=draft.layers[layer_index]
    att=layer.self_attn
    stack=ExitStack()
    stack.enter_context(patch.object(draft.rotary_emb,'forward',lambda *args:(cos,sin)))
    stack.enter_context(patch.object(layer.input_layernorm,'forward',lambda x:norm))
    stack.enter_context(patch.object(att.q_proj,'forward',lambda x:q))
    def noise_projection(original, prepared):
        def project(x):
            return prepared if x is norm else original(x)
        return project
    for proj,value in ((att.k_proj,k),(att.v_proj,v)):
        stack.enter_context(patch.object(proj,'forward',noise_projection(proj.forward,value)))
    return stack


class BranchKVBuffer:
    """Expose committed rows to stock attention, replacing only the temporary block tail."""
    def __init__(self, layers, capacity):
        self.layers = layers
        self.capacity = capacity

    def update(self, key, value, layer_index, *args, **kwargs):
        keys, values = self.layers[layer_index]
        keys[:, :, self.capacity:].copy_(key)
        values[:, :, self.capacity:].copy_(value)
        return keys, values
