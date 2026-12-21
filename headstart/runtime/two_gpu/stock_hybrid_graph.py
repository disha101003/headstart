"""Transfer verifier taps and capture draft layers using staggered context."""
from cuda.bindings import runtime
from contextlib import ExitStack
from unittest.mock import patch
import torch
from transformers.integrations.sdpa_attention import repeat_kv
from headstart.checkpoint_io import verify_checksum
import json
import os
from torch.nn import functional as F


def copy_on(stream, dst, src):
    assert src.is_contiguous() and dst.is_contiguous()
    assert src.shape == dst.shape and src.dtype == dst.dtype
    status, = runtime.cudaMemcpyAsync(dst.data_ptr(), src.data_ptr(), src.nbytes,
                                      runtime.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                                      stream.cuda_stream)
    if int(status):
        raise RuntimeError(f"Graph device copy failed: {status}")


def copy_tap_rows(stream, dst, src):
    """Copy one GPU 0 tap into the last slice of each GPU 1 context row."""
    assert src.ndim == 3 and src.shape[0] == 1 and src.shape == dst.shape
    assert src.dtype == dst.dtype and src.stride(-1) == dst.stride(-1) == 1
    size = src.element_size()
    status, = runtime.cudaMemcpy2DAsync(dst.data_ptr(), dst.stride(1) * size,
                                        src.data_ptr(), src.stride(1) * size,
                                        src.size(2) * size, src.size(1),
                                        runtime.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                                        stream.cuda_stream)
    if int(status):
        raise RuntimeError(f"Strided peer context transfer failed: {status}")


class TailKV:
    def __init__(self,native,draft,all_layers=False):
        self.native = native
        self.groups = {i: draft.layers[i].self_attn.num_key_value_groups for i in (range(5) if all_layers else (3,4))}
        assert all(g > 1 for g in self.groups.values())
        self.banks = {}
        for i,g in self.groups.items():
            self.banks[i] = tuple(repeat_kv(t, g).contiguous() for t in native.layers[i])

    def head_layout(self, draft):
        stack = ExitStack()
        for i in self.groups:
            stack.enter_context(patch.object(draft.layers[i].self_attn, 'num_key_value_groups', 1))
        return stack

    def commit(self, changes, start, stop):
        for i,g in self.groups.items():
            for src,dst in zip(changes[i],self.banks[i]):
                dst[:,:,start:stop].copy_(repeat_kv(src, g))

    def update(self, key, value, layer_idx, *args, **kwargs):
        if layer_idx not in self.banks:
            return self.native.update(key,value,layer_idx,*args,**kwargs)
        banks = self.banks[layer_idx]
        for src,dst in zip((key,value),banks):
            dst[:,:,self.native.capacity:].copy_(repeat_kv(src, self.groups[layer_idx]))
        return banks


def precompute_noise(layer, h, rotary, cache, fresh_rows):
    from dflash.model import apply_rotary_pos_emb
    att=layer.self_attn
    x=layer.input_layernorm(h)
    shape=(1,x.size(1),-1,att.head_dim)
    q=att.q_norm(att.q_proj(x).view(shape)).transpose(1,2)
    k=att.k_norm(att.k_proj(x).view(shape)).transpose(1,2)
    v=att.v_proj(x).view(shape).transpose(1,2)
    cos,sin=(r[:,fresh_rows:] for r in rotary)
    q,k=apply_rotary_pos_emb(q,k,cos,sin)
    for dst,src in zip(cache.banks[3],(k,v)):
        dst[:,:,cache.native.capacity+fresh_rows:].copy_(repeat_kv(src,cache.groups[3]))
    return q


def finish_layer(layer,h,q,ctx,rotary,cache,mask):
    from dflash.model import rotate_half, ALL_ATTENTION_FUNCTIONS
    att=layer.self_attn
    n=ctx.size(1)
    shape=(1,n,-1,att.head_dim)
    k=att.k_norm(att.k_proj(ctx).view(shape)).transpose(1,2)
    cos,sin=(r[:,:n].unsqueeze(1) for r in rotary)
    k=(k*cos)+(rotate_half(k)*sin)
    v=att.v_proj(ctx).view(shape).transpose(1,2)
    for dst,src in zip(cache.banks[3],(k,v)):
        dst[:,:,cache.native.capacity:cache.native.capacity+n].copy_(repeat_kv(src,cache.groups[3]))
    keys,values=cache.banks[3]
    out,_=ALL_ATTENTION_FUNCTIONS['sdpa'](att,q,keys,values,mask,dropout=0.0,
                                         scaling=att.scaling,sliding_window=att.sliding_window)
    h=h+att.o_proj(out.reshape(1,h.size(1),-1))
    assert getattr(layer, 'mlp_conv', None) is None
    return h+layer.mlp(layer.post_attention_layernorm(h))


def fitted_weight(draft,fit_id,prediction_tap=30,scale=1.):
    packet_return = os.environ.get("FULL_PACKET") == "1"
    from headstart.eval.campaign import ENGINE_DIR, context_fit
    info = context_fit(fit_id)
    if 'estimates' in info:
        folder=ENGINE_DIR/'pair-context-fit'/fit_id
        taps=[i+1 for i in draft.target_layer_ids]
        assert taps==info['native_taps']
        path=folder/f'tap-{prediction_tap}.pt'
        verify_checksum(path, info['estimates'][str(prediction_tap)]['sha256'])
        weights=draft.fc.weight.detach()
        d=weights.size(0)
        shift=torch.load(path,weights_only=True,map_location=weights.device)
        if packet_return:
            assert shift.shape==(2*d,d)
            now,delta=(shift*scale).split(d)
        else:
            columns=info.get('feature_count',2)
            assert columns in (2,3) and shift.shape==(columns*d,d)
            now,delta,*earlier=(shift*scale).split(d)
        last=weights[:,-d:].float()
        packed=weights.clone()
        packed[:,-2*d:-d].copy_(weights[:,-2*d:-d].float()-last@delta.T)
        if not packet_return:
            if earlier:
                # The third feature is previous minus earlier, so it contributes
                # with opposite signs in the two existing verifier tap columns.
                previous_correction=last@earlier[0].T
                packed[:,-3*d:-2*d].copy_(weights[:,-3*d:-2*d].float()-previous_correction)
                packed[:,-2*d:-d].copy_(weights[:,-2*d:-d].float()+last@(earlier[0]-delta).T)
        packed[:,-d:].copy_(last+last@(now+delta).T)
        return packed
    folder=ENGINE_DIR/'context-fit'/fit_id
    path=folder/'shift.pt'
    verify_checksum(path, info['sha256'])
    if packet_return:
        assert info['prediction_tap']==prediction_tap and info['basis']==[f'h{prediction_tap}',f'h{prediction_tap}-h26','h26-h18']
    else:
        assert info['basis']==[f'h{prediction_tap}',f'h{prediction_tap}-h26','h26-h18']
        if 'prediction_tap' in info:
            assert info['prediction_tap']==prediction_tap
        else:
            assert info['taps']==[18,26,prediction_tap,34]
    taps=[n+1 for n in draft.target_layer_ids]
    assert taps[-3:]==[18,26,34]
    w=draft.fc.weight.detach().clone()
    d=w.shape[0]
    last=w[:,-d:].float()
    shift=torch.load(path,map_location=w.device,weights_only=True)
    assert shift.shape==(3*d,d)
    h,delta26,delta18=(shift*scale).split(d)
    for tap,delta in ((18,-delta18),(26,delta18-delta26),(34,h+delta26)):
        i=taps.index(tap)
        col=w[:,i*d:(i+1)*d]
        col.copy_(col.float()+last @ delta.T)
    return w


def capture_split(draft, head, block, inputs, fresh, cache, weight, stream, *, tail_weight=None,
                  prompt_bias=None, prefix_bias=None, first_weight=None, mailbox=None, prefix_read=None):
    """Capture the registered three-layer prefix and two-layer suffix of the stock drafter."""
    packet_return = os.environ.get("FULL_PACKET") == "1"
    assert len(draft.layers)==5
    from headstart.runtime.two_gpu.peer_draft import use_prepared_layer
    noise,pos,mask=inputs[:3]
    deepspec = hasattr(draft, '_forward_backbone')
    context_key = 'target_hidden_states' if deepspec else 'target_hidden'
    def deepspec_readout(h, clocks=None):
        hidden = h.reshape(*block.shape, -1)
        logits = draft.compute_logits(hidden)
        if clocks is not None:
            clocks[3].record(stream)
        tokens, scores = draft.sample_draft_tokens(
            logits, first_prev_token_ids=block[:, 0],
            hidden_states=hidden, temperature=0.)
        return scores, tokens, torch.cat((block[:, :1], tokens), dim=1)

    def run_layers(h,context,rotary,layers):
        for layer in layers:
            h=layer(hidden_states=h,**{context_key:context},attention_mask=mask,
                    position_ids=pos,past_key_value=cache,use_cache=True,position_embeddings=rotary)
        return h
    if packet_return:
        def prefix(w, read_event=None, bias=None):
            with use_prepared_layer(draft,inputs):
                rotary=draft.rotary_emb(noise,pos)
                ctx=draft.hidden_norm(F.linear(fresh,w,draft.fc.bias if bias is None else bias))
                if read_event is not None:
                    read_event.record(stream)
                h=run_layers(noise,ctx,rotary,draft.layers[:3])
            prepared=precompute_noise(draft.layers[3],h,rotary,cache,fresh.size(1))
            return h,rotary,ctx,prepared
    else:
        def first_layer(w, bias):
            with use_prepared_layer(draft,inputs):
                rotary=draft.rotary_emb(noise,pos)
                ctx=draft.hidden_norm(F.linear(fresh,w,draft.fc.bias if bias is None else bias))
                h=run_layers(noise,ctx,rotary,draft.layers[:1])
            return h,rotary,ctx
        def prefix(w, bias=None, first=None):
            if first is None:
                h,rotary,ctx=first_layer(w,bias)
            else:
                h,rotary,_=first
                ctx=draft.hidden_norm(F.linear(fresh,w,draft.fc.bias if bias is None else bias))
            h=run_layers(h,ctx,rotary,draft.layers[1:3])
            prepared=precompute_noise(draft.layers[3],h,rotary,cache,fresh.size(1))
            return h,rotary,ctx,prepared
    def suffix(h, rotary, early_ctx, prepared, w, clocks=None, bias=None):
        ctx = early_ctx
        if w is not None:
            projected = F.linear(fresh, w, draft.fc.bias)
            if bias is not None:
                projected = projected + bias
            ctx = draft.hidden_norm(projected)
        if clocks is not None:
            clocks[0].record(stream)
        h = finish_layer(draft.layers[3], h, prepared, ctx, rotary, cache, mask)
        if clocks is not None:
            clocks[1].record(stream)
        h = draft.norm(run_layers(h, ctx, rotary, draft.layers[4:]))
        if clocks is not None:
            clocks[2].record(stream)
        if deepspec:
            outputs = deepspec_readout(h, clocks)
            if clocks is not None:
                clocks[4].record(stream)
            return outputs
        rows = h.reshape(*block.shape, -1)[:, 1:].contiguous().flatten(0, 1)
        logits = draft.compute_logits(rows, head).view(block.size(0), block.size(1)-1, -1)
        if clocks is not None:
            clocks[3].record(stream)
        tokens = logits.argmax(-1)
        return logits, tokens, torch.cat((block[:, :1], tokens), 1)

    # With identical context in both phases and native projection, splitting must
    # reproduce a single forward before testing the fitted early context.
    fresh.normal_()
    if deepspec:
        h=draft._forward_backbone(position_ids=pos,noise_embedding=noise,target_hidden_states=fresh,
                                  attention_mask=mask,past_key_values=cache,use_cache=True,is_causal=False)
        ref=deepspec_readout(h)
    else:
        h=draft(position_ids=pos,noise_embedding=noise,target_hidden=fresh,
                attention_mask=mask,past_key_values=cache,use_cache=True)
        logits=draft.compute_logits(h.reshape(*block.shape,-1)[:,1:].contiguous().flatten(0,1),head)
        logits=logits.reshape(block.size(0),block.size(1)-1,-1)
        tokens=logits.argmax(-1)
        ref=(logits,tokens,torch.cat((block[:,:1],tokens),1))
    check=suffix(*prefix(draft.fc.weight),draft.fc.weight)
    if any(not torch.equal(a,b) for a,b in zip(check,ref)):
        raise ValueError('Split stock graph differs from unsplit scores or tokens on identical context')
    if not packet_return:
        first=None
        if first_weight is not None:
            same=first_layer(draft.fc.weight,None)
            trial=suffix(*prefix(draft.fc.weight,first=same),draft.fc.weight)
            if any(not torch.equal(a,b) for a,b in zip(trial,ref)):
                raise ValueError('First-layer split differs from stock on identical context')
            first_graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(first_graph,stream=stream):
                first=first_layer(first_weight,None)
    prefix_graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(prefix_graph,stream=stream):
        if packet_return:
            intermediate=prefix(weight, prefix_read, prefix_bias)
        else:
            intermediate=prefix(weight,prefix_bias,first)
    if not packet_return and first is not None:
        prefix_graph = (first_graph, prefix_graph, first)
    suffix_graph=torch.cuda.CUDAGraph()
    if deepspec and os.environ.get('STOCK_DSPARK_EARLY_TAIL') == '1':
        if not packet_return:
            assert first is None
        # Measure one isolated stock suffix in warmup. Timed requests replay
        # the separate graph below, without these profiling nodes.
        import statistics
        stage_events = [torch.cuda.Event(external=True, enable_timing=True) for _ in range(5)]
        timing_graph = torch.cuda.CUDAGraph()
        prefix_graph.replay()
        with torch.cuda.graph(timing_graph, stream=stream):
            suffix(*intermediate, draft.fc.weight, stage_events, prompt_bias)
        samples = []
        for i in range(6):
            timing_graph.replay()
            stream.synchronize()
            if i:
                samples.append([a.elapsed_time(b) for a,b in zip(stage_events,stage_events[1:])])
        print('isolated DSPark suffix ms', json.dumps(dict(
            prompt_corrected=prompt_bias is not None,
            stages=dict(zip(('draft_layer_4','draft_layer_5_norm','vocabulary','markov_and_packet'),
                            map(statistics.median,zip(*samples)))))),flush=True)
        del timing_graph
    clocks=[torch.cuda.Event(external=True,enable_timing=True) for _ in range(5 if deepspec else 4)] if os.environ.get('STOCK_TAIL_CLOCKS')=='1' else None
    with torch.cuda.graph(suffix_graph, stream=stream):
        weight = tail_weight if tail_weight is not None else draft.fc.weight
        outputs = suffix(*intermediate, weight, clocks, prompt_bias)
        if mailbox is not None:
            receiver, epoch, ack = mailbox
            copy_on(stream, receiver, outputs[2])
            copy_on(stream, ack, epoch)
    return prefix_graph,suffix_graph,outputs,intermediate,clocks
