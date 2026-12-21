"""Rank candidate branches and execute the two-GPU decoding schedule."""
from torch.nn import functional as F
import torch
from headstart.models.branch_selector import features
from headstart.models.routing_probe import probability_scores
import copy
import json
import os
from time import perf_counter
from transformers import AutoModelForCausalLM
from dflash.model import extract_context_feature
from headstart.runtime.two_gpu.peer_draft import load_native, propose
from headstart.runtime.branch_selection import proposal_inputs
from headstart.runtime.decoding.graphed import StaticTarget
from headstart.eval.campaign import calibration_id, context_fit, model_plan, probe_directory
from headstart.eval.two_gpu.measure_requests import run_benchmark


def copy_on(stream,dst,src):
    # An explicit peer DMA avoids implicit waits on the verifier compute stream.
    from cuda.bindings import runtime as rt
    assert src.is_contiguous() and dst.is_contiguous() and src.shape==dst.shape and src.dtype==dst.dtype
    status,=rt.cudaMemcpyPeerAsync(dst.data_ptr(),dst.device.index,src.data_ptr(),src.device.index,
                                   src.nbytes,stream.cuda_stream)
    if int(status):raise RuntimeError(str(status))

def prepare_prefix(draft,ct,offset=0):
    from dflash.model import apply_rotary_pos_emb
    L=ct.size(1)
    prefix_proj=draft.hidden_norm(draft.fc(ct))
    pp=(offset+torch.arange(L,device=ct.device))[None]
    cos,sin=draft.rotary_emb(prefix_proj,pp)
    committed_kv=[]
    for layer in draft.layers:
        att=layer.self_attn
        k=att.k_norm(att.k_proj(prefix_proj).view(1,L,-1,att.head_dim)).transpose(1,2)
        _,k=apply_rotary_pos_emb(k,k,cos,sin)
        val=att.v_proj(prefix_proj).view(1,L,-1,att.head_dim).transpose(1,2)
        committed_kv.append((k.contiguous(),val.contiguous()))
    return committed_kv


def rank_candidates(h,bonus_hidden,base,cal,embed,candidates,signals,w,p,r,bonus,bank,norm,shortlist_weight,choices,reject_budget,bonus_budget):
    z=F.linear(F.linear(h,base['probe_down.weight'].to(h)),base['probe_up.weight'].to(h))
    scores=(z.unsqueeze(-2)*embed(candidates)).float().sum(-1)/h.shape[-1]**.5+base['probe_bias']
    alt=scores[...,1:]
    margin=scores[...,0]-alt[...,:cal['margin_count']].amax(-1)
    acc=base['fuse_w1'].float()*margin+signals[:,:,:3].float()@base['fuse_w2'].float()+base['fuse_b'].float()
    acc,alt=probability_scores(h,acc,alt,signals[:,:,3:],**{k:cal[k] for k in ('w','alpha','gap_weight','position_weight') if k in cal})
    if w is None:
        from headstart.runtime.branch_selection import parallel_prediction
        selected,_,reject,_=parallel_prediction(acc.sigmoid(),choices,alt,reject_budget)
        reject,selected=reject[0],selected[0]
    else:
        f=features(acc.sigmoid(),alt,signals)
        order=(f@w+p[None,:,None]+r[None,None,:]).flatten(1).argsort(dim=1,descending=True,stable=True)[0,:reject_budget]
        reject,selected=choices.flatten()[order],order//choices.size(-1)+1
    hb=bonus_hidden
    hb=hb+F.linear(F.linear(hb,bonus['down.weight'].to(hb)),bonus['up.weight'].to(hb))
    bonus_ids=bank[F.linear(norm(hb),shortlist_weight).topk(bonus_budget).indices.flatten()]
    anchors=torch.cat([reject,bonus_ids])
    advances=torch.cat([selected,selected.new_full((bonus_budget,),h.size(1)+1)])
    return anchors,advances



@torch.inference_mode()
def main():
    plan = model_plan()
    packet_return = os.environ.get("FULL_PACKET") == "1"
    assert torch.cuda.device_count()==2 and all('H200' in torch.cuda.get_device_name(i) and torch.cuda.can_device_access_peer(i,1-i) for i in range(2))
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    pair=os.environ.get('STOCK_PAIR','4b-dflash')
    pairs = plan['pairs']
    if pair not in pairs:
        raise ValueError(f'Unsupported stock DFlash pair {pair}')
    cfg=plan['pairs'][pair]
    width=cfg['spec']['block_size']
    target=AutoModelForCausalLM.from_pretrained(plan['targets'][pair.split('-')[0]],dtype=torch.bfloat16,attn_implementation='sdpa').eval().to('cuda:0')
    local=load_native(pair,cfg)
    if packet_return:
        assert pair in ('4b-dflash','8b-dflash','14b-dflash')
        direct_tap = os.environ.get('STOCK_DIRECT_TAP') == '1'
        if direct_tap:
            assert pair in ('4b-dflash','8b-dflash','14b-dflash')
            from headstart.runtime.two_gpu.stock_hybrid_graph import copy_tap_rows
        import ctypes
        wait_value = ctypes.CDLL('libcuda.so.1').cuStreamWaitValue32_v2
        wait_value.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint32]
    body_rows=local.block_size
    probe_layer=plan['probe_layers'][pair]
    draft=copy.deepcopy(local).to('cuda:1')
    embed=copy.deepcopy(target.get_input_embeddings()).to('cuda:1')
    head=copy.deepcopy(target.get_output_embeddings()).to('cuda:1')
    norm=copy.deepcopy(target.model.norm).to('cuda:1')
    path=probe_directory(pair)
    state=torch.load(path/f'H{probe_layer}.pt',weights_only=True,map_location='cuda:1')
    selector=json.loads((path/'selector.json').read_text())
    import hashlib
    assert hashlib.sha256((path/f'H{probe_layer}.pt').read_bytes()).hexdigest()==selector['probe_sha256']
    coeff = [None, None, None] if 'mixedprobe-only' in pairs[pair]['variant'] else [
        torch.tensor(selector[k], device='cuda:1') for k in ('weights','positions','ranks')]
    bank=torch.tensor(json.loads((path/'bonus-shortlist.json').read_text())['ids'],device='cuda:1')
    shortlist_weight=head.weight.index_select(0,bank)
    bonus=torch.load(cfg['bonus']['path'],map_location='cuda:1',weights_only=True)
    native_taps = [n + 1 for n in local.target_layer_ids]
    context_limit = int(os.environ.get('STOCK_CONTEXT_TAP', cfg['context_tap']))
    fit_id = calibration_id(pair, context_limit)
    mid_layer = context_fit(fit_id).get('context_point') == 'pre_mlp'
    late_tap = native_taps[-1] - 1
    if os.environ.get('STOCK_DSPARK_EARLY_TAIL') == '1':
        assert pair == '4b-dspark' and native_taps[-1] == 34
        late_tap = 32
    assert native_taps[-2] <= probe_layer <= context_limit <= late_tap
    trained_probe_layer = probe_layer
    forecast_8b = os.environ.get('STOCK_8B_DSPARK_FORECAST_H29') == '1'
    forecast_14b = os.environ.get('STOCK_14B_DSPARK_FORECAST_H33') == '1'
    if packet_return:
        forecast_probe = forecast_8b or forecast_14b
    else:
        forecast_4b = os.environ.get('STOCK_4B_DSPARK_ROUTE_H27') == '1'
        forecast_probe = forecast_4b or forecast_8b or forecast_14b
        if forecast_4b:
            assert pair == '4b-dspark' and context_limit == trained_probe_layer == 28 and late_tap == 32
            # Only routing consumes the estimate. The three body layers still see observed H28.
            probe_layer = 27
    if forecast_8b:
        assert pair == '8b-dspark' and probe_layer == 29 and native_taps[-2] == 26
        probe_layer = 28
        late_tap = 32
    if forecast_14b:
        assert pair == '14b-dspark' and probe_layer == 33 and native_taps[-1] == 38
        probe_layer = 32
        late_tap = 36
    from headstart.runtime.two_gpu.stock_hybrid_graph import fitted_weight
    early_weight = fitted_weight(draft, fit_id, prediction_tap=context_limit)
    if packet_return:
        tail_fit_id = None
    else:
        first_weight = None
        first_tap = None
        if os.environ.get('STOCK_B16_FIRST_H29') == '1':
            assert pair in ('4b-dflash','4b-dflash-b16') and probe_layer == 28 and context_limit == 30
            first_tap = 29
            first_weight = fitted_weight(draft, calibration_id(pair, first_tap), prediction_tap=first_tap)
    tail_weight = None
    if not packet_return:
        prompt_tail_weight = None
        tail_fit_id = None
        tail_scale = 0.
        if os.environ.get('STOCK_FIT_TAIL_CONTEXT') == '1':
            assert pair == '4b-dspark' and late_tap == 32
            tail_fit_id, tail_scale, tail_columns = calibration_id(pair, late_tap), 1., 3
        if tail_fit_id is not None:
            tail_weight = fitted_weight(draft, tail_fit_id, prediction_tap=late_tap, scale=tail_scale)
            d = draft.fc.weight.size(0)
            prompt_tail_weight = tail_weight[:, -tail_columns*d:].contiguous().to(local.fc.weight.device)
    peer_embed = draft.embed_tokens if hasattr(draft,'_forward_backbone') else embed
    worker=torch.cuda.Stream(device=1)
    kv_stream=torch.cuda.Stream(device=1)
    tail_copy=torch.cuda.Stream(device=1)
    outgoing=torch.cuda.Stream(device=0)
    compute=torch.cuda.current_stream(0)
    receive=torch.cuda.Stream(device=0)
    host_copy=torch.cuda.Stream(device=0)
    kv_receive=torch.cuda.Stream(device=0)
    if not probe_layer<=context_limit<=max(local.target_layer_ids)+1:
        raise ValueError(f'Invalid context limit {context_limit}')
    taps=sorted({min(context_limit,n+1) for n in local.target_layer_ids}|{probe_layer})
    native_taps=[n+1 for n in local.target_layer_ids]
    if not packet_return:
        if first_weight is not None:
            taps=sorted(set(taps)|{first_tap})
    if mid_layer:
        assert context_limit not in native_taps
        assert context_limit > probe_layer or (pair == '8b-dspark' and context_limit == probe_layer == 29)

    stop_ids=target.generation_config.eos_token_id
    stops=set(stop_ids if isinstance(stop_ids,list) else [stop_ids])
    limit=int(os.environ.get('STOCK_TOKEN_LIMIT','2048'))
    verifier_graphs={}
    def generate(ids,arm,start_time,reject_budget,bonus_budget, *, allow_capture, suite, prompt_index, force_refresh=False):
        branches=reject_budget+bonus_budget
        L=ids.size(1);cap=min(2048-L,limit);active=arm!='sequential'
        # Refresh recent native verifier taps on a miss. Reusing only the peer KV
        # can change the B8 stock proposal on LiveCodeBench.
        refresh_fallback = active and (
            force_refresh or pair == '4b-dflash-b16' or (pair == '4b-dflash' and suite == 'lcb')
        )
        fallback_policy = ('stock-ring-refresh' if refresh_fallback else
                           'peer-preprojected' if active else 'native-sequential')
        key=tuple(ids.shape)
        if key not in verifier_graphs:
            verifier_graphs[key]=dict(v=StaticTarget(target,2048+2*width,width,use_graph=False))
        state_v=verifier_graphs[key]
        v=state_v['v']
        def replay_stage(key,fn,*values):
            device=values[0].device
            stages=state_v.setdefault('stage_graphs',{})
            if key not in stages:
                if not allow_capture:
                    raise RuntimeError(f'Unexpected timed stage capture: {key}')
                with torch.cuda.device(device):
                    fixed=tuple(value.clone() for value in values)
                    fn(*fixed)
                    graph=torch.cuda.CUDAGraph()
                    current = torch.cuda.current_stream(device)
                    capture = current if current != torch.cuda.default_stream(device) else torch.cuda.Stream(device=device)
                    capture.wait_stream(current)
                    with torch.cuda.graph(graph, stream=capture):
                        outputs=fn(*fixed)
                    current.wait_stream(capture)
                stages[key]=(fixed,graph,outputs)
            fixed,graph,outputs=stages[key]
            for dest,src in zip(fixed,values):
                dest.copy_(src)
            graph.replay()
            return outputs
        if 'prefill_graph' not in state_v:
            assert allow_capture
            prompt_ids=ids.clone()
            positions=torch.arange(L,device=ids.device)[None]
            v.prefill(prompt_ids,positions)
            v.cursor._bind()
            def prefill_forward():
                v.cursor._shared.zero_()
                prefix=v._forward(prompt_ids,positions)
                if packet_return:
                    return (extract_context_feature(prefix.hidden_states,local.target_layer_ids).contiguous(),
                            prefix.logits[:,-1].argmax(-1), prefix.hidden_states[late_tap],
                            (prefix.hidden_states[probe_layer], prefix.hidden_states[trained_probe_layer]) if forecast_probe else None)
                else:
                    return (extract_context_feature(prefix.hidden_states,local.target_layer_ids).contiguous(),
                            prefix.logits[:,-1].argmax(-1), prefix.hidden_states[late_tap],
                            (prefix.hidden_states[probe_layer], prefix.hidden_states[trained_probe_layer]) if forecast_probe else None,
                            None)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs=prefill_forward()
            state_v['prefill_graph']=(graph,prompt_ids,positions,outputs)
        if packet_return:
            prefill_graph,prompt_ids,_,(ctx,anchor,prompt_late,prompt_probe_taps)=state_v['prefill_graph']
        else:
            prefill_graph,prompt_ids,_,(ctx,anchor,prompt_late,prompt_probe_taps,prompt_early)=state_v['prefill_graph']
        prompt_ids.copy_(ids)
        pf_start,pf_end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
        pf_start.record(compute)
        prefill_graph.replay()
        pf_end.record(compute)
        # Keep reusable prefix K/V. On each miss stock layers project only the newly
        # verified context rows plus the block, exactly as in sequential drafting.
        correct_prompt = arm == 'prompt-residual'
        if forecast_probe and active:
            def mean_increment(earlier,later):
                return (later.float()-earlier.float()).mean(dim=1,keepdim=True).to(earlier.dtype)
            increment = replay_stage('probe_prompt_increment', mean_increment, *prompt_probe_taps)
            if 'probe_increment' not in state_v:
                state_v['probe_increment'] = torch.empty_like(increment,device='cuda:1')
            with torch.cuda.stream(worker):
                worker.wait_stream(compute)
                copy_on(worker,state_v['probe_increment'],increment)
        if not packet_return:
            def projected_prompt_residual(native_pair, early, fitted):
                d = early.size(-1)
                native_mean = native_pair.float().mean(dim=1, keepdim=True)
                estimated = torch.cat((native_mean[..., :-d], early.float().mean(dim=1, keepdim=True)), dim=-1)
                native_proj = torch.nn.functional.linear(native_mean.to(ctx.dtype), local.fc.weight[:, -fitted.size(1):])
                estimate_proj = torch.nn.functional.linear(estimated.to(ctx.dtype), fitted)
                return (native_proj.float() - estimate_proj.float()).to(ctx.dtype)

        if correct_prompt:
            d = prompt_late.size(-1)
            assert ctx.size(-1) == d * len(native_taps)
            def prompt_residual(context, early):
                delta = (context.float() - early.float()).mean(dim=1, keepdim=True)
                return torch.nn.functional.linear(delta.to(context.dtype), local.fc.weight[:, -d:])
            if tail_weight is None:
                projected = replay_stage('prompt_residual', prompt_residual, ctx[..., -d:], prompt_late)
            else:
                if packet_return:
                    def fitted_residual(pair_rows, earlier):
                        native = pair_rows.float().mean(1,keepdim=True).to(pair_rows.dtype)
                        early = earlier.float().mean(1,keepdim=True).to(pair_rows.dtype)
                        estimated = torch.cat((native[...,:d],early),dim=-1)
                        truth = torch.nn.functional.linear(native,local.fc.weight[:,-2*d:])
                        approximation = torch.nn.functional.linear(estimated,prompt_tail_weight)
                        return (truth.float()-approximation.float()).to(pair_rows.dtype)
                    projected = replay_stage('fitted_residual',fitted_residual,ctx[...,-2*d:],prompt_late)
                else:
                    def fitted_prompt_residual(native_pair, late):
                        return projected_prompt_residual(native_pair, late, prompt_tail_weight)
                    projected = replay_stage('fitted_prompt_residual', fitted_prompt_residual, ctx[..., -prompt_tail_weight.size(1):], prompt_late)
            if 'prompt_bias' not in state_v:
                state_v['prompt_bias'] = torch.empty_like(projected, device='cuda:1')
            with torch.cuda.stream(worker):
                worker.wait_stream(compute)
                copy_on(worker, state_v['prompt_bias'], projected)
        selected_peer=None
        all_head_banks=cache_heads=hybrid=split=early_inputs=prestage=shared_fallback=active
        from headstart.runtime.two_gpu.peer_draft import FixedDraftGraphs as SequentialDraftGraphs
        graph_key='adaptive_fallback_graph' if shared_fallback else 'sequential_draft'
        if graph_key not in state_v:
            assert allow_capture
            state_v[graph_key]=SequentialDraftGraphs(local,target.get_input_embeddings(),
                target.get_output_embeddings(),2048+2*width)
        seq_graph=state_v[graph_key]
        seq_graph.replay_events=[] if not allow_capture else None
        reference_draft=None
        if allow_capture and not active:
            reference_draft=SequentialDraftGraphs(local,target.get_input_embeddings(),
                target.get_output_embeddings(),seq_graph.storage.size(3))
        replay_start=seq_graph.replays
        shape_start=len(seq_graph.graphs)
        def local_draft(fresh,start,anchor):
            nonlocal selected_peer
            block=seq_graph.run(fresh,start,anchor,allow_capture)
            if reference_draft is not None:
                from headstart.runtime.two_gpu.peer_draft import FixedCache
                ref_ids=anchor.new_full((1,body_rows),local.mask_token_id)
                ref_ids[:,0].copy_(anchor)
                positions=torch.arange(start-fresh.size(1),start+body_rows,device=anchor.device)
                mask=(reference_draft.slots<start+body_rows)[None,None,None,:].expand(1,1,body_rows,-1)
                ref_tokens,_=propose(local,reference_draft.embed,reference_draft.head,ref_ids,
                    positions[None],fresh,FixedCache(reference_draft.banks,positions),mask)
            if reference_draft is not None and not torch.equal(ref_tokens,block[:,1:]):
                raise ValueError(f'Stock drafter eager/graph proposal mismatch at {start}')
            if shared_fallback:
                ready=torch.cuda.Event()
                ready.record(compute)
                with torch.cuda.stream(outgoing):
                    outgoing.wait_event(ready)
                    peer_q=seq_graph.last_logits.to('cuda:1',non_blocking=True)
                    peer_tokens=block.to('cuda:1',non_blocking=True)
                    transfer_done=torch.cuda.Event()
                    transfer_done.record(outgoing)
                worker.wait_event(transfer_done)
                selected_peer=(peer_q,peer_tokens[:,1:],peer_tokens[:,0])
            return block,None,None
        ring=ctx[:,-width:].contiguous()
        tok,conf,alt=local_draft(ctx,L,anchor)
        out=[int(anchor.item())];hits=0;cycles=0;advance=0
        prelaunched=None
        miss_kv_rows_reused=0
        hit_kv_rows_reused=0
        timings=[]
        kv_timings=[]
        outstanding=[]
        hit_flags=[]
        gap_starts=[]
        eligible_advance=eligible_cycles=0
        if active:
            # Native cache of the confirmed prompt already exists after the first
            # draft. Transfer once, including its cost in request wall time.
            packet=seq_graph.storage[:,:,:,:L].contiguous().to('cuda:1',non_blocking=True)
            peer_kv=list(zip(packet[::2].unbind(),packet[1::2].unbind()))
        if 'graph' not in state_v:
            # Capture once during untimed warmup. Both arms replay exactly
            # this graph, so submitting GPU 1 work cannot delay host launches
            # for the remaining verifier layers.
            work_ids=tok.clone()
            work_pos=torch.arange(L,L+width,device='cuda:0')[None]
            cycle_taps={}
            tap_event=torch.cuda.Event(external=True)
            native_event=torch.cuda.Event(external=True)
            early_events={n:torch.cuda.Event(external=True) for n in taps if n!=probe_layer}
            capture_taps=set(taps)|set(native_taps)
            early_events[late_tap]=torch.cuda.Event(external=True)
            capture_taps.add(late_tap)
            capture_stream=torch.cuda.Stream(device=0)
            def save(n):
                def hook(mod,args,val):
                    cycle_taps[n]=val[0] if isinstance(val,tuple) else val
                    if n in early_events:early_events[n].record(torch.cuda.current_stream(0))
                    if n==max(native_taps):native_event.record(torch.cuda.current_stream(0))
                    if n==probe_layer:tap_event.record(torch.cuda.current_stream(0))
                return hook
            handles=[]
            for n in sorted(capture_taps):
                layer=target.model.layers[n-1]
                if mid_layer and n==context_limit:
                    def save_residual(module,args):
                        save(context_limit)(module,args,args[0])
                    handles.append(layer.post_attention_layernorm.register_forward_pre_hook(save_residual))
                else:
                    handles.append(layer.register_forward_hook(save(n)))
            def forward():
                v.cursor._shared.copy_(work_pos[0,:1].expand_as(v.cursor._shared))
                return v._forward(work_ids,work_pos)
            forward()
            torch.cuda.synchronize(0)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=capture_stream):
                verified=forward()
                truth=verified.logits.argmax(-1)
            for handle in handles:handle.remove()
            state_v.update(graph=graph,taps=cycle_taps,event=tap_event,native_event=native_event,early_events=early_events,ids=work_ids,pos=work_pos,output=verified,truth=truth)
        cycle_taps=state_v['taps']
        tap_event=state_v['event']
        verified=state_v['output']
        truth=state_v['truth']
        copied=0
        direct_cache=active
        body_key=arm if direct_cache else 'peer_body'
        if active and body_key not in state_v:
            from headstart.runtime.two_gpu.peer_draft import BranchKVBuffer
            capacity=2048
            slots=capacity+(width+branches*body_rows if direct_cache else 0)
            with torch.cuda.device(1),torch.cuda.stream(worker):
                graph_kv=[tuple(t.new_zeros(t.shape[:2]+(slots,t.shape[-1])) for t in pair) for pair in peer_kv]
                branch_cache=BranchKVBuffer(graph_kv,capacity) if direct_cache else None
                if cache_heads:
                    from headstart.runtime.two_gpu.stock_hybrid_graph import TailKV
                    branch_cache=TailKV(branch_cache,draft,all_layers=all_head_banks)
                    state_v['head_bank',arm]=branch_cache
                graph_length=torch.zeros((),device='cuda:1',dtype=torch.long)
                graph_block=torch.full((branches,body_rows),draft.mask_token_id,device='cuda:1',dtype=torch.long)
                graph_pos=torch.ones(branches,device='cuda:1',dtype=torch.long)
                graph_fresh=torch.zeros((1,width,ctx.size(-1)),device='cuda:1',dtype=ctx.dtype)
                if early_inputs:
                    from headstart.runtime.two_gpu.peer_draft import capture_inputs
                    prepared_inputs=capture_inputs(peer_embed,graph_block,graph_pos,graph_length,capacity,width,worker,draft if split else None)
                    state_v['packed_input_graph',arm]=prepared_inputs
                if split:
                    from headstart.runtime.two_gpu.stock_hybrid_graph import capture_split
                    prepared_inputs[0].replay()
                    if packet_return:
                        receiver = torch.empty((branches,width),device='cuda:0',dtype=torch.long)
                        epoch = torch.zeros(1,device='cuda:1',dtype=torch.int32)
                        ack = torch.zeros(1,device='cuda:0',dtype=torch.int32)
                        state_v['mailbox',arm] = (receiver,epoch,ack)
                        if direct_tap:
                            state_v['prefix_read',arm] = torch.cuda.Event(external=True)
                    with branch_cache.head_layout(draft):
                        if packet_return:
                            prefix_graph,graph,graph_out,intermediate,clocks=capture_split(draft,head,graph_block,prepared_inputs[1],graph_fresh,branch_cache,early_weight,worker,tail_weight=tail_weight,prompt_bias=state_v['prompt_bias'] if correct_prompt else None,mailbox=state_v['mailbox',arm],prefix_bias=state_v.get('prefix_bias'),prefix_read=state_v.get(('prefix_read',arm)))
                        else:
                            prefix_graph,graph,graph_out,intermediate,clocks=capture_split(draft,head,graph_block,prepared_inputs[1],graph_fresh,branch_cache,early_weight,worker,tail_weight=tail_weight,first_weight=first_weight,prefix_bias=state_v.get('prefix_bias'),prompt_bias=state_v['prompt_bias'] if correct_prompt else None)
                    state_v['split_prefix',arm]=(prefix_graph,intermediate,clocks)
            state_v[body_key]=graph,graph_kv,graph_length,graph_block,graph_pos,graph_fresh,graph_out
        if active:
            body_graph,graph_kv,graph_length,graph_block,graph_pos,graph_fresh,graph_out=state_v[body_key]
            if packet_return:
                receiver,epoch,ack = state_v['mailbox',arm]
                ack.zero_()
                receive.wait_stream(compute)
                host_arrivals=[]
        if 'host_route' not in state_v:
            state_v['host_route']=(torch.empty((2,width),dtype=torch.long,pin_memory=True),
                                   torch.empty((2,branches),dtype=torch.long,pin_memory=True))
        host_tokens,host_routes=state_v['host_route']
        while len(out)<cap and out[-1] not in stops:
            if prelaunched is None:
                state_v['ids'].copy_(tok)
                state_v['pos'].copy_((L+torch.arange(width,device='cuda:0'))[None])
            if active:
                selected_inputs=selected_peer
                selected_peer=None
                if selected_inputs is None:
                    cand=torch.cat([tok[:,1:,None],alt[:,1:]],-1).contiguous().to('cuda:1',non_blocking=True)
                    signals=conf[:,1:].contiguous().to('cuda:1',non_blocking=True)
                else:
                    cand=signals=None
                ready_inputs=torch.cuda.Event();ready_inputs.record(torch.cuda.current_stream(1))
                # The verifier graph records its live tap event during replay.
                # Raw peer DMA bypasses the PyTorch allocator's stream tracking.
                # Retain in-flight destination buffers and default-stream inputs on misses.
                # Retain raw DMA sources and destinations through the request-wide stream joins.
                box={'inputs':(peer_kv,cand,signals,selected_inputs)}
                def launch():
                    with torch.cuda.stream(worker):
                        nonlocal copied
                        worker.wait_event(ready_inputs)
                        for previous,destination in zip(peer_kv,graph_kv):
                            for src,dst in zip(previous,destination):
                                assert src.size(2)==L-copied
                                dst[:,:,copied:L].copy_(src)
                        if cache_heads:
                            state_v['head_bank',arm].commit(peer_kv,copied,L)
                        copied=L
                        graph_length.fill_(L)
                        if selected_inputs is None:
                            candidates,fields=cand,signals
                        else:
                            # Only the winning branch needs confidence/alternatives.
                            # Compute on GPU 1 during the next verifier replay.
                            logits,proposed_tokens,anchor_token=selected_inputs
                            def proposal_metadata(q,tokens,anchor):
                                selected,confidence,alternative=proposal_inputs(q,tokens,anchor,True)
                                return torch.cat([selected[:,1:,None],alternative[:,1:]],-1),confidence[:,1:]
                            candidates,fields=replay_stage('proposal_metadata',proposal_metadata,logits,proposed_tokens,anchor_token)
                        early={}
                        def fetch_tap(n):
                            worker.wait_event(state_v["early_events"].get(n,tap_event))
                            src=cycle_taps[n]
                            early[n]=torch.empty_like(src,device='cuda:1')
                            copy_on(worker,early[n],src)
                            if forecast_probe and n == probe_layer:
                                early[n] = replay_stage('forecast_probe',lambda x:x+state_v['probe_increment'],early[n])
                            if early_inputs:
                                d=src.size(-1)
                                for ix,tap in enumerate(local.target_layer_ids):
                                    if min(context_limit,tap+1)==n:
                                        graph_fresh[...,ix*d:(ix+1)*d].copy_(early[n])
                        for n in taps:
                            if n<=probe_layer:fetch_tap(n)
                        if prestage:box['early_taps']=early
                        worker.wait_event(ready_inputs)
                        h=early[probe_layer]
                        def rank(tap,candidates,fields):
                            return rank_candidates(tap[:,:-1],tap[:,-1],state['base'],state['head'],embed,
                                candidates,fields,*coeff,bonus,bank,norm,shortlist_weight,candidates[...,1:],reject_budget,bonus_budget)
                        anchors,positions=replay_stage('rank',rank,h,candidates,fields)
                        if early_inputs:
                            graph_block[:,0].copy_(anchors)
                            graph_pos.copy_(positions)
                            state_v['packed_input_graph',arm][0].replay()
                        metadata=[positions,anchors]
                        remote_metadata=[torch.empty_like(t,device='cuda:0') for t in metadata]
                        for dst,src in zip(remote_metadata,metadata):copy_on(worker,dst,src)
                        selected_event=torch.cuda.Event();selected_event.record(worker)
                        box.update(metadata=remote_metadata,metadata_source=metadata,selected_event=selected_event)
                        if not packet_return:
                            def launch_first():
                                graph_fresh[..., -early[first_tap].size(-1):].copy_(early[first_tap])
                                state_v['split_prefix',arm][0][0].replay()
                            if first_tap == probe_layer:
                                launch_first()
                        for n in taps:
                            if n>probe_layer:
                                fetch_tap(n)
                                if not packet_return:
                                    if n == first_tap:
                                        launch_first()
                        if not early_inputs:
                            fresh_peer=torch.cat([early[min(context_limit,n+1)] for n in local.target_layer_ids],-1)
                            graph_block[:,0].copy_(anchors)
                            graph_pos.copy_(positions)
                            graph_fresh.copy_(fresh_peer)
                        if split:
                            if packet_return:
                                state_v['split_prefix',arm][0].replay()
                            else:
                                prefix_graph=state_v['split_prefix',arm][0]
                                (prefix_graph if first_weight is None else prefix_graph[1]).replay()
                        if hybrid:
                            last=late_tap
                            prefix_end=torch.cuda.Event(enable_timing=True)
                            prefix_end.record(worker)
                            src=cycle_taps[last]
                            with torch.cuda.stream(tail_copy):
                                tail_copy.wait_event(state_v['early_events'][late_tap])
                                if packet_return:
                                    if direct_tap:
                                        tail_copy.wait_event(state_v['prefix_read',arm])
                                        slot = graph_fresh[..., -src.size(-1):]
                                        copy_tap_rows(tail_copy,slot,src)
                                    else:
                                        true_final=torch.empty_like(src,device='cuda:1')
                                        copy_on(tail_copy,true_final,src)
                                else:
                                    true_final=torch.empty_like(src,device='cuda:1')
                                    copy_on(tail_copy,true_final,src)
                                copied_final=torch.cuda.Event(enable_timing=True)
                                copied_final.record(tail_copy)
                            worker.wait_event(copied_final)
                            if packet_return:
                                if not direct_tap:
                                    early[last]=true_final
                                elif allow_capture:
                                    reference = torch.empty_like(src,device='cuda:1')
                                    copy_on(worker,reference,src)
                                    if not torch.equal(slot,reference):
                                        raise ValueError('Strided tail input differs from the verified tap')
                            else:
                                early[last]=true_final
                            tail_begin=torch.cuda.Event(enable_timing=True)
                            tail_begin.record(worker)
                            box['tail_timing']=(prefix_end,copied_final,tail_begin)
                            if packet_return:
                                if not direct_tap:
                                    graph_fresh[...,-src.size(-1):].copy_(true_final)
                            else:
                                graph_fresh[...,-src.size(-1):].copy_(true_final)
                        if packet_return:
                            epoch.fill_(L)
                            body_graph.replay()
                        else:
                            body_graph.replay()
                        q,proposed,blocks=graph_out
                        if pair.endswith('dspark'):
                            post_markov=torch.cuda.Event(enable_timing=True)
                            post_markov.record(worker)
                            box['post_markov']=post_markov
                        if packet_return:
                            received=receiver
                        else:
                            received=torch.empty_like(blocks,device='cuda:0')
                            copy_on(worker,received,blocks)
                        event=torch.cuda.Event(enable_timing=hybrid);event.record(worker)
                        box.update(tokens=received,event=event,keep=blocks,logits=q,
                                   proposed=proposed,anchors=anchors)
            if prelaunched is None:
                begin,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                begin.record(compute)
                state_v['graph'].replay()
                end.record(compute)
            else:
                begin,end=prelaunched
                prelaunched=None
            with torch.cuda.stream(host_copy):
                host_copy.wait_event(end)
                host_tokens[0].copy_(tok[0],non_blocking=True)
                host_tokens[1].copy_(truth[0],non_blocking=True)
            arrival=None
            if active:
                if packet_return:
                    received_at = torch.cuda.Event(enable_timing=True)
                    if not allow_capture:
                        with torch.cuda.stream(receive):
                            status=wait_value(receive.cuda_stream,ack.data_ptr(),L,0)
                            if status:raise RuntimeError(f'GPU receive wait failed: {status}')
                            received_at.record(receive)
                launch()
                outstanding.append(box)
                arrival=torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(receive):
                    receive.wait_event(box['event'])
                    arrival.record()
                if packet_return:
                    host_arrivals.append((begin,end,arrival))
                    if not allow_capture:
                        arrival=received_at
                with torch.cuda.stream(host_copy):
                    host_copy.wait_event(box['selected_event'])
                    host_routes[0].copy_(box['metadata'][0],non_blocking=True)
                    host_routes[1].copy_(box['metadata'][1],non_blocking=True)
            if prestage:
                with torch.cuda.device(1), torch.cuda.stream(kv_stream):
                    kv_stream.wait_event(box['event'])
                    peer_states=dict(box['early_taps'])
                    for n in native_taps:
                        if n in peer_states:
                            peer_states[n].record_stream(kv_stream)
                            continue
                        kv_stream.wait_event(state_v['native_event'])
                        src=cycle_taps[n]
                        dst=torch.empty_like(src,device='cuda:1')
                        copy_on(kv_stream,dst,src)
                        peer_states[n]=dst
                    rows=[peer_states[n] for n in native_taps]
                    inputs_copied=torch.cuda.Event()
                    inputs_copied.record(kv_stream)
                    def project(*hidden):
                        projected=prepare_prefix(draft,torch.cat(hidden,-1),L)
                        return torch.stack([x for layer in projected for x in layer])
                    projected=replay_stage(('stage_native_kv',L),project,*rows)
                    mailbox_key=('native_kv_mailbox',L)
                    if mailbox_key not in state_v:
                        if not allow_capture:raise RuntimeError('Missing preallocated KV mailbox')
                        state_v[mailbox_key]=torch.empty_like(projected,device='cuda:0')
                    staged_local=state_v[mailbox_key]
                    copy_on(kv_stream,staged_local,projected)
                    delivered=torch.cuda.Event()
                    delivered.record(kv_stream)
                with torch.cuda.stream(kv_receive):
                    kv_receive.wait_event(delivered)
                    # The slab beyond L is provisional. The graph can only see
                    # the accepted prefix; the next cycle overwrites rejected rows.
                    commit_key=('native_kv_commit',L)
                    if commit_key not in state_v:
                        if not allow_capture:raise RuntimeError('Missing KV commit graph')
                        commit=torch.cuda.CUDAGraph()
                        with torch.cuda.graph(commit,stream=kv_receive):
                            seq_graph.storage[:,:,:,L:L+width].copy_(staged_local)
                        state_v[commit_key]=commit
                    state_v[commit_key].replay()
                    kv_arrival=torch.cuda.Event(enable_timing=True)
                    kv_arrival.record(kv_receive)
                kv_timings.append((begin,end,kv_arrival))
            timings.append((begin,end,arrival))
            # Eight token IDs fit in one host decision. The sequential arm uses
            # the same pinned transfer and acceptance rule as the parallel arm.
            host_copy.synchronize()
            block_ids,verified_ids=host_tokens.tolist()
            accepted=next((j for j,(x,y) in enumerate(zip(block_ids[1:],verified_ids)) if x!=y),width-1)
            step=accepted+1
            correct=truth[:,accepted]
            suffix=block_ids[1:step]+[verified_ids[accepted]]
            cycles+=1;advance+=step
            for t in suffix:
                out.append(t)
                if t in stops or len(out)>=cap:break
            if len(out)>=cap or out[-1] in stops:break
            gap_starts.append((L,step))
            eligible_cycles+=1;eligible_advance+=step
            if refresh_fallback:
                # A masked B16 stock miss consumes a block-width ring of verified
                # hidden states. Only these last rows are refreshed when it misses.
                def advance_ring(previous, *accepted_taps):
                    new_context = torch.cat(accepted_taps, dim=-1)
                    return torch.cat((previous, new_context), dim=1)[:, -width:].contiguous()
                accepted_taps = [verified.hidden_states[t][:, :step] for t in native_taps]
                ring = replay_stage(('fallback-ring', step), advance_ring, ring, *accepted_taps)
            elif prestage and not allow_capture:
                # Stock fallback will see all confirmed context in its cache.
                fresh=ctx[:,:0]
            else:
                fresh=extract_context_feature(verified.hidden_states,local.target_layer_ids)[:,:step].contiguous()
            if not refresh_fallback and (not prestage or allow_capture):
                ring=torch.cat((ring,fresh),dim=1)[:,-width:].contiguous()
            hit=False
            if active:
                positions,anchors=host_routes.tolist()
                index=next((j for j,(p,t) in enumerate(zip(positions,anchors))
                            if p==step and t==verified_ids[accepted]),None)
                hit=index is not None
                if hit:
                    if packet_return:
                        compute.wait_event(box['event'])
                    else:
                        compute.wait_event(box['event'])
                    i=index
                    tok=box['tokens'][i:i+1]
                    selected_peer=tuple(box[k][i:i+1] for k in ('logits','proposed','anchors'))
                    hits+=1
                hit_flags.append(hit)
                peer_kv=list(zip(projected[::2,:,:,:step].unbind(),projected[1::2,:,:,:step].unbind()))
                torch.cuda.default_stream(1).wait_event(delivered)
                if hit:
                    compute.wait_event(inputs_copied)
                    state_v['ids'].copy_(tok)
                    if packet_return:
                        tok=state_v['ids']
                    state_v['pos'].copy_((L+step+torch.arange(width,device='cuda:0'))[None])
                    start_next,end_next=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    start_next.record(compute)
                    state_v['graph'].replay()
                    end_next.record(compute)
                    prelaunched=(start_next,end_next)
            if prestage:
                if not hit:
                    compute.wait_event(kv_arrival)
                    fallback_input = ring if refresh_fallback else ctx[:,:0]
                    if refresh_fallback and allow_capture:
                        # Audit the displaced zero-row path before the stock refresh
                        # rewrites any of its committed KV. It only writes provisional
                        # draft rows at and after L+step.
                        legacy_tokens=seq_graph.run(ctx[:,:0],L+step,correct,True).clone()
                        before=seq_graph.storage[:,:,:,L+step-width:L+step].clone()
                    tok,conf,alt=local_draft(fallback_input,L+step,correct)
                    if allow_capture:
                        # Independent stock forward on the same committed prefix.
                        from headstart.runtime.two_gpu.peer_draft import FixedCache
                        for dev in (0,1):torch.cuda.synchronize(dev)
                        if 'fallback_oracle' not in state_v:
                            state_v['fallback_oracle']=SequentialDraftGraphs(local,target.get_input_embeddings(),target.get_output_embeddings(),seq_graph.storage.size(3))
                        trial=state_v['fallback_oracle']
                        trial.storage[:,:,:,:L].copy_(seq_graph.storage[:,:,:,:L])
                        at=L+step
                        positions=torch.arange(at-ring.size(1),at+body_rows,device=correct.device)
                        mask=(trial.slots<at+body_rows)[None,None,None,:].expand(1,1,body_rows,-1)
                        native_block=correct.new_full((1,body_rows),local.mask_token_id)
                        native_block[:,0].copy_(correct)
                        native_tokens,_=propose(local,trial.embed,trial.head,native_block,positions[None],ring,FixedCache(trial.banks,positions),mask)
                        native_result=torch.cat((native_block[:,:1],native_tokens),dim=1)
                        if not torch.equal(tok,native_result):
                            raise ValueError(f'{fallback_policy} changed stock fallback tokens at position {L}')
                        if refresh_fallback and not torch.equal(legacy_tokens,native_result):
                            after=trial.storage[:,:,:,at-width:at]
                            print('legacy zero-row mismatch', json.dumps(dict(
                                pair=pair, suite=suite, prompt=prompt_index, arm=arm, start=L, step=step,
                                zero_row=legacy_tokens.tolist(), stock=native_result.tolist(),
                                changed_kv_values=int((before!=after).sum()),
                                max_abs_kv_difference=float((before.float()-after.float()).abs().max()))),flush=True)
                    if not refresh_fallback:miss_kv_rows_reused+=step
                else:
                    hit_kv_rows_reused+=step
            else:
                tok,conf,alt=local_draft(ring,L+step,correct)
            L+=step
        for dev in (0,1):torch.cuda.synchronize(dev)
        seconds=perf_counter()-start_time
        verify=[b.elapsed_time(e) for b,e,_ in timings]
        deltas=[b.elapsed_time(a)-b.elapsed_time(e) for b,e,a in timings[:-1] if a is not None]
        kv_deltas=[b.elapsed_time(a)-b.elapsed_time(e) for b,e,a in kv_timings[:-1]]
        assert len(hit_flags)==len(deltas)
        if prestage:assert len(kv_deltas)==len(hit_flags)
        if not allow_capture:
            assert seq_graph.replays-replay_start==1+eligible_cycles-hits and len(seq_graph.graphs)==shape_start
        gaps=[current[1].elapsed_time(following[0]) for current,following in zip(timings,timings[1:])]
        if active:
            assert len(gaps)==len(hit_flags)
        clocks=state_v['split_prefix',arm][2] if split else None
        tail_parts=[a.elapsed_time(b) for a,b in zip(clocks,clocks[1:])] if clocks else []
        markov_to_return = [box['post_markov'].elapsed_time(box['event'])
                            for box in outstanding[:-1] if 'post_markov' in box]
        if active and pair.endswith('dspark'):
            assert len(markov_to_return) == len(deltas)
        if packet_return:
            return dict(calibrated_prefix=False,fifth_context_layer=None,early_markov_packet=False,direct_tap=direct_tap and active,host_packet_delta_ms=[b.elapsed_time(a)-b.elapsed_time(e) for b,e,a in host_arrivals[:-1]] if active else [],
                        first_layer_token_table=False,fallback_policy=fallback_policy,post_markov_to_peer_dma_complete_ms=markov_to_return,
                        post_markov_minus_verifier_upper_bound_ms=[t-d for t,d in zip(deltas,markov_to_return)],
                        probe_layer=probe_layer,trained_probe_layer=trained_probe_layer,forecast_probe=forecast_probe,native_last_context=native_taps[-1],
                        final_cycle_tail_stage_ms=tail_parts,tail_input_wait_ms=[entry['tail_timing'][0].elapsed_time(entry['tail_timing'][2]) for entry in outstanding[:-1] if 'tail_timing' in entry],tail_to_return_ms=[entry['tail_timing'][2].elapsed_time(entry['event']) for entry in outstanding[:-1] if 'tail_timing' in entry],cache_policy='fixed-2048',local_key_slots=2048+2*width,peer_prefix_slots=2048,max_new_tokens=cap,local_draft_graph_ms=[b.elapsed_time(e) for b,e in (seq_graph.replay_events or [])],prefill_graph_ms=pf_start.elapsed_time(pf_end),context_layer=context_limit,late_context_layer=late_tap if hybrid else None,late_draft_layers=2 if hybrid else 0,tail_context_fit=tail_fit_id if active else None,tail_fit_scale=1. if active and tail_weight is not None else 0.,early_context_fit=fit_id if split else None,context_point='pre_mlp' if mid_layer else 'layer_output',gap_starts=gap_starts,between_verifier_ms=gaps,hit_flags=hit_flags,prefill_graph_replays=1, local_draft_graph_replays=seq_graph.replays-replay_start, miss_graph_replays=(seq_graph.replays-replay_start-1 if active else 0), local_draft_new_graphs=len(seq_graph.graphs)-shape_start, baseline_mode='sequential-drafter-and-verifier-graphs',
                        sequential_draft_replays=0 if active else seq_graph.replays-replay_start,
                        sequential_draft_new_graphs=0 if active else len(seq_graph.graphs)-shape_start,
                        miss_kv_arrival_minus_decision_ms=[t for t,hit in zip(kv_deltas,hit_flags) if not hit],hit_arrival_minus_decision_ms=[t for t,hit in zip(deltas,hit_flags) if hit],miss_kv_rows_reused=miss_kv_rows_reused,hit_kv_rows_reused=hit_kv_rows_reused,seconds=seconds,ids=out,cycles=cycles,reused=hits,verified_advance=advance,
                        eligible_cycles=eligible_cycles,eligible_advance=eligible_advance,
                        verifier_ms=verify,arrival_minus_decision_ms=deltas)
        else:
            return dict(verified_bias_half_life_tokens=None,first_context_layer=first_tap if active else None,fifth_context_layer=None,native_fifth_layer=None,calibrated_prefix=False,first_layer_token_table=False,fallback_policy=fallback_policy,post_markov_to_peer_dma_complete_ms=markov_to_return,
                        post_markov_minus_verifier_upper_bound_ms=[t-d for t,d in zip(deltas,markov_to_return)],
                        probe_layer=probe_layer,trained_probe_layer=trained_probe_layer,forecast_probe=forecast_probe,native_last_context=native_taps[-1],
                        final_cycle_tail_stage_ms=tail_parts,tail_input_wait_ms=[entry['tail_timing'][0].elapsed_time(entry['tail_timing'][2]) for entry in outstanding[:-1] if 'tail_timing' in entry],tail_to_return_ms=[entry['tail_timing'][2].elapsed_time(entry['event']) for entry in outstanding[:-1] if 'tail_timing' in entry],cache_policy='fixed-2048',local_key_slots=2048+2*width,peer_prefix_slots=2048,max_new_tokens=cap,local_draft_graph_ms=[b.elapsed_time(e) for b,e in (seq_graph.replay_events or [])],prefill_graph_ms=pf_start.elapsed_time(pf_end),context_layer=context_limit,late_context_layer=late_tap if hybrid else None,late_draft_layers=2 if hybrid else 0,tail_context_fit=tail_fit_id if active else None,tail_fit_scale=tail_scale if active else 0.,early_context_fit=fit_id if split else None,context_point='pre_mlp' if mid_layer else 'layer_output',gap_starts=gap_starts,between_verifier_ms=gaps,hit_flags=hit_flags,prefill_graph_replays=1, local_draft_graph_replays=seq_graph.replays-replay_start, miss_graph_replays=(seq_graph.replays-replay_start-1 if active else 0), local_draft_new_graphs=len(seq_graph.graphs)-shape_start, baseline_mode='sequential-drafter-and-verifier-graphs',
                        sequential_draft_replays=0 if active else seq_graph.replays-replay_start,
                        sequential_draft_new_graphs=0 if active else len(seq_graph.graphs)-shape_start,
                        miss_kv_arrival_minus_decision_ms=[t for t,hit in zip(kv_deltas,hit_flags) if not hit],hit_arrival_minus_decision_ms=[t for t,hit in zip(deltas,hit_flags) if hit],miss_kv_rows_reused=miss_kv_rows_reused,hit_kv_rows_reused=hit_kv_rows_reused,seconds=seconds,ids=out,cycles=cycles,reused=hits,verified_advance=advance,
                        eligible_cycles=eligible_cycles,eligible_advance=eligible_advance,
                        verifier_ms=verify,arrival_minus_decision_ms=deltas)
    run_benchmark(pair, target, stops, generate, verifier_graphs)


if __name__ == '__main__':
    main()
