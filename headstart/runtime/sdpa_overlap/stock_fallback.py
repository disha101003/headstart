"""Prepare and update native KV for the stock fallback drafter."""
import torch
import triton
import triton.language as tl
from headstart.runtime.preparation.kv_cache import aten_mean_square_128
from torch.nn import functional as F
from contextlib import nullcontext
from headstart.runtime.decoding import parallel_cycle as adaptive_fused
from pathlib import Path
import json
from headstart.runtime.decoding.context_kv import confirmed_context
from headstart.runtime.decoding.sequential import build as build_sequential


@triton.jit
def _store(KEYS,VALS,W,C,S,POS,CACHE,LAYERS:tl.constexpr,HEADS:tl.constexpr,
           D:tl.constexpr,CAP:tl.constexpr,EPS:tl.constexpr,CS:tl.constexpr,SS:tl.constexpr):
    row,layer,head=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    col=tl.arange(0,D)
    offset=(row*HEADS+head)*D+col
    for i in tl.static_range(LAYERS):
        if layer==i:
            k=tl.load(KEYS[i]+offset).to(tl.float32)
            v=tl.load(VALS[i]+offset)
            scale=tl.rsqrt(aten_mean_square_128(k)+EPS)
            scaled=(k*scale).to(tl.bfloat16).to(tl.float32)
            k=(scaled*tl.load(W+i*D+col).to(tl.float32)).to(W.dtype.element_ty).to(tl.float32)
            other=tl.gather(k,(col+D//2)%D,0)
            other=tl.where(col<D//2,-other,other)
            left=k*tl.load(C+row*CS+col).to(tl.float32)
            right=other*tl.load(S+row*SS+col).to(tl.float32)
            if W.dtype.element_ty==tl.bfloat16 and C.dtype.element_ty==tl.bfloat16:
                left=left.to(tl.bfloat16).to(tl.float32)
                right=right.to(tl.bfloat16).to(tl.float32)
            slot=tl.load(POS+row)
            addr=((2*i*HEADS+head)*CAP+slot.to(tl.int64))*D+col
            tl.store(CACHE+addr,left+right)
            tl.store(CACHE+addr+HEADS*CAP*D,v)


def writer(native, cache, evidence):
    base=native.model.base
    attn=tuple(layer.self_attn for layer in base.body)
    heads,capacity,d=cache.shape[1:]
    norms=torch.stack([a.k_norm.weight for a in attn])
    eps=attn[0].k_norm.variance_epsilon
    assert cache.is_contiguous() and d==128 and all(a.k_norm.variance_epsilon==eps for a in attn)
    assert cache.shape[0]==len(attn)*2 and norms.shape==(len(attn),d)
    def write(rows,pos):
        n=rows.shape[1]
        assert rows.dtype==cache.dtype==torch.bfloat16 and pos.shape==(1,n) and pos.is_contiguous()
        cs,sn=base.rotary_emb(rows,pos)
        keys, vals = [], []
        for a in attn:
            k = a.k_proj(rows)
            v = a.v_proj(rows)
            assert k.is_contiguous() and v.is_contiguous()
            keys.append(k)
            vals.append(v)
        _store[(n,len(attn),heads)](tuple(keys),tuple(vals),norms,cs,sn,pos,cache,
            len(attn),heads,d,capacity,eps,cs.stride(1),sn.stride(1),
            num_warps=1,enable_fp_fusion=False)
        if torch.cuda.is_current_stream_capturing():
            evidence['packed_cache_captured']=True
        elif evidence['packed_cache_rows_checked']<3*native.Bk:
            expected=native.projector(rows,pos)
            for plane,(dst,ref) in enumerate(zip(native.context_kv,expected,strict=True)):
                actual=dst.index_select(2,pos[0]).view(torch.int16)
                original=ref.to(dst.dtype).contiguous().view(torch.int16)
                assert torch.equal(actual,original),('rawkv',plane,int((actual!=original).sum()))
            evidence['packed_cache_rows_checked']+=n
    evidence.update(native_direct_write=True,cache_projection='stock per-layer',
                    native_kv_epilogue='rawkv',byte_validation='uint16 across every K and V plane')
    return write


def direct_writer(native, pack, evidence):
    from headstart.runtime.preparation.kv_cache import _context_into_cache

    base=native.model.base
    norms=[layer.self_attn.k_norm for layer in base.body]
    weights=torch.stack([n.weight.detach() for n in norms]).contiguous()
    epsilon=norms[0].variance_epsilon
    batch,heads,capacity,width=native.context_kv[0].shape
    assert batch==1 and width==128 and all(n.variance_epsilon==epsilon for n in norms)
    # The sequential miss reads native.context_kv. Give its existing layout
    # contiguous storage so one launch can address every layer and head.
    cache=torch.stack(native.context_kv).reshape(len(norms),2,heads,capacity,width)
    native.context_kv=tuple(x.unsqueeze(0) for x in cache.flatten(0,1).unbind())
    evidence['native_direct_write']=True
    def write(rows,pos):
        projected=F.linear(rows,pack.weight)
        cos,sin=base.rotary_emb(rows,pos)
        _context_into_cache[(rows.shape[1],len(norms),heads)](
            projected,weights,cos,sin,pos,cache,len(norms),heads,width,capacity,epsilon,
            cos.stride(1),sin.stride(1),-1,True,num_warps=1,enable_fp_fusion=False)
        if torch.cuda.is_current_stream_capturing():
            evidence['packed_cache_captured']=True
        elif evidence['packed_cache_rows_checked']<3*native.Bk:
            ref=native.projector(rows,pos)
            for dst,expected in zip(native.context_kv,ref,strict=True):
                actual=dst.index_select(2,pos[0])
                assert torch.equal(actual,expected.to(dst.dtype)), 'Direct KV write differs from stock bytes'
            evidence['packed_cache_rows_checked']+=rows.shape[1]
    return write


def per_layer_writer(native, evidence):
    """Give the stock per-layer projections a contiguous cache for the raw KV epilogue."""

    batch, heads, capacity, width = native.context_kv[0].shape
    assert batch == 1 and width == 128
    cache = torch.stack(native.context_kv).reshape(-1, heads, capacity, width)
    native.context_kv = tuple(plane.unsqueeze(0) for plane in cache.unbind())
    return writer(native, cache, evidence)


def prepare_at_native_tap(run, layer_ids, features, stage, finish, share_confirmed, evidence,
                          *, original_select, stock_hit_writer, stock_history):
    taps = tuple(i + 1 for i in layer_ids)
    last = max(taps)
    layers = run.target.model.layers
    # The last hidden-state entry is final-normalized, unlike a decoder layer hook.
    assert 0 < min(taps) <= last < len(layers) and len(set(taps)) == len(taps)
    assert run.stream is not None and run.green_split.body_sms == 64 and run.route_writes_state
    tap_states = {}
    prepared = None
    keepalive = []
    done = torch.cuda.Event()
    evidence.update(setup_taps=taps, setup_tap_checked=False, setup_captured_on_draft_stream=False,
                    deferred_hit_kv=stock_hit_writer is not None)
    before_prefill = run.runner.prefill
    if stock_hit_writer is not None:
        previous_hit = torch.zeros((), dtype=torch.bool, device=run.device)
        previous_positions = torch.zeros((1, run.Bk), dtype=torch.long, device=run.device)
        previous_state = run._state
        run._state = lambda: [*previous_state(), previous_hit, previous_positions]

        def select(which, needed):
            original_select(which, needed)
            previous_hit.copy_(needed.reshape(()))
            previous_positions.copy_(prepared[1])

        run._select_next = select

    def prefill(ids, pos):
        assert prepared is None and not tap_states
        if stock_hit_writer is not None:
            previous_hit.zero_()
        return before_prefill(ids, pos)

    run.runner.prefill = prefill

    def observe(layer):
        def hook(module, args, output):
            nonlocal prepared
            if not run.armed:
                return
            tap_states[layer] = output[0] if isinstance(output, tuple) else output
            if layer != last:
                return
            assert len(tap_states) == len(taps) and prepared is None
            verifier = torch.cuda.current_stream(run.device)
            side = run.stream
            if side is not None:
                side.wait_stream(verifier)
            with torch.cuda.stream(side) if side is not None else nullcontext():
                # Hold these main-stream allocations through the explicit stream join.
                keepalive.extend(tap_states.values())
                if stock_hit_writer is not None:
                    # On a hit the previous cycle skipped the native body. Finish its
                    # native KV writes before overwriting any overlapping history rows.
                    def update_previous_hit():
                        previous_rows = stock_history.index_select(1, previous_positions[0])
                        stock_hit_writer(previous_rows, previous_positions)
                    run._conditional(previous_hit, update_previous_hit)
                pos = (run.start + run.ar)[None]
                rows = features(tap_states)
                stage(rows,pos)
                prepared = rows, pos
                if side is not None:
                    done.record(side)
                    if torch.cuda.is_current_stream_capturing():
                        evidence['setup_captured_on_draft_stream'] = True
            tap_states.clear()
        return hook

    for tap in taps:
        run.handles.append(layers[tap-1].register_forward_hook(observe(tap)))

    # The verifier's ordinary confirmed-context call occurs after its vocabulary
    # readout. It is the first main-stream consumer for the shared-feature case.
    original_confirmed = adaptive_fused.confirmed_context
    def confirmed(model, hidden, *args, **kwargs):
        if model is not run.model or prepared is None:
            return original_confirmed(model, hidden, *args, **kwargs)
        if share_confirmed or not evidence['setup_tap_checked']:
            if run.stream is not None:
                torch.cuda.current_stream(run.device).wait_event(done)
            if not evidence['setup_tap_checked']:
                assert not torch.cuda.is_current_stream_capturing()
                assert torch.equal(features(hidden), prepared[0]), 'Layer hooks differ from native target taps'
                if share_confirmed:
                    assert torch.equal(original_confirmed(model, hidden), prepared[0])
                evidence['setup_tap_checked'] = True
        if share_confirmed:
            return prepared[0]
        return original_confirmed(model, hidden, *args, **kwargs)
    adaptive_fused.confirmed_context = confirmed

    def finish_prepared(tokens, post, committed):
        nonlocal prepared
        assert prepared is not None
        if run.stream is not None:
            main = torch.cuda.current_stream(run.device)
            if not share_confirmed:
                main.wait_event(done)
            # Side-stream consumers in the next cycle wait on the main stream.
            # The result stays live through finish; all cross-stream uses are ordered.
        try:
            return finish(tokens, post, committed)
        finally:
            prepared = None
            keepalive.clear()
    run._finish_cycle = finish_prepared


def install(run, pair, cfg, capacity, destination, *, early_setup=False):
    import os
    assert run.graph is None and run.conditional_fallback and run.route_writes_state
    native, _, checkpoint = build_sequential(pair, run.target, capacity, [])
    assert Path(checkpoint).resolve() == Path(cfg['native']).resolve()
    assert native.Bk == run.Bk
    original_initial = adaptive_fused.initial_draft
    original_state = run._state
    original_select = run._select_next
    original_finish = run._finish_cycle
    original_prefill = run.runner.prefill
    evidence = dict(checkpoint=str(checkpoint), block_size=run.Bk, captured_fresh=False,
                    independent_native_cache=True)
    prompt_features = None
    verified = None
    share_confirmed = False
    if hasattr(native, 'draft'):
        from dflash.model import extract_context_feature
        stock = native.draft
        model = stock.model
        assert model.config._attn_implementation == 'sdpa'
        assert stock.target is run.target
        evidence['implementation'] = 'DFlashDraftGraph._run'
        raw = torch.empty((1, capacity + 2*run.Bk, model.fc.in_features),
                          device=run.device, dtype=model.fc.weight.dtype)
        ctx = torch.empty_like(raw[:, :run.Bk])
        ids, positions, limit = native.dids, native.dpos, native.limit
        original_logits = model.compute_logits
        logits = None

        def readout(*args):
            nonlocal logits
            logits = original_logits(*args)
            return logits

        model.compute_logits = readout
        from headstart.runtime.preparation.kv_cache import _context_into_cache
        cache_backing = None
        kw = torch.stack([layer.self_attn.k_norm.weight.detach() for layer in model.layers]).contiguous()
        eps = model.layers[0].self_attn.k_norm.variance_epsilon
        wkv = torch.cat([proj.weight.detach() for layer in model.layers
                         for proj in (layer.self_attn.k_proj, layer.self_attn.v_proj)]).contiguous()

        def bind_cache():
            nonlocal cache_backing
            if cache_backing is None:
                native_layers=stock.cache.layers
                seq=[v for l in native_layers for v in (l.keys,l.values)]
                cache_backing=torch.stack(seq).contiguous()
                for i,l in enumerate(native_layers):
                    l.keys=cache_backing[2*i][:,:,:seq[2*i].shape[-2]]
                    l.values=cache_backing[2*i+1][:,:,:seq[2*i+1].shape[-2]]
                assert cache_backing.shape[-1]==128

        def features(hidden):
            return extract_context_feature(hidden, model.target_layer_ids)

        def initial(anchor, start, length):
            ids[:, 0].copy_(anchor)
            stock.reset(prompt_features)
            stock.draft(ids, length)
            assert stock.cursor._bind()
            bind_cache()
            raw[:, :length].copy_(prompt_features)
            return logits

        def fresh(anchor, start):
            ctx.copy_(raw.index_select(1, start - run.Bk + run.ar))
            ids[:, 0].copy_(anchor)
            positions.copy_((start - run.Bk + native.ar2)[None])
            limit.copy_((start + run.Bk)[0])
            stock.cursor._shared.copy_((start - run.Bk).expand_as(stock.cursor._shared))
            stock._run(ctx, ids, positions, limit)
            return logits

        def project_committed(rows, pos):
            # A reuse hit skips the entire draft body. Populate only native context
            # KV, so a later miss can read every committed row before its B-row tail.
            hidden = model.hidden_norm(model.fc(rows))
            cos, sin = model.rotary_emb(hidden, pos)
            proj=torch.nn.functional.linear(hidden,wkv)
            _context_into_cache[(rows.shape[1],len(model.layers),cache_backing.shape[-3])](
                proj,kw,cos,sin,pos,cache_backing,len(model.layers),cache_backing.shape[-3],128,
                cache_backing.shape[-2],eps,cos.stride(1),sin.stride(1),-1,True,
                num_warps=1,enable_fp_fusion=False)

        def stage(rows, pos):
            raw.index_copy_(1, pos[0], rows)

        def select(which, needed):
            original_select(which, needed)
            rows, pos = verified
            run._conditional(needed, lambda: project_committed(rows, pos))

        run._select_next = select

        def native_state():
            return [raw, stock.cursor._shared,
                    *(t for layer in stock.cache.layers for t in (layer.keys, layer.values))]

        def validate_cache(length):
            # Compare a reuse-hit KV update against the actual sequential model
            # on exactly the same B confirmed rows; restore the prompt cache.
            if 'cache_rows_checked' in evidence:
                return
            b = run.Bk
            pos = run.positions[:, length-b:length]
            saved = [t[:, :, length-b:length+b].clone() for layer in stock.cache.layers
                     for t in (layer.keys, layer.values)]
            fresh(run.anchor, run.start)
            expected = [t[:, :, length-b:length].clone() for layer in stock.cache.layers
                        for t in (layer.keys, layer.values)]
            project_committed(raw[:, length-b:length], pos)
            for i, t in enumerate(t for layer in stock.cache.layers for t in (layer.keys, layer.values)):
                assert torch.equal(t[:, :, length-b:length], expected[i]), 'Hit-cache differs from sequential KV'
                t[:, :, length-b:length+b].copy_(saved[i])
            stock.cursor.set(length+b)
            evidence['cache_rows_checked'] = b
    else:
        from headstart.runtime.decoding.parallel_cycle import GeneralizedCycle
        from headstart.runtime.decoding.parallel_cycle import AdaptiveFusedCycle
        assert native.native_mode and not native.static_draft_kv
        assert native._fresh.__func__ is GeneralizedCycle._fresh
        assert not native.direct_selection and not native.fused_proposals
        evidence['implementation'] = 'GeneralizedCycle._fresh'
        evidence['native_markov'] = 'dspark' in pair
        # Estimated context can change early proposals. Reuse the already-computed
        # true verifier context only if the two complete fusion operations agree.
        ab, nb = run.model.base, native.model.base
        if 'dspark' in pair:
            assert ab.native is not nb.native
            assert nb.native.sample_draft_tokens.__func__ is type(nb.native).sample_draft_tokens
        def same_module(a, b):
            x, y = a.state_dict(), b.state_dict()
            return (type(a) is type(b) and a.forward.__func__ is b.forward.__func__
                    and x.keys() == y.keys() and all(x[k].dtype == y[k].dtype
                    and torch.equal(x[k], y[k]) for k in x))
        share_confirmed = (
            all(not hasattr(m, 'confirmed_features')
                and getattr(m, 'context_scope', 'speculative_only') != 'entire_context'
                for m in (run.model, native.model))
            and tuple(ab.config.target_layer_ids) == tuple(nb.config.target_layer_ids)
            and ab.fuse_context.__func__ is nb.fuse_context.__func__
            and same_module(ab.fc, nb.fc) and same_module(ab.hidden_norm, nb.hidden_norm)
            and ab.hidden_norm.variance_epsilon == nb.hidden_norm.variance_epsilon
        )
        evidence['shared_identical_confirmed_features'] = share_confirmed

        label=os.environ.get('LM_VARIANT','')
        reuse_tail_context='-exacttailrows' in label
        if reuse_tail_context:
            assert early_setup and '-observedtail' in label
            assert hasattr(run.model,'confirmed_features') and not hasattr(native.model,'confirmed_features')
            assert tuple(ab.config.target_layer_ids)==tuple(nb.config.target_layer_ids)
            assert ab.fuse_context.__func__ is nb.fuse_context.__func__
            assert same_module(ab.fc,nb.fc) and same_module(ab.hidden_norm,nb.hidden_norm)
            assert ab.hidden_norm.variance_epsilon==nb.hidden_norm.variance_epsilon
            assert any(h.__name__=='finish_at_native_tap' for h in
                       run.target.model.layers[max(ab.config.target_layer_ids)]._forward_hooks.values())
            evidence.update(exact_tail_rows_checked=0,exact_tail_rows_captured=False)
        def features(hidden):
            # Only the tapped dictionary comes from the immediately preceding
            # speculative body. The post-verifier warmup check remains independent.
            if reuse_tail_context and isinstance(hidden,dict):
                # The registered tail produced these rows at the last native tap.
                # Its confirmed_features accessor joins the producing stream.
                rows=run.model.confirmed_features(hidden)
                if torch.cuda.is_current_stream_capturing():
                    evidence['exact_tail_rows_captured']=True
                elif evidence['exact_tail_rows_checked']<3*run.Bk:
                    assert torch.equal(rows,confirmed_context(native.model,hidden))
                    evidence['exact_tail_rows_checked']+=rows.size(1)
                return rows
            return confirmed_context(native.model, hidden)

        def initial(anchor, start, length):
            native.features[:, :length].copy_(prompt_features)
            pos = native.positions[:, :length]
            for target, value in zip(native.context_kv, native.projector(prompt_features, pos), strict=True):
                target[:, :, :length].copy_(value)
            return original_initial(native.model, anchor, start, run.Bk, prompt_features, pos)

        prepare_packed='-paircache' in os.environ.get('LM_VARIANT','')
        write_cache=None
        if prepare_packed:
            from headstart.runtime.decoding.context_kv import PackedContextProjector
            exact_scatter=pair in ('8b-dflash','8b-dspark','14b-dflash','14b-dspark')
            cache_projector=None if exact_scatter else PackedContextProjector(native.model.base)
            evidence['cache_projection']='stock per-layer' if exact_scatter else 'packed layers' 
            evidence.update(packed_cache_rows_checked=0,packed_cache_captured=False)
            if exact_scatter:
                assert 'rawkv' in label.split('-')
                write_cache = per_layer_writer(native, evidence)
            elif '-paircachewrite' in os.environ.get('LM_VARIANT',''):
                write_cache=direct_writer(native,cache_projector,evidence)
        def stage(rows, pos):
            native.features.index_copy_(1, pos[0], rows)
            if not prepare_packed:
                AdaptiveFusedCycle._commit_context(native, rows, pos)
                return
            if write_cache is not None:
                write_cache(rows,pos)
                return
            projected=cache_projector(rows,pos)
            if torch.cuda.is_current_stream_capturing():
                evidence['packed_cache_captured']=True
            elif evidence['packed_cache_rows_checked'] < 3*run.Bk:
                reference=native.projector(rows,pos)
                for cached,actual,stock_row in zip(native.context_kv,projected,reference,strict=True):
                    assert torch.equal(actual.to(cached.dtype),stock_row.to(cached.dtype)), 'Native KV reference mismatch'
                evidence['packed_cache_rows_checked']+=rows.shape[1]
            for cached,actual in zip(native.context_kv,projected,strict=True):
                cached.index_copy_(2,pos[0],actual.to(cached.dtype))

        def fresh(anchor, start):
            return native._fresh(anchor, start)

        def native_state():
            return [native.features, *native.context_kv]

        def validate_cache(length):
            pass

    def prefill(ids_in, pos):
        nonlocal prompt_features
        out = original_prefill(ids_in, pos)
        if not share_confirmed:
            prompt_features = features(out.hidden_states)
        return out

    def initial_dispatch(model, anchor, start, block, context, positions):
        nonlocal prompt_features
        assert model is run.model and block == run.Bk
        if share_confirmed:
            prompt_features = context
        proposal = initial(anchor, start, positions.shape[1])
        # Stock logits are a fresh tensor at every call, including the cache test.
        validate_cache(positions.shape[1])
        return proposal

    def observe_target(module, args, output):
        nonlocal verified
        if run.armed:
            verified = (output.hidden_states, None)

    def finish(tokens, post, committed):
        nonlocal verified
        if share_confirmed:
            rows = committed
        else:
            hidden, marker = verified
            assert marker is None, 'Missing native taps from current verifier invocation'
            rows = features(hidden)
        pos = (run.start + run.ar)[None]
        verified = (rows, pos)
        stage(rows, pos)
        return original_finish(tokens, post, committed)

    def fallback(needed):
        def draft():
            # Keep the parallel path's confirmed-context cache synchronized.
            run._refresh_context()
            result = fresh(run.anchor, run.start)
            run._store_next_logits(result)
        if torch.cuda.is_current_stream_capturing():
            evidence['captured_fresh'] = True
        run._conditional(needed, draft)

    if not share_confirmed and not early_setup:
        run.target.register_forward_hook(observe_target)
    run.runner.prefill = prefill
    run._finish_cycle = finish
    run._fallback_if_needed = fallback
    run._fresh = fresh
    run._state = lambda: [*original_state(), *native_state()]
    adaptive_fused.initial_draft = initial_dispatch
    if early_setup:
        stock_graph = hasattr(native, 'draft')
        taps = native.draft.model.target_layer_ids if stock_graph else native.model.base.config.target_layer_ids
        if not stock_graph:
            assert not hasattr(native.model, 'confirmed_features')
            assert getattr(native.model, 'context_scope', 'speculative_only') != 'entire_context'
        prepare_at_native_tap(run, taps, features, stage, original_finish, share_confirmed, evidence,
                              original_select=original_select,
                              stock_hit_writer=project_committed if stock_graph else None,
                              stock_history=raw if stock_graph else None)

    def finalize():
        if 'exact_tail_rows_checked' in evidence:
            assert evidence['exact_tail_rows_captured'] and evidence['exact_tail_rows_checked']>=run.Bk
        assert evidence['captured_fresh']
        if early_setup:
            assert evidence['setup_tap_checked'] and evidence['setup_captured_on_draft_stream']
        if hasattr(native, 'draft'):
            assert evidence['cache_rows_checked'] == run.Bk
        (destination/'native-fallback-audit.json').write_text(json.dumps(evidence, indent=2)+'\n')

    return evidence, finalize
