"""Maintain drafter KV and resume the final draft layers with verified context."""
import hashlib
import json
from pathlib import Path
from types import FunctionType, MethodType
import torch
import triton
import triton.language as tl
from torch.nn import functional as F
from contextlib import nullcontext


@triton.jit
def _add_rn(a, b):
    # Pin each FP32 rounding boundary in the ATen MeanOps reduction.
    return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f",
                                     [a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def aten_mean_square_128(x):
    # The profiled contiguous FP32 ATen mean uses 32 lanes with four
    # consecutive elements per lane. Reduce.cuh accumulates those four in
    # order, then performs downward shuffles at offsets 16, 8, 4, 2, 1.
    lane = tl.arange(0, 32)
    squares = x * x
    subtotal = tl.gather(squares, 4 * lane, 0)
    for offset in tl.static_range(1, 4):
        subtotal = _add_rn(subtotal, tl.gather(squares, 4 * lane + offset, 0))
    for shift in tl.static_range(5):
        other = tl.gather(subtotal, (lane + (16 >> shift)) % 32, 0)
        subtotal = _add_rn(subtotal, other)
    return tl.sum(tl.where(lane == 0, subtotal, 0.0), axis=0) * (1.0 / 128.0)


def audit_commit_kernel(kernel, device, path):
    """Exercise ordinary and end-of-capacity writes on real GPU storage."""
    checks=[]
    for start in (0,14):
        buffers=tuple(torch.zeros(1,2,32,128,device=device,dtype=torch.bfloat16)
                      for _ in range(10))
        for index,buffer in enumerate(buffers):
            values=torch.arange(8*128,device=device,dtype=torch.float32).reshape(1,1,8,128)%97+index
            buffer[:,:,16:24].copy_(values)
        sources=tuple(buffer[:,:,16:24] for buffer in buffers)
        positions=torch.arange(start,start+8,device=device)[None]
        expected=tuple(buffer.clone() for buffer in buffers)
        live=positions[0]<16
        for dest,value in zip(expected,sources):
            dest.index_copy_(2,positions[0][live],value[:,:,live])
        kernel[(10,2,8)](buffers,sources,positions,buffers[0].stride(1),
            tuple(t.stride(1) for t in sources),tuple(t.stride(2) for t in sources),128,10,16)
        differences=sum(int((x!=y).sum()) for x,y in zip(buffers,expected))
        checks.append(dict(start=start,capacity=16,differences=differences))
        path.write_text(json.dumps(checks,indent=2)+'\n')
        assert differences==0, 'Private-source commit failed its GPU boundary check'


@triton.jit
def _context_into_cache(P, W, C, S, POS, KV, L: tl.constexpr, H: tl.constexpr,
                        D: tl.constexpr, CAP: tl.constexpr, EPS: tl.constexpr,
                        SC: tl.constexpr, SS: tl.constexpr, FIXED: tl.constexpr,
                        ATEN_ORDER: tl.constexpr = False):
    row, layer, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    col = tl.arange(0, D)
    src = ((row * L + layer) * 2 * H + head) * D + col
    key = tl.load(P + src).to(tl.float32)
    if ATEN_ORDER:
        tl.static_assert(D == 128)
        variance = aten_mean_square_128(key)
    else:
        variance = tl.sum(key * key, 0) / D
    scaled = (key * tl.rsqrt(variance + EPS)).to(P.dtype.element_ty)
    weight = tl.load(W + layer * D + col)
    key = (scaled.to(tl.float32) * weight.to(tl.float32)).to(W.dtype.element_ty).to(tl.float32)
    other = tl.gather(key, (col + D // 2) % D, 0)
    other = tl.where(col < D // 2, -other, other)
    left = key * tl.load(C + row * SC + col).to(tl.float32)
    right = other * tl.load(S + row * SS + col).to(tl.float32)
    if W.dtype.element_ty == tl.bfloat16 and C.dtype.element_ty == tl.bfloat16:
        left = left.to(tl.bfloat16).to(tl.float32)
        right = right.to(tl.bfloat16).to(tl.float32)
    if FIXED >= 0:
        slot = FIXED + row
    else:
        slot = tl.load(POS + row)
    dst = (((layer * 2 * H + head) * CAP + slot) * D) + col
    tl.store(KV + dst, left + right)
    tl.store(KV + dst + H * CAP * D, tl.load(P + src + H * D))



def install_private_writer(runner):
    """Add a private-extension writer to the pinned campaign runtime only.

    This does not replace its normal projection/commit path or drafter body.
    The kernel is from r-ylin/runtime/draft_context_cache.py; normalization
    follows that version's native DFlash reduction order.
    """
    program=runner.program.draft
    base=runner.model.base
    assert runner.graph is None and program.buffers is runner.context_kv
    assert program.projector is runner.projector and base.kind=='deepspec_dflash'
    norms=[layer.self_attn.k_norm for layer in base.body]
    weights=torch.stack([norm.weight.detach() for norm in norms]).contiguous()
    eps=norms[0].variance_epsilon
    batch,heads,capacity,width=runner.context_kv[0].shape
    assert batch==1 and width==128 and all(n.variance_epsilon==eps for n in norms)
    cache=torch.stack(runner.context_kv).reshape(len(norms),2,heads,capacity,width)
    runner.context_kv=tuple(t.unsqueeze(0) for t in cache.flatten(0,1).unbind())
    program.buffers=runner.context_kv
    def write(context,positions,start):
        assert start==program.capacity and context.shape[1]==runner.Bk
        packed=F.linear(context,program.projector.weight)
        cos,sin=base.rotary_emb(context,positions)
        assert packed.dtype==weights.dtype==cos.dtype==sin.dtype==torch.bfloat16
        assert positions.stride(-1)==cos.stride(-1)==sin.stride(-1)==1
        _context_into_cache[(context.shape[1],len(norms),heads)](
            packed,weights,cos,sin,positions,cache,len(norms),heads,width,capacity,
            eps,cos.stride(1),sin.stride(1),start,True,num_warps=1,enable_fp_fusion=False)
    program.write_extension=write
    return write


def install_dspark_private_writer(runner,audit_path):
    """Add a private-extension writer to the pinned campaign runtime only.

    This does not replace its normal projection/commit path or drafter body.
    The shared kernel uses ATen-ordered normalization. A first-use GPU audit
    requires exact agreement with DSpark's ordinary packed context projector.
    """
    program=runner.program.draft
    base=runner.model.base
    assert runner.graph is None and program.buffers is runner.context_kv
    assert program.projector is runner.projector and base.kind=='dspark'
    norms=[layer.self_attn.k_norm for layer in base.body]
    weights=torch.stack([norm.weight.detach() for norm in norms]).contiguous()
    eps=norms[0].variance_epsilon
    batch,heads,capacity,width=runner.context_kv[0].shape
    assert batch==1 and width==128 and all(n.variance_epsilon==eps for n in norms)
    cache=torch.stack(runner.context_kv).reshape(len(norms),2,heads,capacity,width)
    runner.context_kv=tuple(t.unsqueeze(0) for t in cache.flatten(0,1).unbind())
    program.buffers=runner.context_kv
    checked=False
    def write(context,positions,start):
        nonlocal checked
        auditing=not checked and not torch.cuda.is_current_stream_capturing()
        expected=program.projector(context,positions) if auditing else None
        assert start==program.capacity and context.shape[1]==runner.Bk
        packed=F.linear(context,program.projector.weight)
        cos,sin=base.rotary_emb(context,positions)
        assert packed.dtype==weights.dtype==cos.dtype==sin.dtype==torch.bfloat16
        assert positions.stride(-1)==cos.stride(-1)==sin.stride(-1)==1
        _context_into_cache[(context.shape[1],len(norms),heads)](
            packed,weights,cos,sin,positions,cache,len(norms),heads,width,capacity,
            eps,cos.stride(1),sin.stride(1),start,True,num_warps=1,enable_fp_fusion=False)
        if auditing:
            observed=[buffer[:,:,start:start+runner.Bk] for buffer in program.buffers]
            assert len(observed)==len(expected)==10
            differences=[int((x!=y.to(x.dtype)).sum()) for x,y in zip(observed,expected)]
            from headstart.checkpoint_io import write as save
            from pathlib import Path
            assert audit_path is not None
            save(Path(audit_path),dict(kind='dspark',context_rows=runner.Bk,
                kv_buffers=len(observed),differences=differences))
            assert not any(differences), 'DSpark native-context private KV mismatch'
            checked=True
    program.write_extension=write
    return write


def dflash_forward(self, context, mask, positions, start, position, anchors, *hidden_and_kv):
    from headstart.models.drafters.parallel import draft_attention_mask
    d, block = self.model.base, self.block_size
    hidden = hidden_and_kv[:len(self.taps)]
    features = dict(zip(self.taps, hidden))
    anchor_position = start[:, None] + position
    current = start + torch.arange(hidden[0].shape[1], device=context.device)[None]
    all_positions = torch.cat([positions, current], 1)
    valid = torch.cat([mask, torch.ones_like(current, dtype=torch.bool)], 1)
    visibility = (valid[:, None] & (all_positions[:, None] < anchor_position[:, :, None])
                  & (all_positions[:, None] >= anchor_position[:, :, None] - d.config.context_window))
    fresh_valid = visibility.any(1)[:, self.capacity:]
    fresh = self.model.early_context(features)
    context_length = self.capacity + block
    self.write_extension(torch.where(fresh_valid[..., None], fresh, 0.), current, self.capacity)
    batch, choices = anchors.shape
    rows = choices * block
    tokens = anchors.new_full((batch, choices, block), d.config.mask_token_id)
    tokens[:, :, 0] = anchors
    h = d.embed(tokens.reshape(batch, rows))
    span_positions = (anchor_position[:, :, None] + torch.arange(block, device=h.device)).reshape(batch, rows)
    reduced = visibility.any(1)
    if self.pack_mask is None:
        prefix = visibility.repeat_interleave(block, dim=1)[:, None]
        branch = torch.arange(rows, device=h.device) // block
        own = (branch[:, None] == branch[None, :])[None, None]
        full_visibility = torch.cat([prefix, own], -1)
        attention_mask = draft_attention_mask(reduced, rows, h, full_visibility)
    else:
        attention_mask = self.pack_mask(visibility, block, all_positions, span_positions)
    cos, sin = d.rotary_emb(h, span_positions)
    for i, layer in enumerate(d.body):
        scratch = self.buffers[2*i:2*i+2]
        pairs = tuple(t[:, :, :context_length] for t in scratch)
        h = layer(h, context, reduced, cos, sin, trust=None,
                  context_kv=pairs, attention_kv=scratch, attention_mask=attention_mask)
    h = h.reshape(batch, choices, block, -1)[:, :, 1:]
    return h if self.return_hidden else d.readout(h)


def generalized_forward(self, context, mask, positions, start, position, anchors, *hidden_and_kv):
    d = self.model.base
    hidden = hidden_and_kv[:len(self.taps)]
    anchor_position = start[:, None]+position
    current = start+torch.arange(8, device=context.device)[None]
    all_positions = torch.cat([positions, current], 1)
    valid = torch.cat([mask, torch.ones_like(current, dtype=torch.bool)], 1)
    visible = (valid[:, None] & (all_positions[:, None] < anchor_position[..., None])
               & (all_positions[:, None] >= anchor_position[..., None]-d.config.context_window))
    fresh = self.model.early_context(dict(zip(self.taps, hidden)))
    length = self.capacity+8
    self.write_extension(torch.where(visible.any(1)[:, self.capacity:, None], fresh, 0.), current, self.capacity)
    pairs = tuple((self.buffers[2*i][:, :, :length], self.buffers[2*i+1][:, :, :length])
                  for i in range(len(d.body)))
    return self.model.draft_choices(anchors, anchor_position, context, visible, all_positions,
                                   context_kv=pairs, attention_kv=self.buffers,
                                   return_hidden=self.return_hidden, pack_mask=self.pack_mask)


def rebind_body(wrapper, body):
    """Keep DSpark's exact unary wrapper; replace only its bound static body."""
    function=wrapper.__func__
    cells=dict(zip(function.__code__.co_freevars,function.__closure__))
    assert set(cells)=={'body','d'}
    def cell(value):
        return (lambda: value).__closure__[0]
    closure=tuple(cell(body) if name=='body' else cells[name] for name in function.__code__.co_freevars)
    clone=FunctionType(function.__code__,function.__globals__,function.__name__,function.__defaults__,closure)
    clone.__kwdefaults__=function.__kwdefaults__
    return MethodType(clone,wrapper.__self__)


@torch.inference_mode()
def install_direct_context(runner, *, private, audit_path):
    from headstart.runtime.decoding.context_kv import PackedContextProjector, StaticKVProgram
    from headstart.runtime.decoding.context_kv import StaticGeneralizedProgram

    program, projector, base = runner.program.draft, runner.projector, runner.model.base
    assert runner.graph is None and not getattr(runner,'native_mode',False)
    assert isinstance(projector, PackedContextProjector)
    assert program.projector is projector and program.buffers is runner.context_kv
    assert not hasattr(program, 'write_extension') and not hasattr(runner.model, 'confirmed_features')
    assert hasattr(runner, 'pending_context') and hasattr(runner, 'pending_positions')
    forward=program.forward
    wrapped=(forward.__func__.__module__=='headstart.runtime.decoding.dspark_readout' and
             forward.__func__.__qualname__=='enable_deferred_markov.<locals>.unary')
    if wrapped:
        assert base.kind=='dspark' and program.return_hidden and hasattr(runner,'selected_unary')
        cells=dict(zip(forward.__func__.__code__.co_freevars,forward.__func__.__closure__))
        assert set(cells)=={'body','d'} and cells['d'].cell_contents is base
        body=cells['body'].cell_contents
        assert body.__self__ is program and body.__func__ is StaticGeneralizedProgram.forward
    else:
        assert forward.__func__ in (StaticKVProgram.forward, StaticGeneralizedProgram.forward)
    norms = [layer.self_attn.k_norm for layer in base.body]
    weights = torch.stack([m.weight.detach() for m in norms]).contiguous()
    eps = norms[0].variance_epsilon
    batch, heads, capacity, width = runner.context_kv[0].shape
    assert batch == 1 and width == 128 and all(m.variance_epsilon == eps for m in norms)
    assert weights.dtype in (torch.bfloat16, torch.float32)
    assert all(x.shape == runner.context_kv[0].shape and x.dtype == torch.bfloat16 for x in runner.context_kv)

    def write_to(cache, context, positions, start=-1):
        packed = F.linear(context, projector.weight)
        cos, sin = base.rotary_emb(context, positions)
        assert packed.dtype == torch.bfloat16 and cos.dtype == sin.dtype
        assert cos.stride(-1) == sin.stride(-1) == positions.stride(-1) == 1
        _context_into_cache[(context.shape[1], len(norms), heads)](
            packed, weights, cos, sin, positions, cache, len(norms), heads, width,
            cache.shape[-2], eps, cos.stride(1), sin.stride(1), start, True,
            num_warps=1, enable_fp_fusion=False)

    # Real packed projection/norm weights; compare the whole cache, including
    # sentinel rows outside each write. This runs before graph capture/timing.
    generator = torch.Generator(device=runner.device).manual_seed(73019)
    rows, checks = runner.Bk, []
    small_capacity = 3*rows+4
    for name, fixed in [('scattered-commit', -1), ('last-row-commit', -1), ('private-extension', rows)]:
        context = torch.randn((1, rows, projector.weight.shape[1]), generator=generator,
                              device=runner.device, dtype=torch.bfloat16)
        positions = (torch.arange(small_capacity-rows, small_capacity, device=runner.device)
                     if name == 'last-row-commit' else 2*torch.arange(rows, device=runner.device))[None]
        cache = torch.full((len(norms), 2, heads, small_capacity, width), -19,
                           device=runner.device, dtype=torch.bfloat16)
        expected = cache.clone()
        projected = projector(context, positions)
        assert len(projected) == 2*len(norms)
        slots = positions[0] if fixed < 0 else torch.arange(fixed, fixed+rows, device=runner.device)
        for destination, value in zip(expected.flatten(0, 1), projected):
            destination.index_copy_(1, slots, value[0].to(destination.dtype))
        write_to(cache, context, positions, fixed)
        differences = [int((a != b).sum()) for a, b in zip(cache.flatten(0, 1), expected.flatten(0, 1))]
        checks.append(dict(case=name, kv_buffers=len(differences), differences=differences))
    source = Path(__file__)
    result = dict(passed=not any(n for c in checks for n in c['differences']), cases=checks,
                  private_extension=private, norm_order='ATen-128', deferred_markov_wrapper_preserved=wrapped,
                  sources={source.name: hashlib.sha256(source.read_bytes()).hexdigest()})
    Path(audit_path).write_text(json.dumps(result, indent=2)+'\n')
    assert result['passed'], 'Direct context KV differs from the current projector; do not accept timings'

    cache = torch.stack(runner.context_kv).reshape(len(norms), 2, heads, capacity, width)
    runner.context_kv = tuple(t.unsqueeze(0) for t in cache.flatten(0, 1).unbind())
    program.buffers = runner.context_kv

    def write(context, positions, start=-1):
        write_to(cache, context, positions, start)

    def refresh(self):
        write(self.pending_context, self.pending_positions)
        self.context_pending.fill_(False)

    runner._refresh_context = MethodType(refresh, runner)
    if private:
        program.write_extension = write
        function = generalized_forward if isinstance(program, StaticGeneralizedProgram) else dflash_forward
        replacement=MethodType(function, program)
        program.forward = rebind_body(forward,replacement) if wrapped else replacement


@triton.jit
def _branch_embed(A, POS, W, OUT, IDS, MASK: tl.constexpr, ROWS: tl.constexpr,
                  D: tl.constexpr, SCALE: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    ix = tl.program_id(1) * TILE + tl.arange(0, TILE)
    branch, offset = row // ROWS, row % ROWS
    token = tl.where(offset == 0, tl.load(A + branch), MASK)
    emb = tl.load(W + token * D + ix, ix < D, 0).to(tl.float32)
    tl.store(OUT + row * D + ix, emb * SCALE, ix < D)
    if tl.program_id(1) == 0:
        tl.store(IDS + row, tl.load(POS + branch) + offset)


def branch_embedding(anchors, positions, rows, mask_id, weight, scale=1.):
    if anchors.shape[0]!=1 or anchors.shape!=positions.shape or not weight.is_contiguous():
        raise ValueError('Expected batch-one packed branches and a dense embedding')
    count, width = anchors.numel()*rows, weight.shape[1]
    h = weight.new_empty((1,count,width))
    pos = positions.new_empty((1,count))
    _branch_embed[(count,triton.cdiv(width,512))](anchors.contiguous(),positions.contiguous(),
        weight,h,pos,mask_id,rows,width,float(scale),512)
    return h,pos


def finish_draft_layer(layer, h, delta, next_layer):
    from headstart.runtime.decoding.fused_draft_dispatch import drafter_residual_norm
    residual, normed = drafter_residual_norm(h,delta,layer.post_attention_layernorm)
    mlp = layer.mlp(normed)
    if next_layer is None:
        return residual+mlp,None
    return drafter_residual_norm(residual,mlp,next_layer.input_layernorm)


@triton.jit
def _commit_rows(DEST,NEW,POSITIONS,DEST_H:tl.constexpr,H_STRIDES:tl.constexpr,R_STRIDES:tl.constexpr,
                 WIDTH:tl.constexpr,COUNT:tl.constexpr,LIMIT:tl.constexpr=0):
    pair,head,row=tl.program_id(0),tl.program_id(1),tl.program_id(2)
    col=tl.arange(0,WIDTH)
    position=tl.load(POSITIONS+row)
    for i in tl.static_range(COUNT):
        if pair==i:
            value=tl.load(NEW[i]+head*H_STRIDES[i]+row*R_STRIDES[i]+col)
            # Extension slots are also NEW when direct writes are enabled.
            # Terminal padded rows must not overwrite another program's source.
            tl.store(DEST[i]+head*DEST_H+position.to(tl.int64)*WIDTH+col,value,
                     (position<LIMIT) if LIMIT>0 else True)


def install(runner, early_layers, *, use_native=True, share_commit=False, direct_extension=False,
            finish_delay=0, audit_path=None):
    """Start early layers at the probe and finish the remaining layers at the native context tap."""
    model=runner.model
    base=model.base
    program=runner.program.draft
    native_taps=[tap+1 for tap in base.config.target_layer_ids]
    assert base.kind in ('deepspec_dflash', 'dspark') and runner.Bk==8 and runner.graph is None
    dspark = base.kind == 'dspark'
    if dspark:
        assert hasattr(runner,'selected_unary') and program.return_hidden
        assert len(base.body)==5 and base.body_rows==7
        assert base.native.markov_head.markov_head_type=='vanilla'
        assert all(layer.self_attn.sliding_window is None for layer in base.native.layers)
        assert all(layer.attention_conv is None and layer.mlp_conv is None for layer in base.body)
        from headstart.runtime.decoding.context_kv import StaticGeneralizedProgram
        assert isinstance(program,StaticGeneralizedProgram)
        # The installed deferred-Markov wrapper expects an immediate hidden tensor.
        # Restore the static program: finish() will supply unary logits later.
        program.return_hidden=False
        program.forward=MethodType(StaticGeneralizedProgram.forward,program)
    assert runner.stream is not None and not program.return_hidden
    assert 0<=early_layers<len(base.body) and native_taps[-1]>base.config.probe_layer
    assert set(native_taps[:-1]).issubset(runner.program.taps)
    assert finish_delay in (0,1,2)
    assert native_taps[-1]+finish_delay<=len(runner.target.model.layers)
    branches=runner.budget+runner.bonus_count
    compact = (runner.budget, runner.bonus_count) == (6, 3)
    assert compact or (runner.budget in (4, 8, 12) and runner.bonus_count in (4, 8))
    if direct_extension:
        assert share_commit and use_native
        if not hasattr(program,'write_extension'):
            if dspark:
                install_dspark_private_writer(runner, audit_path)
            else:
                install_private_writer(runner)
    ordinary=model.draft_choices
    pending=None
    saved_native=None
    fresh_features=None
    fresh_kv=None
    ready=torch.cuda.Event()
    if share_commit:
        assert use_native and not hasattr(model,'confirmed_features') and runner.route_writes_state
        assert runner.bonus_count>0 and base.config.context_window>=runner.Bk
        def confirmed(hidden):
            if fresh_features is None:
                return base.fuse_context(torch.cat([hidden[i] for i in native_taps],dim=-1))
            torch.cuda.current_stream(runner.device).wait_event(ready)
            return fresh_features
        def commit(committed,positions):
            nonlocal fresh_features,fresh_kv
            assert committed is fresh_features and fresh_kv is not None
            buffers=runner.context_kv
            assert all(t.stride(-2)==t.size(-1) and t.stride(1)==buffers[0].stride(1) for t in buffers)
            assert all(t.shape==(1,base.config.num_key_value_heads,runner.Bk,base.config.head_dim)
                       and t.stride(-1)==1 for t in fresh_kv)
            assert positions.stride(-1)==1
            _commit_rows[(len(buffers),base.config.num_key_value_heads,runner.Bk)](buffers,fresh_kv,
                positions,buffers[0].stride(1),tuple(t.stride(1) for t in fresh_kv),
                tuple(t.stride(2) for t in fresh_kv),base.config.head_dim,len(buffers),
                program.capacity if direct_extension else 0)
            fresh_features=fresh_kv=None
        model.confirmed_features=confirmed
        runner._commit_context=commit
        runner._refresh_context=lambda:runner.context_pending.fill_(False)
        if early_layers==0:
            from headstart.runtime.decoding.context_kv import StaticGeneralizedProgram
            assert isinstance(program,StaticGeneralizedProgram)
            def plan(context,mask,positions,start,position,anchors,*hidden_and_kv):
                anchor_position=start[:,None]+position
                current=start+torch.arange(runner.Bk,device=context.device)[None]
                all_positions=torch.cat((positions,current),1)
                valid=torch.cat((mask,torch.ones_like(current,dtype=torch.bool)),1)
                visible=(valid[:,None] & (all_positions[:,None]<anchor_position[...,None])
                         & (all_positions[:,None]>=anchor_position[...,None]-base.config.context_window))
                length=program.capacity+runner.Bk
                pairs=tuple((program.buffers[i][:,:,:length],program.buffers[i+1][:,:,:length])
                            for i in range(0,len(program.buffers),2))
                return model.draft_choices(anchors,anchor_position,context,visible,all_positions,
                    context_kv=pairs,attention_kv=program.buffers,pack_mask=program.pack_mask)
            program.forward=plan

    def choices(self,anchors,anchor_position,context,context_mask,context_positions,**kwargs):
        nonlocal pending
        if anchors.shape[1]==1:
            return ordinary(anchors,anchor_position,context,context_mask,context_positions,**kwargs)
        assert runner.armed and pending is None and anchors.shape==(1,branches)
        assert not kwargs.get('return_hidden') and kwargs.get('pack_mask') is not None
        pairs=kwargs['context_kv']
        buffers=kwargs['attention_kv']
        assert buffers is program.buffers and len(pairs)==len(base.body)==5
        rows=base.body_rows
        fused=direct_extension
        if fused:
            h,positions=branch_embedding(anchors,anchor_position,rows,
                base.config.mask_token_id,base.native.embed_tokens.weight)
            normed=base.body[0].input_layernorm(h)
        else:
            tokens=anchors.new_full((1,branches,rows),base.config.mask_token_id)
            tokens[:,:,0]=anchors
            h=base.native.embed_tokens(tokens.reshape(1,branches*rows))
            positions=(anchor_position[:,:,None]+torch.arange(rows,device=h.device)).reshape(1,-1)
            normed=None
        cos,sin=base.rotary_emb(h,positions)
        mask=kwargs['pack_mask'](context_mask,rows,context_positions,positions,None,causal=False)
        def layers(state,start,stop):
            hidden,normalized=state
            for i in range(start,stop):
                layer=base.body[i]
                if fused:
                    assert not getattr(layer,'fuse_projection_epilogues',False)
                    delta=layer.self_attn(normalized,cos,sin,pairs[i],mask,buffers[2*i:2*i+2])
                    hidden,normalized=finish_draft_layer(layer,hidden,delta,
                        base.body[i+1] if i+1<len(base.body) else None)
                else:
                    hidden=layer(hidden,cos,sin,pairs[i],mask,buffers[2*i:2*i+2])
            return hidden,normalized
        state=layers((h,normed),0,early_layers)
        def finish(late_hidden):
            nonlocal fresh_features,fresh_kv
            if use_native:
                # Exact current-block context is private. Only the verifier's
                # normal commit path may write to the persistent prefix.
                taps=[runner.hidden[tap] for tap in native_taps[:-1]]+[late_hidden]
                exact=base.fuse_context(torch.cat(taps,dim=-1))
                if share_commit:
                    assert fresh_features is None
                    fresh_features=exact
                live=context_mask[:,:,program.capacity:].any(1)
                current=context_positions[:,program.capacity:]
                assert current.shape==live.shape==(1,runner.Bk)
                if direct_extension:
                    # Earlier draft layers have finished on this stream. Their
                    # private extension slots can now hold the exact native KV
                    # used by the remaining layers and the eventual commit.
                    program.write_extension(exact,current,program.capacity)
                    fresh_kv=tuple(buffer[:,:,program.capacity:program.capacity+runner.Bk]
                                   for buffer in buffers)
                else:
                    extension=program.projector(exact if share_commit else torch.where(live[:,:,None],exact,0.),current)
                    if share_commit:fresh_kv=tuple(extension)
                    for index in range(2*early_layers,len(buffers)):
                        buffers[index][:,:,program.capacity:program.capacity+runner.Bk].copy_(extension[index])
                if share_commit:ready.record()
            final,_=layers(state,early_layers,len(base.body))
            if dspark:
                normalized=base.native.norm(final.reshape(branches,rows,-1))
                logits=base.native.compute_logits(normalized)
                runner.drafts=logits.reshape(1,branches,rows,-1)
            else:
                runner.drafts=base.proposal(final.reshape(1,branches,rows,-1),anchors)
            runner.mark('body1')
            runner.mark('d1')
        pending=finish
        return None

    def finish_at_native_tap(module,args,output):
        nonlocal pending,saved_native
        if runner.armed:
            assert pending is not None
            if runner.stream is not None:
                runner.stream.wait_stream(torch.cuda.current_stream(runner.device))
            with torch.cuda.stream(runner.stream) if runner.stream is not None else nullcontext():
                if finish_delay:
                    assert saved_native is not None
                    pending(saved_native)
                else:
                    pending(output[0] if isinstance(output,tuple) else output)
            pending=None
            saved_native=None

    def remember_native(module,args,output):
        nonlocal saved_native
        if runner.armed:
            assert pending is not None and saved_native is None
            saved_native=output[0] if isinstance(output,tuple) else output

    model.draft_choices=MethodType(choices,model)
    if finish_delay:
        runner.handles.append(runner.target.model.layers[native_taps[-1]-1].register_forward_hook(remember_native))
    runner.handles.append(runner.target.model.layers[native_taps[-1]-1+finish_delay].register_forward_hook(finish_at_native_tap))
