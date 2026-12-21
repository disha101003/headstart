"""Apply rotary embeddings, normalization and packed drafter MLPs inside graph capture."""
from contextlib import contextmanager
import types
from types import SimpleNamespace
import torch
import triton
import triton.language as tl
from types import MethodType
from torch import nn
from torch.nn import functional as F


@triton.jit
def _rotary_rows(X, C, S, Y, group, H: tl.constexpr, N: tl.constexpr,
                 D: tl.constexpr, X0: tl.constexpr, X1: tl.constexpr, X2: tl.constexpr,
                 Y0: tl.constexpr, Y1: tl.constexpr, Y2: tl.constexpr,
                 C0: tl.constexpr, C1: tl.constexpr, OFFSET: tl.constexpr,
                 BATCH: tl.constexpr, ROWS: tl.constexpr, WIDTH: tl.constexpr):
    row = group * ROWS + tl.arange(0, ROWS)
    dim = tl.arange(0, WIDTH)
    b, h, n = row // (H*N), (row // N) % H, row % N
    mask = (row[:, None] < BATCH*H*N) & (dim[None, :] < D)
    addr = b[:, None]*X0 + h[:, None]*X1 + n[:, None]*X2
    x = tl.load(X+addr+dim[None, :], mask, 0).to(tl.float32)
    other = (dim+D//2) % D
    r = tl.load(X+addr+other[None, :], mask, 0).to(tl.float32)
    r = tl.where(dim[None, :] < D//2, -r, r)
    cp = b[:, None]*C0 + (n[:, None]+OFFSET)*C1 + dim[None, :]
    c = tl.load(C+cp, mask, 0).to(tl.float32)
    s = tl.load(S+cp, mask, 0).to(tl.float32)
    a = (x*c).to(X.dtype.element_ty).to(tl.float32)
    z = (r*s).to(X.dtype.element_ty).to(tl.float32)
    yp = b[:, None]*Y0 + h[:, None]*Y1 + n[:, None]*Y2 + dim[None, :]
    tl.store(Y+yp, a+z, mask)


@triton.jit
def _rotary_pair(Q, K, C, S, QO, KO,
                 B: tl.constexpr, QH: tl.constexpr, KH: tl.constexpr,
                 QN: tl.constexpr, KN: tl.constexpr, D: tl.constexpr,
                 Q0: tl.constexpr, Q1: tl.constexpr, Q2: tl.constexpr,
                 K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr,
                 OQ0: tl.constexpr, OQ1: tl.constexpr, OQ2: tl.constexpr,
                 OK0: tl.constexpr, OK1: tl.constexpr, OK2: tl.constexpr,
                 C0: tl.constexpr, C1: tl.constexpr, CN: tl.constexpr,
                 ROWS: tl.constexpr, WIDTH: tl.constexpr):
    pid = tl.program_id(0)
    qgroups = tl.cdiv(B*QH*QN, ROWS)
    if pid < qgroups:
        _rotary_rows(Q,C,S,QO,pid,QH,QN,D,Q0,Q1,Q2,OQ0,OQ1,OQ2,C0,C1,CN-QN,B,ROWS,WIDTH)
    else:
        _rotary_rows(K,C,S,KO,pid-qgroups,KH,KN,D,K0,K1,K2,OK0,OK1,OK2,C0,C1,CN-KN,B,ROWS,WIDTH)


def rotary_pair(q, k, cos, sin, *, rows=4):
    if q.ndim != 4 or k.ndim != 4 or q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
        raise ValueError('Expected compatible Q/K [batch, heads, tokens, dim]')
    if any(x.stride(-1) != 1 for x in (q,k,cos,sin)) or cos.stride()!=sin.stride():
        raise ValueError('Expected contiguous head dimensions and matching rotary layouts')
    if q.dtype != k.dtype or cos.shape[-2] < max(q.shape[-2],k.shape[-2]):
        raise ValueError('Incompatible rotary dtype or positions')
    qo,ko=torch.empty_like(q),torch.empty_like(k)
    b,qh,qn,d=q.shape; kh,kn=k.shape[1:3]
    grid=(triton.cdiv(b*qh*qn,rows)+triton.cdiv(b*kh*kn,rows),)
    _rotary_pair[grid](q,k,cos,sin,qo,ko,b,qh,kh,qn,kn,d,
        *q.stride()[:3],*k.stride()[:3],*qo.stride()[:3],*ko.stride()[:3],
        *cos.stride()[:2],cos.shape[-2],rows,triton.next_power_of_2(d),
        num_warps=4,enable_fp_fusion=False)
    return qo,ko


@triton.jit
def _branch_mask(V, M, C: tl.constexpr, J: tl.constexpr, B: tl.constexpr,
                 V0: tl.constexpr, V1: tl.constexpr, V2: tl.constexpr,
                 THREE: tl.constexpr, BLOCK: tl.constexpr):
    row=tl.program_id(0)
    col=tl.program_id(1)*BLOCK+tl.arange(0,BLOCK)
    branch=row//B
    prefix=tl.load(V+(branch*V1 if THREE else 0)+col*V2,col<C,False)
    own=(col>=C)&((col-C)//B==branch)
    valid=tl.where(col<C,prefix,own)
    tl.store(M+row*(C+J*B)+col,tl.where(valid,0.,-float('inf')),col<C+J*B)


def branch_mask(visibility, branches, block, dtype):
    if visibility.shape[0]!=1 or visibility.ndim not in (2,3):
        raise ValueError('Packed mask expects one request')
    c=visibility.shape[-1]
    out=torch.empty((1,1,branches*block,c+branches*block),device=visibility.device,dtype=dtype)
    strides=visibility.stride() if visibility.ndim==3 else (visibility.stride(0),0,visibility.stride(1))
    _branch_mask[(branches*block,triton.cdiv(c+branches*block,256))](
        visibility,out,c,branches,block,*strides,visibility.ndim==3,256)
    return out


def packed_choice_hidden(self, anchors, anchor_position, context, context_mask, context_positions,
                         block_size=8, input_embeddings=None, span_key_bias=None, context_kv=None):
    # Preserve the original implementation for cases outside the measured path.
    from headstart.models.drafters.branch_drafter import CorrectionDrafter
    if anchors.shape[0]!=1 or span_key_bias is not None or context_kv is None:
        return CorrectionDrafter.choice_hidden(self,anchors,anchor_position,context,context_mask,
            context_positions,block_size,input_embeddings,span_key_bias,context_kv)
    d=self.base; batch,choices=anchors.shape; rows=choices*block_size
    tokens=anchors.new_full((batch,choices,block_size),d.config.mask_token_id)
    tokens[:,:,0]=anchors
    h=d.embed(tokens.reshape(batch,rows)) if input_embeddings is None else input_embeddings
    if anchor_position.ndim==1: anchor_position=anchor_position[:,None].expand(-1,choices)
    positions=(anchor_position[:,:,None]+torch.arange(block_size,device=h.device)[None,None]).reshape(batch,rows)
    mask=branch_mask(context_mask,choices,block_size,h.dtype)
    reduced=context_mask.any(1) if context_mask.ndim==3 else context_mask
    cos,sin=d.rotary_emb(h,positions)
    for index,layer in enumerate(d.body):
        h=layer(h,context,reduced,cos,sin,trust=None,visibility=None,
            span_key_bias=None,context_kv=context_kv[index],attention_mask=mask)
    return h.reshape(batch,choices,block_size,-1)[:,:,1:]


@triton.jit
def _entropy_parts(P, LP, PART, V: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr):
    row=tl.program_id(0); chunk=tl.program_id(1)
    i=chunk*BLOCK+tl.arange(0,BLOCK)
    p=tl.load(P+row*V+i,i<V,0)
    lp=tl.load(LP+row*V+i,i<V,0)
    tl.store(PART+row*CHUNKS+chunk,tl.sum(p*lp,0))


@triton.jit
def _proposal_pack(LP, TOK, ANCHOR, TOPV, TOPI, ENT, OUTTOK, CONF, ALT,
                   N: tl.constexpr,V: tl.constexpr):
    row=tl.program_id(0)
    token=tl.load(TOK+row)
    ranks=tl.arange(0,16)
    ids=tl.load(TOPI+row*9+ranks,ranks<9,-1)
    match=(ids==token)&(ranks<9)
    drop=tl.min(tl.where(match,ranks,8),0)
    keep=ranks+(ranks>=drop).to(tl.int32)
    alt=tl.load(TOPI+row*9+keep,ranks<8,0)
    tl.store(ALT+(row+1)*8+ranks,alt,ranks<8)
    logq=tl.maximum(tl.load(LP+row*V+token),-20.)
    entropy=tl.load(ENT+row)
    margin=tl.load(TOPV+row*9)-tl.load(TOPV+row*9+1)
    tl.store(CONF+(row+1)*3,logq/5.)
    tl.store(CONF+(row+1)*3+1,entropy/5.)
    tl.store(CONF+(row+1)*3+2,margin)
    tl.store(OUTTOK+row+1,token)
    if row==0:
        tl.store(OUTTOK,tl.load(ANCHOR))
        tl.store(CONF+ranks,0.,ranks<3)
        tl.store(ALT+ranks,0,ranks<8)


def proposal_inputs_fused(logits,tokens,anchor,*,chunk_entropy=False,with_alt_logp=False):
    # Native log_softmax/exp/topk retain the existing candidate tie behavior.
    lp=torch.log_softmax(logits.float(),dim=-1)
    p=lp.exp(); top=p.topk(9,dim=-1)
    n,v=logits.shape[-2:]
    if logits.shape[0]!=1: raise ValueError('Expected one request')
    if chunk_entropy:
        chunks=triton.cdiv(v,2048)
        partial=torch.empty((n,chunks),device=logits.device,dtype=torch.float32)
        _entropy_parts[(n,chunks)](p,lp,partial,v,chunks,2048,enable_fp_fusion=False)
        entropy=-partial.sum(-1)
    else:
        entropy=-p.mul_(lp).sum(-1)
    out=torch.empty((1,n+1),device=logits.device,dtype=torch.long)
    conf=torch.empty((1,n+1,3),device=logits.device,dtype=torch.float32)
    alt=torch.empty((1,n+1,8),device=logits.device,dtype=torch.long)
    _proposal_pack[(n,)](lp,tokens.contiguous(),anchor,top.values,top.indices,entropy,out,conf,alt,n,v,
                         num_warps=4,enable_fp_fusion=False)
    if with_alt_logp:
        logp = lp.gather(-1, alt[:, 1:])
        conf = torch.cat([conf, torch.cat([torch.zeros_like(logp[:, :1]), logp], 1)], -1)
    return out,conf,alt


def enable_proposal(runner,*,chunk_entropy=False):
    def prepare(self, proposed=None):
        proposed=self._proposal_tokens() if proposed is None else proposed
        tokens,conf,alternatives=proposal_inputs_fused(self.next_logits,proposed,self.anchor,
                                                     chunk_entropy=chunk_entropy, with_alt_logp=hasattr(self.model.base, "probability_head"))
        self.span=SimpleNamespace(tokens=tokens,conf=conf,alt_ids=alternatives)
        return tokens
    runner._prepare_span=types.MethodType(prepare,runner)


@contextmanager
def kernel_capture(model,*,rope_rows=0,packed_mask=False):
    import headstart.models.drafters.parallel as adaptive
    saved_rope=adaptive._apply_rope
    instance='choice_hidden' in model.__dict__
    old_choice=model.choice_hidden
    try:
        if rope_rows:
            adaptive._apply_rope=lambda q,k,c,s: rotary_pair(q,k,c,s,rows=rope_rows)
        if packed_mask:
            model.choice_hidden=types.MethodType(packed_choice_hidden,model)
        yield
    finally:
        adaptive._apply_rope=saved_rope
        if packed_mask:
            if instance: model.choice_hidden=old_choice
            else: del model.choice_hidden


def enable_capture_kernels(runner,*,rope_rows=0,packed_mask=False):
    original=runner.step
    def step(self):
        if self.graph is None:
            with kernel_capture(self.model,rope_rows=rope_rows,packed_mask=packed_mask):
                return original()
        return original()
    runner.step=types.MethodType(step,runner)


@triton.jit
def _rms(X, W, Y, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row*D + col, col < D, 0).to(tl.float32)
    w = tl.load(W + col, col < D, 0).to(tl.float32)
    variance = tl.sum(x*x, 0) / D
    # Preserve BF16 normalization rounding before multiplying the weight.
    normalized = (x*tl.rsqrt(variance + EPS)).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + row*D + col, normalized*w, col < D)


@triton.jit
def _silu_mul(G, U, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    g = tl.load(G+i, i<N, 0).to(tl.float32)
    u = tl.load(U+i, i<N, 0).to(tl.float32)
    activated = (g / (1. + tl.exp(-g))).to(G.dtype.element_ty).to(tl.float32)
    tl.store(Y+i, activated*u, i<N)


def rms_forward(module, x):
    x = x.contiguous()
    out = torch.empty_like(x)
    width = x.shape[-1]
    _rms[(x.numel()//width,)](x, module.weight, out, width, module.variance_epsilon,
        triton.next_power_of_2(width), enable_fp_fusion=False)
    return out


def silu_mul(gate, up):
    if not gate.is_contiguous() or not up.is_contiguous() or gate.shape != up.shape:
        raise ValueError('SwiGLU requires matching contiguous gate/up tensors')
    out = torch.empty_like(gate)
    _silu_mul[(triton.cdiv(gate.numel(), 1024),)](gate, up, out, gate.numel(), 1024,
                                              enable_fp_fusion=False)
    return out


def mlp_forward(module, x):
    return module.down_proj(silu_mul(module.gate_proj(x), module.up_proj(x)))


@contextmanager
def fused_capture(base, *, exclude=()):
    from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3RMSNorm
    saved = []
    excluded = {id(module) for module in exclude}
    try:
        for module in base.modules():
            if id(module) in excluded:
                continue
            replacement = (rms_forward if type(module) is Qwen3RMSNorm else
                           mlp_forward if type(module) is Qwen3MLP else None)
            if replacement is not None:
                if module.training:
                    raise ValueError('Fused pointwise requires inference')
                saved.append((module, 'forward' in module.__dict__, module.forward))
                module.forward = MethodType(replacement, module)
        yield
    finally:
        for module, had, original in reversed(saved):
            if had:
                module.forward = original
            else:
                del module.forward


def enable_fused_pointwise(runner, *, preserve_context_kv=False):
    # Context fusion and cached-key normalization must use the same kernels
    # as the graph-native control when only parallel gets extra CUDA kernels.
    base = runner.model.base
    excluded = ([base.hidden_norm, *[layer.self_attn.k_norm for layer in base.body]]
                if preserve_context_kv else [])
    previous = runner.step
    def step(self):
        if self.graph is None:
            with fused_capture(self.model.base, exclude=excluded):
                return previous()
        return previous()
    runner.step = MethodType(step, runner)


@triton.jit
def _packed_swiglu(P, Y, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    gate_ptr = P + row * (2 * WIDTH) + col
    gate = tl.load(gate_ptr, col < WIDTH, 0).to(tl.float32)
    up = tl.load(gate_ptr + WIDTH, col < WIDTH, 0).to(tl.float32)
    activated = (gate / (1. + tl.exp(-gate))).to(P.dtype.element_ty).to(tl.float32)
    tl.store(Y + row * WIDTH + col, activated * up, col < WIDTH)


class PackedDrafterMLP(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP

        if type(mlp) is not Qwen3MLP or mlp.config.hidden_act != 'silu':
            raise ValueError('Expected a Qwen3 SwiGLU drafter MLP')
        gate, up = mlp.gate_proj, mlp.up_proj
        if mlp.training or any(p.requires_grad for p in mlp.parameters()):
            raise ValueError('Load and freeze inference weights before packing')
        if (gate.bias is not None or up.bias is not None or gate.weight.shape != up.weight.shape
                or gate.weight.dtype != torch.bfloat16 or not gate.weight.is_cuda
                or up.weight.device != gate.weight.device or up.weight.dtype != gate.weight.dtype):
            raise ValueError('Packed drafter MLP requires matching bias-free BF16 CUDA projections')
        self.register_buffer('weight', torch.cat((gate.weight, up.weight)), persistent=False)
        self.width = gate.out_features
        self.down_proj = mlp.down_proj

    def forward(self, x):
        packed = F.linear(x, self.weight)
        activated = packed.new_empty((*packed.shape[:-1], self.width))
        rows = activated.numel() // self.width
        if rows:
            _packed_swiglu[(rows, triton.cdiv(self.width, 512))](
                packed, activated, self.width, 512, enable_fp_fusion=False)
        return self.down_proj(activated)


def enable_packed_drafter_mlp(runner):
    """Install on a frozen parallel runner after loading weights and before its first capture."""
    from headstart.runtime.decoding.parallel_cycle import PipelinedAdaptive

    if not isinstance(runner, PipelinedAdaptive) or getattr(runner, 'native_mode', False):
        raise ValueError('Packed MLP requires an adaptive drafter')
    if not runner.use_graph or runner.graph is not None or getattr(runner, 'window_graphs', None):
        raise ValueError('Enable packed MLP before adaptive CUDA graph capture')
    if getattr(runner, 'packed_drafter_mlp_enabled', False):
        return
    layers = list(runner.model.base.body)
    if not layers:
        raise ValueError('Drafter body has no layers')
    replacements = [(layer, layer.mlp, PackedDrafterMLP(layer.mlp).eval()) for layer in layers]
    previous = runner.step

    def step(self):
        if self.graph is not None:
            return previous()
        try:
            for layer, original, packed in replacements:
                layer.mlp = packed
            return previous()
        finally:
            for layer, original, packed in replacements:
                layer.mlp = original

    runner.step = MethodType(step, runner)
    runner.packed_drafter_mlp_enabled = True
