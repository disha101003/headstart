"""Score routing candidates and dispatch packed draft branches."""
import torch
from torch import nn
from torch.nn import functional as F
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from headstart.runtime.decoding.probe_scoring import candidate_scores, PreparedProbe


@triton.jit
def _calibrate(H, COMBINED, CONF, W, ALPHA, GAP, POS, W1, W2, BIAS, ACCEPT, SCORES,
               D: tl.constexpr, HS: tl.constexpr, CS: tl.constexpr, COUNT: tl.constexpr,
               HAS_GAP: tl.constexpr, HAS_POS: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, WIDTH)
    c = tl.arange(0, 8)
    h = tl.load(H + row * HS + d, d < D, 0).to(tl.float32)
    w = tl.load(W + d, d < D, 0)
    residual = tl.sum(h * w, 0)
    held = tl.load(COMBINED + row * 9)
    raw = tl.load(COMBINED + row * 9 + 1 + c)
    margin = held - tl.max(tl.where(c < COUNT, raw, -float('inf')), 0)
    conf = CONF + row * CS
    features = tl.load(conf + c, c < 3, 0).to(tl.float32)
    coeff = tl.load(W2 + c, c < 3, 0).to(tl.float32)
    calibrated = tl.load(W1).to(tl.float32) * margin + tl.sum(features * coeff, 0)
    logit = calibrated + tl.load(BIAS).to(tl.float32) + residual
    scale = tl.load(ALPHA)
    if HAS_GAP:
        scale += tl.load(GAP) * libdevice.tanh(tl.load(conf + 3) - tl.load(conf + 4))
    if HAS_POS:
        scale += tl.load(POS + row)
    tl.store(ACCEPT + row, tl.sigmoid(logit))
    tl.store(SCORES + row * 8 + c, raw + scale * tl.load(conf + 3 + c))


@triton.jit
def _handoff(ACCEPT, SCORES, IDS, BONUS, POS, VALID, ANCHORS, N: tl.constexpr,
             K: tl.constexpr, J: tl.constexpr, ROWS: tl.constexpr, STRIDE: tl.constexpr,
             BONUS_WIDTH: tl.constexpr):
    # One program sees the whole small repair pool. Ties use original flattened order.
    rows, cols = tl.arange(0, ROWS), tl.arange(0, 8)
    flat = rows[:, None] * 8 + cols[None, :]
    score = tl.load(SCORES + flat, rows[:, None] < N, 0)
    probs = tl.exp(score - tl.max(score, 1)[:, None])
    probs /= tl.sum(probs, 1)[:, None]
    previous = tl.full((ROWS,), 1, tl.float32)
    for i in tl.static_range(N):
        previous *= tl.where(rows > i, tl.load(ACCEPT + i), 1.)
    acceptance = tl.load(ACCEPT + rows, rows < N, 1.)
    mass = tl.where(rows[:, None] < N, (previous * (1. - acceptance))[:, None] * probs, -1.)
    for slot in tl.static_range(K):
        best = tl.max(tl.max(mass, 1), 0)
        index = tl.min(tl.min(tl.where(mass == best, flat, ROWS * 8), 1), 0)
        tl.store(POS + slot, index // 8 + 1)
        tl.store(ANCHORS + slot, tl.load(IDS + index // 8 * STRIDE + index % 8))
        tl.store(VALID + slot, True)
        mass = tl.where(flat == index, -2., mass)
    bonus_lane = tl.arange(0, BONUS_WIDTH)
    tl.store(POS + K + bonus_lane, N + 1, bonus_lane < J)
    bonus = tl.load(BONUS + bonus_lane, bonus_lane < J, 0)
    tl.store(ANCHORS + K + bonus_lane, bonus, bonus_lane < J)


def branch_handoff(accept, scores, ids, bonus, budget):
    n = ids.shape[1]
    if (ids.shape != (1, n, 8) or accept.shape != (1, n) or scores.shape != ids.shape
            or n not in (7, 15) or not 1 <= budget <= 12 or not 1 <= bonus.numel() <= 12
            or not accept.is_contiguous() or not scores.is_contiguous()
            or ids.stride(-1) != 1 or not bonus.is_contiguous()):
        raise ValueError('Expected a contiguous batch-one B8/B16 routing pool')
    j = bonus.numel()
    positions = ids.new_empty((1, budget + j))
    anchors = torch.empty_like(positions)
    valid = torch.empty((1, budget), dtype=torch.bool, device=ids.device)
    _handoff[(1,)](accept, scores, ids, bonus, positions, valid, anchors, n, budget, j,
                   triton.next_power_of_2(n), ids.stride(1), triton.next_power_of_2(j),
                   enable_fp_fusion=False)
    return (positions[:, :budget], valid, anchors[:, :budget]), positions, anchors


class DispatchProbe(PreparedProbe):
    fused_handoff = True

    def scores(self, confidence, hidden):
        base = self.original.model.base
        head = base.probability_head
        h = hidden[self.original.taps.index(base.config.probe_layer)][:, :-1]
        projected = base.probe_up(base.probe_down(h.to(base.probe_down.weight.dtype)))
        combined = candidate_scores(projected, self.prepared, base.probe_bias, h.shape[-1])
        conf = confidence[:, 1:]
        n, d = h.shape[1:]
        if conf.shape != (1, n, 11) or conf.stride(-1) != 1 or h.stride(-1) != 1:
            raise ValueError('Expected eight alternative log probabilities and three confidence features')
        accept = combined.new_empty((1, n))
        scores = combined.new_empty((1, n, 8))
        _calibrate[(n,)](h, combined, conf, head.w, head.alpha,
                         head.gap_weight if head.gap_weight is not None else head.alpha,
                         head.position_weight if head.position_weight is not None else head.alpha,
                         base.fuse_w1, base.fuse_w2, base.fuse_b, accept, scores, d, h.stride(1),
                         conf.stride(1), head.margin_count, head.gap_weight is not None,
                         head.position_weight is not None, triton.next_power_of_2(d), enable_fp_fusion=False)
        return accept, scores

    def handoff(self, accept, scores, ids, bonus, block):
        if ids.shape[1] + 1 != block:
            raise ValueError('Proposal count and block size disagree')
        return branch_handoff(accept, scores, ids, bonus, self.original.budget)


@triton.jit
def _bonus_norm(H, DELTA, W, Y, D: tl.constexpr, EPS: tl.constexpr, WIDTH: tl.constexpr):
    d = tl.arange(0, WIDTH)
    h = tl.load(H + d, d < D, 0).to(tl.float32)
    delta = tl.load(DELTA + d, d < D, 0).to(tl.float32)
    x = (h + delta).to(H.dtype.element_ty).to(tl.float32)
    z = (x * tl.rsqrt(tl.sum(x * x, 0) / D + EPS)).to(H.dtype.element_ty).to(tl.float32)
    tl.store(Y + d, z * tl.load(W + d, d < D, 0).to(tl.float32), d < D)


class FusedBonusReadout(nn.Module):
    def __init__(self, adapter):
        super().__init__()
        self.adapter = adapter

    def forward(self, hidden):
        a = self.adapter
        d = hidden.shape[-1]
        if hidden.shape != (1, d) or hidden.stride(-1) != 1:
            raise ValueError('Expected one bonus hidden state')
        delta = a.up(a.down(hidden))
        normalized = torch.empty_like(delta)
        norm = a.readout.norm
        _bonus_norm[(1,)](hidden, delta, norm.weight, normalized, d, norm.variance_epsilon,
                          triton.next_power_of_2(d), enable_fp_fusion=False)
        return a.readout.head(normalized).float().topk(a.readout.count, dim=-1).indices


@triton.jit
def _rotary_to_cache(P, Q, K, V, QW, KW, COS, SIN, NQ: tl.constexpr, NK: tl.constexpr,
                     D: tl.constexpr, CS: tl.constexpr, SS: tl.constexpr,
                     CACHE_HEAD: tl.constexpr, START: tl.constexpr, EPS: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, D)
    packed = P + (row * (NQ + 2 * NK) + head) * D + col
    x = tl.load(packed).to(tl.float32)
    if head < NQ:
        weight = tl.load(QW + col).to(tl.float32)
    else:
        weight = tl.load(KW + col).to(tl.float32)
    normalized = (x * tl.rsqrt(tl.sum(x*x, 0) / D + EPS)).to(tl.bfloat16).to(tl.float32)
    normalized = (normalized * weight).to(tl.bfloat16).to(tl.float32)
    other = tl.gather(normalized, (col + D//2) % D, 0)
    other = tl.where(col < D//2, -other, other)
    a = (normalized * tl.load(COS + row*CS + col).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    b = (other * tl.load(SIN + row*SS + col).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    if head < NQ:
        tl.store(Q + (row*NQ + head)*D + col, a+b)
    else:
        dst = (head-NQ)*CACHE_HEAD + (START+row)*D + col
        tl.store(K + dst, a+b)
        tl.store(V + dst, tl.load(packed + NK*D))


class PackedSpanQKV(nn.Module):
    def __init__(self, attention):
        super().__init__()
        projections = [attention.q_proj, attention.k_proj, attention.v_proj]
        if any(p.bias is not None or p.weight.requires_grad or not p.weight.is_cuda or
               p.weight.dtype != torch.bfloat16 for p in projections):
            raise ValueError('Expected frozen bias-free BF16 CUDA drafter projections')
        self.widths = tuple(p.out_features for p in projections)
        self.register_buffer('weight', torch.cat([p.weight for p in projections]), persistent=False)

    def forward(self, hidden):
        return F.linear(hidden, self.weight).split(self.widths, dim=-1)


    def into_cache(self, hidden, cos, sin, attention, scratch, start):
        n = hidden.shape[1]
        nq,nk,d = attention.num_heads,attention.num_kv_heads,attention.head_dim
        k,v = scratch
        if (hidden.shape[0] != 1 or d != 128 or cos.shape != (1,n,d) or sin.shape != cos.shape
                or cos.stride(-1) != 1 or sin.stride(-1) != 1 or k.stride() != v.stride()
                or k.stride(-2) != d or k.stride(-1) != 1 or start+n > k.shape[2]
                or attention.q_norm.variance_epsilon != attention.k_norm.variance_epsilon):
            raise ValueError('Unexpected drafter rotary or static KV layout')
        packed = F.linear(hidden,self.weight)
        q = packed.new_empty((1,n,nq,d))
        _rotary_to_cache[(n,nq+nk)](packed,q,k,v,attention.q_norm.weight,attention.k_norm.weight,
            cos,sin,nq,nk,d,cos.stride(1),sin.stride(1),k.stride(1),start,
            attention.q_norm.variance_epsilon,enable_fp_fusion=False)
        return q.transpose(1,2),k[:,:,:start+n],v[:,:,:start+n]


def enable_fused_draft_dispatch(runner):
    from headstart.models.bonus_adapter import BonusReadout
    from headstart.runtime.decoding.drafter_kernels import enable_packed_drafter_mlp

    probe = runner.program.probe
    if (getattr(runner, 'native_mode', False) or runner.graph is not None or not runner.use_graph
            or type(probe) is not PreparedProbe or probe.cached or probe.audit
            or not isinstance(runner.readout, BonusReadout) or not hasattr(runner, 'routing_control')
            or not hasattr(runner.model.base, 'probability_head')):
        raise ValueError('Expected an uncaptured adaptive graph with fitted probe, bonus adapter and fused routing')
    attentions = [layer.self_attn for layer in runner.model.base.body]
    packed = [PackedSpanQKV(attention) for attention in attentions]
    enable_packed_drafter_mlp(runner)
    for attention, projection in zip(attentions, packed):
        attention.packed_span_qkv = projection
    runner.program.probe = DispatchProbe(probe.original).eval()
    runner.readout = FusedBonusReadout(runner.readout).eval()
    runner.route_writes_state = True


@triton.jit
def _probability_parts(LP, P, PART, V: tl.constexpr, CHUNKS: tl.constexpr, TILE: tl.constexpr):
    row, chunk = tl.program_id(0), tl.program_id(1)
    i = chunk * TILE + tl.arange(0, TILE)
    logp = tl.load(LP + row * V + i, i < V, 0)
    prob = tl.exp(logp)
    tl.store(P + row * V + i, prob, i < V)
    tl.store(PART + row * CHUNKS + chunk, tl.sum(prob * logp, 0))


@triton.jit
def _proposal_fields(LP, TOPP, TOPID, TOK, ANCHOR, PART, OT, ALT, CONF, V: tl.constexpr,
                     CHUNKS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    rank = tl.arange(0, 16)
    token = tl.load(TOK + row)
    ids = tl.load(TOPID + row*9 + rank, rank < 9, -1)
    drop = tl.min(tl.where((rank < 9) & (ids == token), rank, 8), 0)
    index = rank + (rank >= drop).to(tl.int32)
    alt = tl.load(TOPID + row*9 + index, rank < 8, 0)
    chunks = tl.arange(0, TILE)
    entropy = -tl.sum(tl.load(PART + row * CHUNKS + chunks, chunks < CHUNKS, 0), 0)
    fields = CONF + (row + 1)*11
    tl.store(fields, tl.maximum(tl.load(LP + row*V + token), -20.) / 5.)
    tl.store(fields+1, entropy / 5.)
    tl.store(fields+2, tl.load(TOPP+row*9) - tl.load(TOPP+row*9+1))
    tl.store(fields+3+rank, tl.load(LP+row*V+alt, rank < 8, 0), rank < 8)
    tl.store(ALT+(row+1)*8+rank, alt, rank < 8)
    tl.store(OT+row+1, token)
    if row == 0:
        tl.store(OT, tl.load(ANCHOR))
        tl.store(CONF+rank, 0., rank < 11)
        tl.store(ALT+rank, 0, rank < 8)


@triton.jit
def _residual_norm(X, DELTA, W, R, Y, D: tl.constexpr, EPS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, TILE)
    i = row * D + col
    h = tl.load(X+i, col < D, 0).to(tl.float32)
    delta = tl.load(DELTA+i, col < D, 0).to(tl.float32)
    residual = (h + delta).to(X.dtype.element_ty).to(tl.float32)
    normalized = (residual * tl.rsqrt(tl.sum(residual*residual, 0)/D + EPS)).to(X.dtype.element_ty).to(tl.float32)
    w = tl.load(W+col, col < D, 0).to(tl.float32)
    tl.store(R+i, residual, col < D)
    tl.store(Y+i, normalized*w, col < D)


def drafter_residual_norm(h, delta, norm):
    if h.shape != delta.shape or h.dtype != delta.dtype or norm.weight.dtype != h.dtype:
        raise ValueError('Residual and drafter normalization layouts must agree')
    h, delta = h.contiguous(), delta.contiguous()
    residual, normalized = torch.empty_like(h), torch.empty_like(h)
    d = h.shape[-1]
    _residual_norm[(h.numel()//d,)](h,delta,norm.weight,residual,normalized,d,
        norm.variance_epsilon,triton.next_power_of_2(d),enable_fp_fusion=False)
    return residual, normalized


def enable_selected_dispatch(runner, *, fuse_cache_and_norm=False, dspark_markov_only=False):
    """Use one selected vocabulary readout and fuse proposal features for the fitted probe."""
    from headstart.runtime.decoding.context_kv import _enable_selected_readout
    from headstart.runtime.decoding.dspark_readout import enable_deferred_readout

    if not getattr(runner,'route_writes_state',False) or runner.graph is not None:
        raise ValueError('Enable after fused adaptive dispatch, before capture')
    if dspark_markov_only:
        from headstart.runtime.decoding.dspark_readout import enable_deferred_markov
        enable_deferred_markov(runner)
    elif getattr(runner.model.base, 'kind', None) == 'dspark':
        enable_deferred_readout(runner)
    else:
        _enable_selected_readout(runner)
    enable_fused_proposal_features(runner, fuse_cache_and_norm=fuse_cache_and_norm)


def enable_fused_proposal_features(runner, *, fuse_cache_and_norm):
    """Fuse proposal preparation without changing branch vocabulary projection."""
    from types import MethodType, SimpleNamespace

    if fuse_cache_and_norm:
        for layer in runner.model.base.body:
            layer.fused_residual_norm = True
            layer.self_attn.fused_span_rotary = True

    def prepare(self, proposed=None):
        proposed = self._proposal_tokens() if proposed is None else proposed
        lp = torch.log_softmax(self.next_logits.float(), dim=-1)
        n,v = lp.shape[1:]
        p = torch.empty_like(lp)
        chunks = triton.cdiv(v, 2048)
        part = lp.new_empty((n,chunks))
        _probability_parts[(n,chunks)](lp,p,part,v,chunks,2048,enable_fp_fusion=False)
        top = p.topk(9,dim=-1)
        tokens = proposed.new_empty((1,n+1))
        alternatives = proposed.new_empty((1,n+1,8))
        conf = lp.new_empty((1,n+1,11))
        _proposal_fields[(n,)](lp,top.values,top.indices,proposed.contiguous(),self.anchor,part,tokens,
            alternatives,conf,v,chunks,triton.next_power_of_2(chunks),enable_fp_fusion=False)
        self.span = SimpleNamespace(tokens=tokens,conf=conf,alt_ids=alternatives)
        return tokens

    runner._prepare_span = MethodType(prepare,runner)
