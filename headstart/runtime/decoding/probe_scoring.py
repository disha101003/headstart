"""Prepare candidate keys and score them against verifier probe states."""
import math

import torch
import triton
import triton.language as tl
from torch import nn
from torch.nn import functional as F


@triton.jit
def _candidate_scores(Q, KEYS, BIAS, OUT, N: tl.constexpr, C: tl.constexpr,
                      D: tl.constexpr, Q0: tl.constexpr, Q1: tl.constexpr,
                      K0: tl.constexpr, K1: tl.constexpr, K2: tl.constexpr,
                      SCALE: tl.constexpr, WIDTH: tl.constexpr):
    row = tl.program_id(0)
    position, candidate = row // C, row % C
    batch, token = position // N, position % N
    dim = tl.arange(0, WIDTH)
    q = tl.load(Q+batch*Q0+token*Q1+dim, dim < D, 0).to(tl.float32)
    k = tl.load(KEYS+batch*K0+token*K1+candidate*K2+dim, dim < D, 0).to(tl.float32)
    # Eager code multiplies in BF16/FP16 before summing in FP32. Omitting
    # this rounding changes the model, even with FP32 accumulation.
    product = (q*k).to(Q.dtype.element_ty).to(tl.float32)
    score = tl.div_rn(tl.sum(product, 0), SCALE) + tl.load(BIAS).to(tl.float32)
    tl.store(OUT+row, score)


def candidate_scores(query, keys, bias, normalization_width):
    """Score [B,N,C,D] prepared candidates against [B,N,D] queries.

    Reduction order may differ from PyTorch; exact branch/output checks are
    required before promoting this optional kernel to a deployment default.
    """
    if (query.ndim != 3 or keys.ndim != 4 or keys.shape[:2] != query.shape[:2]
            or keys.shape[-1] != query.shape[-1] or bias.numel() != 1):
        raise ValueError('Expected compatible queries, candidate keys and scalar bias')
    if (not query.is_cuda or keys.device != query.device or bias.device != query.device
            or query.dtype != keys.dtype or query.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or query.stride(-1) != 1 or keys.stride(-1) != 1 or normalization_width <= 0):
        raise ValueError('Expected CUDA tensors with matching types and contiguous feature dimensions')
    b, n, d = query.shape
    c = keys.shape[2]
    output = torch.empty((b,n,c), dtype=torch.float32, device=query.device)
    _candidate_scores[(b*n*c,)](query, keys, bias, output, n, c, d,
        query.stride(0), query.stride(1), keys.stride(0), keys.stride(1), keys.stride(2),
        math.sqrt(normalization_width), triton.next_power_of_2(d),
        num_warps=4, enable_fp_fusion=False)
    return output

@torch.no_grad()
def vocabulary_keys(base, chunk=4096):
    """Freeze U^T e for each vocabulary entry; rebuild after any weight change."""
    if base.training or any(p.requires_grad for p in base.parameters()):
        raise ValueError('Cached probe keys require frozen evaluation weights')
    embedding = base._embed_weight
    weight = base.probe_up.weight.detach().T.float()
    keys = torch.empty(embedding.shape[0], weight.shape[0], device=embedding.device, dtype=embedding.dtype)
    with torch.autocast(embedding.device.type, enabled=False):
        for start in range(0, len(embedding), chunk):
            keys[start:start+chunk].copy_(F.linear(embedding[start:start+chunk].float(), weight))
    return keys


class PreparedProbe(nn.Module):
    def __init__(self, original, *, cached=False, audit=False):
        super().__init__()
        self.original = original
        self.cached, self.audit = cached, audit
        self.fused_scores = False
        self.register_buffer('keys', vocabulary_keys(original.model.base) if cached else None)
        self.prepared = None
        device = original.model.base.probe_down.weight.device
        self.register_buffer('audit_counts', torch.zeros(3, device=device, dtype=torch.long))
        self.register_buffer('score_max_error', torch.zeros((), device=device))

    def prepare(self, tokens, alternatives):
        ids = torch.cat([tokens[:, 1:, None], alternatives[:, 1:]], -1)
        base = self.original.model.base
        self.prepared = F.embedding(ids, self.keys) if self.cached else base.embed(ids).to(base.probe_up.weight.dtype)

    def forward(self, tokens, alternatives, confidence, *hidden):
        from headstart.runtime.branch_selection import parallel_prediction, parallel_scores

        base = self.original.model.base
        h = hidden[self.original.taps.index(base.config.probe_layer)][:, :-1]
        down = base.probe_down(h.to(base.probe_down.weight.dtype))
        projected = down if self.cached else base.probe_up(down)
        if self.fused_scores:
            combined = candidate_scores(projected, self.prepared.to(projected.dtype),
                                        base.probe_bias, h.shape[-1])
        else:
            combined = (projected.unsqueeze(-2)*self.prepared.to(projected.dtype)).float().sum(-1)/math.sqrt(h.shape[-1]) + base.probe_bias
        held, scores = combined[..., 0], combined[..., 1:]
        conf = confidence[:, 1:]
        acceptance, scores, conf = parallel_scores(base, h, held, scores, conf)
        prediction = parallel_prediction(acceptance, alternatives[:, 1:], scores, self.original.budget)
        result = (*prediction, torch.cat([held[..., None], scores, conf], -1))
        if self.audit:
            reference = self.original(tokens, alternatives, confidence, *hidden)
            # Compare exactly the branch positions/validity/anchors used by routing.
            changed = torch.stack([(a != b).any() for a,b in zip(result[:3], reference[:3])]).any()
            rank_changed = (result[3] != reference[3]).any()
            self.audit_counts.add_(torch.stack([torch.ones_like(changed, dtype=torch.long), changed.long(), rank_changed.long()]))
            self.score_max_error.copy_(torch.maximum(self.score_max_error, (result[4]-reference[4]).abs().amax()))
        return result
