"""Score candidate tokens and load or fit the routing probability head."""
import torch
import hashlib
from torch import nn


# Serialized order is part of the probability head's probe fingerprint.
PROBE_KEYS = ('probe_down.weight', 'probe_up.weight', 'probe_bias',
              'fuse_w1', 'fuse_w2', 'fuse_b')


def first_rejection_target(accepted, alternatives, correction):
    """Return rejection mask, in-pool mask and correction rank for each block.

    Alternatives have shape [batch, draft positions, candidates]. Full accepts
    have no rejection target. The rank is meaningful only under the in-pool
    mask; if a token occurs twice, its first occurrence wins.
    """
    width = alternatives.size(1)
    rejected = accepted < width
    batch = torch.arange(len(accepted), device=accepted.device)
    matches = alternatives[batch, accepted.clamp_max(width - 1)] == correction[:, None]
    return rejected, rejected & matches.any(-1), matches.long().argmax(-1)


def probability_scores(hidden, accept, scores, logp, w, alpha, gap_weight=None, position_weight=None):
    """Return (accept + hidden @ w, scores + scale * logp).

    ``scale`` is ``alpha``, optionally increased by a term in the drafter's
    log-probability gap and by a per-position weight.
    """
    scale = alpha
    if gap_weight is not None:
        # The alternatives arrive in descending drafter order with the held token
        # removed, so this is the gap between the two best alternatives.
        gap = (logp[..., 0] - logp[..., 1]).tanh()
        scale = scale + gap_weight * gap.unsqueeze(-1)
    if position_weight is not None:
        scale = scale + position_weight[:scores.shape[-2]].unsqueeze(-1)
    return accept + hidden.float() @ w, scores + scale * logp


class ProbabilityRoutingHead(nn.Module):
    """Fitted weights for ``probability_scores``, held as FP32 buffers.

    ``_apply`` is overridden so the buffers stay FP32 when the surrounding
    drafter is cast to BF16.
    """
    def __init__(self, state, width, positions, device):
        super().__init__()
        self.margin_count = state['margin_count']
        if self.margin_count not in (4, 8) or state['positions'] != positions:
            raise ValueError('Incompatible routing margin or proposal count')
        self.positions = positions
        for key, shape in [('w', (width,)), ('alpha', ()), ('gap_weight', ()), ('position_weight', (positions,))]:
            value = state.get(key)
            if value is None and key in ('gap_weight', 'position_weight'):
                self.register_buffer(key, None, persistent=False)
                continue
            if not isinstance(value, torch.Tensor) or value.shape != shape or not torch.isfinite(value).all():
                raise ValueError('Invalid probability-head weight: ' + key)
            self.register_buffer(key, value.to(device=device, dtype=torch.float32), persistent=False)

    def _apply(self, fn, recurse=True):
        saved = dict(self.named_buffers(recurse=False))
        super()._apply(fn, recurse)
        for key, value in saved.items():
            current = getattr(self, key)
            if current.dtype != torch.float32:
                setattr(self, key, value.to(device=current.device, dtype=torch.float32))
        return self

    def forward(self, hidden, accept, scores, logp):
        return probability_scores(hidden, accept, scores, logp, self.w, self.alpha,
                                  self.gap_weight, self.position_weight)


def probe_fingerprint(weights):
    """SHA-256 of the six probe tensors in BF16. It ties a probability head to the probe it was fitted on."""
    digest = hashlib.sha256()
    for key in PROBE_KEYS:
        value = weights[key].detach().to(device='cpu', dtype=torch.bfloat16)
        digest.update(key.encode())
        digest.update(value.reshape(-1).contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def attach_probability_head(base, state):
    """Install the head on ``base`` after checking that it was fitted for this tap and this probe."""
    if state['tap'] != base.config.probe_layer:
        raise ValueError('Probability head and verifier tap disagree')
    if probe_fingerprint(dict(base.named_parameters())) != state['probe_fingerprint']:
        raise ValueError('Probability head belongs to a different base probe')
    base.probability_head = ProbabilityRoutingHead(state, base.config.hidden_size,
        base.config.block_size - 1, base.probe_down.weight.device)
    base.probability_head.metadata = {k: v for k, v in state.items() if not isinstance(v, torch.Tensor)}


def install_probe(base, weights):
    parameters = dict(base.named_parameters())
    if set(weights) != set(PROBE_KEYS):
        raise ValueError('Expected only the six routing-probe tensors')
    with torch.no_grad():
        for key, value in weights.items():
            if parameters[key].shape != value.shape or not torch.isfinite(value).all():
                raise ValueError('Invalid routing-probe tensor: '+key)
            parameters[key].copy_(value)
