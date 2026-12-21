"""Loss for ranking correction candidates from frozen drafter trajectories."""

import torch
from torch.nn import functional as F


def labels(accepted, candidates, correction):
    positions = torch.arange(candidates.shape[1], device=accepted.device)[None]
    observed = positions <= accepted[:, None]
    agreement = positions < accepted[:, None]
    rejected = accepted < candidates.shape[1]
    at = candidates[torch.arange(len(accepted), device=accepted.device), accepted.clamp_max(candidates.shape[1]-1)]
    matches = at == correction[:, None]
    in_pool = rejected & matches.any(-1)
    return observed, agreement, rejected, in_pool, matches.long().argmax(-1)


def routing_log_mass(accept_logits, alternative_scores):
    log_accept = F.logsigmoid(accept_logits)
    previous = F.pad(log_accept.cumsum(1)[:, :-1], (1, 0))
    return (previous + F.logsigmoid(-accept_logits)).unsqueeze(-1) + alternative_scores.log_softmax(-1)


def ranking_loss(accept_logits, scores, accepted, candidates, correction, budget):
    observed, agreement, _, in_pool, correct_index = labels(accepted, candidates, correction)
    loss = (F.binary_cross_entropy_with_logits(accept_logits, agreement.float(), reduction='none')
            * observed).sum(dim=1).mean()
    if not in_pool.any():
        return loss
    position = accepted[in_pool]
    idx = torch.arange(len(position), device=position.device)
    correct = correct_index[in_pool]
    local = scores[in_pool][idx, position]
    log_mass = routing_log_mass(accept_logits[in_pool], scores[in_pool]).flatten(1)
    chosen = position * scores.shape[-1] + correct
    # Compare the correct pair to the last competitor that can take a serving slot.
    competitors = log_mass.scatter(1, chosen[:, None], -torch.inf)
    boundary = competitors.topk(budget).values[:, -1]
    penalty = F.softplus(boundary - log_mass[idx, chosen] + 0.3).mean()
    return loss + F.cross_entropy(local, correct) + penalty
