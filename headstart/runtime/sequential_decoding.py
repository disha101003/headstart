"""Sampling utilities shared by the verifier and sequential decoder."""
import torch


def probabilities(logits, temperature=1.0):
    """Temperature-scaled softmax in FP32."""
    if temperature <= 0:
        raise ValueError('Sampling requires positive temperature')
    return torch.softmax(logits.float() / temperature, dim=-1)


def categorical(probs, noise=None):
    """Sample from `probs` by an exponential race: no host synchronization, no data-dependent shapes."""
    if noise is None:
        noise = torch.empty_like(probs).exponential_()
    return (probs / noise).argmax(-1)
