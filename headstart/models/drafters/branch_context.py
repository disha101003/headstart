"""Checkpoint-compatible verifier tap projection shared by DFlash and DSpark loaders."""
import copy

import torch
from torch import nn
from torch.nn import functional as F


H28_CONTEXT = 'h34-from-h28'
LEGACY_CONTEXT = 'omit-late'


def early_context_policy(config):
    """Name of the policy that applies to a drafter configuration."""
    taps = [n+1 for n in config.target_layer_ids]
    return (H28_CONTEXT if config.probe_layer == 28 and
            [n for n in taps if n > config.probe_layer] == [34] else LEGACY_CONTEXT)


def early_projection(model, hidden):
    """Fuse the available taps; under ``h34-from-h28`` also fill the layer-34 slot from layer 28.

    The actual layer-34 state is never read here, even if ``hidden`` contains it.
    """
    if early_context_policy(model.base.config) != H28_CONTEXT:
        return model.early_fc(torch.cat([hidden[n] for n in model.early_layers], -1))
    width = model.base.config.hidden_size
    weights, features = [], []
    for index, layer in enumerate(n+1 for n in model.base.config.target_layer_ids):
        if layer > model.base.config.probe_layer:
            weights.append(model.base.fc.weight[:, index*width:(index+1)*width])
            features.append(hidden[model.base.config.probe_layer])
        else:
            column = model.early_layers.index(layer)
            weights.append(model.early_fc.weight[:, column*width:(column+1)*width])
            features.append(hidden[layer])
    # The inference runtime may store the concatenated weight once as
    # ``_inference_early_weight`` instead of rebuilding it on every call.
    packed = getattr(model, '_inference_early_weight', None)
    return F.linear(torch.cat(features, -1), torch.cat(weights, -1) if packed is None else packed)


class BranchDrafter(nn.Module):
    """Wraps a drafter backbone (``self.base``) and adds the early-context projection.

    The backbone supplies ``config``, the tap fusion layer ``fc`` and its
    ``hidden_norm``. Subclasses implement the drafting passes.
    """
    supported_block_sizes = (8,)

    def __init__(self, drafter):
        super().__init__()
        if drafter.config.block_size not in self.supported_block_sizes:
            raise ValueError(f'{type(self).__name__} requires a base checkpoint with block size '
                             f'in {self.supported_block_sizes}')
        if not drafter.config.probe_alternative_blend:
            raise ValueError('The routing probe must score alternative tokens')
        if drafter.config.context_window <= 0:
            raise ValueError('A positive context window is required')
        self.base = drafter
        self.base.config.parallel_context_policy = early_context_policy(drafter.config)
        cfg = drafter.config
        # target_layer_ids are zero-based verifier layer indices. Taps are keyed
        # by the number of completed layers, hence n+1. Keep the taps that exist
        # once the verifier has reached the probe layer.
        self.early_layers = [n+1 for n in cfg.target_layer_ids if n+1 <= cfg.probe_layer]
        if not self.early_layers:
            raise ValueError('No verifier taps are available at the probe layer')
        D = cfg.hidden_size
        # A separate projection over the available taps, initialized from the
        # matching columns of the drafter's own fusion layer. The fusion layer
        # itself is left unchanged.
        columns = torch.cat([drafter.fc.weight[:, i*D:(i+1)*D]
                             for i, n in enumerate(cfg.target_layer_ids) if n+1 <= cfg.probe_layer], dim=1)
        self.early_fc = nn.Linear(len(self.early_layers)*D, D, bias=False,
                                  device=columns.device, dtype=columns.dtype)
        with torch.no_grad():
            self.early_fc.weight.copy_(columns)
        self.early_norm = copy.deepcopy(drafter.hidden_norm)

    def early_context(self, hidden: dict[int, torch.Tensor]) -> torch.Tensor:
        """Drafter context from the verifier taps available when drafting starts."""
        return self.early_norm(early_projection(self, hidden))
