"""Low-rank residual adapter in front of the verifier readout, used to predict the bonus token."""
from pathlib import Path

import torch
from torch import nn

from headstart.checkpoint_io import file_sha256


class BonusReadout(nn.Module):
    """Applies ``readout`` to the hidden state plus a low-rank residual."""
    def __init__(self, readout, width, rank):
        super().__init__()
        self.readout = readout
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)

    def forward(self, hidden):
        return self.readout(hidden + self.up(self.down(hidden)))


def install_bonus_adapter(runner, checkpoint):
    """Wrap ``runner.readout`` with the adapter described by ``checkpoint`` (path, sha256, rank).

    Call once, before the runner's graph is captured. The wrapped readout is
    reused as is, not copied.
    """
    if runner.graph is not None or getattr(runner, 'native_mode', False):
        raise ValueError('Bonus prediction requires an uncaptured parallel runner')
    path = Path(checkpoint['path'])
    if file_sha256(path) != checkpoint['sha256']:
        raise ValueError(f'Bonus adapter checksum mismatch: {path}')
    state = torch.load(path, weights_only=True, map_location='cpu')
    weight = runner.readout.head.weight
    width = weight.shape[1]
    rank = checkpoint['rank']
    if set(state) != {'down.weight', 'up.weight'} or (
        state['down.weight'].shape != (rank, width) or state['up.weight'].shape != (width, rank)
    ):
        raise ValueError(f'Incompatible bonus adapter: {path}')
    module = BonusReadout(runner.readout, width, rank)
    for linear, key in ((module.down, 'down.weight'), (module.up, 'up.weight')):
        linear.to(device=weight.device, dtype=weight.dtype)
        linear.load_state_dict({'weight': state[key]})
    runner.readout = module.eval().requires_grad_(False)
