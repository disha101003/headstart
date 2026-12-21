"""Load the routing probe shared by the decoding backends."""
import json
from pathlib import Path

import torch

from headstart.checkpoint_io import file_sha256
from headstart.models.routing_probe import attach_probability_head, install_probe


@torch.no_grad()
def install_routing_probe(base, folder):
    """Install both parts of the fitted routing probe before building the decoder."""
    folder = Path(folder)
    tap = base.config.probe_layer
    checkpoint = folder / f'H{tap}.pt'
    digest = file_sha256(checkpoint)
    if digest != json.loads((folder / 'fits.json').read_text())[str(tap)]:
        raise ValueError(f'Routing probe checksum mismatch: {checkpoint}')
    trained = torch.load(checkpoint, map_location='cpu', weights_only=True)
    install_probe(base, trained['base'])
    attach_probability_head(base, trained['head'])
    base.probability_head.eval()
    return dict(sha256=digest, step=trained['step'], tap=tap,
                trained_fingerprint=trained['head']['probe_fingerprint'])
