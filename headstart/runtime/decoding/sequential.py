"""Sequential baselines with standard drafter and commit operations."""
from pathlib import Path
from types import MethodType

import torch
from headstart.models.drafters.load_pair import generalized_model
from headstart.runtime.decoding.parallel_cycle import AdaptiveFusedCycle, NativePrefillStaticTarget, TimedNativeFused
from headstart.runtime.decoding.fused import dflash_generate_fused
from headstart.runtime.decoding.parallel_cycle import GeneralizedCycle
from headstart.runtime.decoding.graphed import DFlashDraftGraph
from headstart.checkpoint_io import file_sha256

def build(pair, target, capacity, windows, *, verifier_attention=None):
    if windows or capacity != 2048:
        raise ValueError('This evaluation requires fixed 2,048-token CUDA graphs')
    from headstart.eval.campaign import model_plan
    config = model_plan()['pairs'][pair]
    spec = config['spec']
    width = spec['block_size']
    if spec['layout'] in ('fusion', 'collected'):
        from dflash.model import DFlashDraftModel
        path = Path(config['native'])
        for filename, sha in config['native_hashes'].items():
            assert file_sha256(path/filename) == sha
        draft = DFlashDraftModel.from_pretrained(str(path), attn_implementation='sdpa',
            dtype=torch.bfloat16).to(target.device).eval().requires_grad_(False)
        assert draft.block_size == draft.config.block_size == width, 'Native checkpoint block width mismatch'
        runner = TimedNativeFused(draft, target,
            NativePrefillStaticTarget(target, capacity + 2*width, width, use_graph=False),
            DFlashDraftGraph(draft, target, capacity + 2*width, use_graph=False),
            capacity + width, use_graph=True)
        def generate(ids, cap, stops):
            return dflash_generate_fused(runner, ids, cap, stops, record_events=False)
        weights = str(path)
    else:
        model = generalized_model(spec, target)
        runner = GeneralizedCycle(model, target, capacity, 4, bonus_count=4, native=True)
        runner.close()
        runner.stream = None
        runner.events.clear()
        runner._cycle = MethodType(AdaptiveFusedCycle._cycle, runner)
        assert runner._finish_cycle.__func__ is GeneralizedCycle._finish_cycle
        assert not runner.fused_proposals and not runner.direct_selection
        assert all(not getattr(layer, 'fused_conv', False) and not layer.self_attn.rotary_rows for layer in model.base.body)
        generate = runner.generate
        weights = spec['draft']
    assert runner.Bk == width
    assert getattr(target, '_static_verifier_backend', None) == verifier_attention
    assert (runner.runner.flash_offsets is not None) == bool(verifier_attention)
    return runner, generate, weights
