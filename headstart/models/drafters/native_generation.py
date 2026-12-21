"""Independent native forward/decoding oracle, without parallel-runtime code."""
import torch

from headstart.models.drafters.generalized_drafter import Proposal
from headstart.runtime.decoding.context_kv import taps
from headstart.runtime.decoding.graphed import DynamicTarget


def native_proposal(native, kind, anchor, position, features):
    rows = 8 if kind == 'dflash2' else 7
    b = anchor.numel()
    ids = anchor.new_full((b, rows), native.mask_token_id)
    ids[:, 0] = anchor
    context_positions = torch.arange(features.shape[1], device=ids.device)[None].expand(b, -1)
    positions = torch.cat([context_positions,
        position.reshape(b, 1) + torch.arange(rows, device=ids.device)[None]], 1)
    args = dict(position_ids=positions, noise_embedding=native.embed_tokens(ids), use_cache=False)
    if kind == 'dflash2':
        hidden = native(target_hidden=features, **args)[:, 1:]
        logits = native.compute_logits(hidden, native.lm_head)
        tokens = native.candidate_selector.select(hidden, logits, anchor, 0.)[0]
    else:
        hidden = native._forward_backbone(target_hidden_states=features, **args)
        tokens, logits = native.sample_draft_tokens(native.compute_logits(hidden),
            first_prev_token_ids=anchor, temperature=0., hidden_states=hidden)
    return Proposal(tokens, logits)


@torch.inference_mode()
def native_generate(native, kind, target, ids, max_new, stops, *, return_stats=False, on_cycle=None, matched_attention=False):
    if max_new < 1:
        raise ValueError('Require positive output cap')
    runner = DynamicTarget(target, last_prefill_logit=True, matched_attention=matched_attention)
    length = ids.shape[1]
    out = runner.prefill(ids, torch.arange(length, device=ids.device)[None])
    features = taps(out.hidden_states, native.target_layer_ids)
    anchor = out.logits[:, -1].argmax(-1)
    output = torch.cat([ids, anchor[:, None]], 1)
    start = length
    acceptance_lengths = []
    while output.shape[1] < length+max_new and int(anchor) not in stops:
        proposal = native_proposal(native, kind, anchor, anchor.new_tensor([start]), features[:, :start])
        block = torch.cat([anchor[:, None], proposal.tokens], 1)
        out = runner.verify(block, (start+torch.arange(8, device=ids.device))[None], start)
        posterior = out.logits.argmax(-1)
        accepted = int((block[:, 1:] == posterior[:, :-1]).long().cumprod(1).sum())
        emitted = torch.cat([block[:, 1:1+accepted], posterior[:, accepted:accepted+1]], 1)
        emitted = emitted[:, :length+max_new-output.shape[1]]
        for i, token in enumerate(emitted[0].tolist()):
            if token in stops:
                emitted = emitted[:, :i+1]
                break
        produced = emitted.shape[1]
        if on_cycle is not None and produced == accepted + 1 and output.shape[1] + produced < length + max_new and int(emitted[0, -1]) not in stops:
            on_cycle(block, proposal.logits, out.hidden_states, accepted, int(posterior[0, accepted]))
        acceptance_lengths.append(produced)
        output = torch.cat([output, emitted], 1)
        features = torch.cat([features[:, :start], taps(out.hidden_states, native.target_layer_ids)[:, :produced]], 1)
        start += produced
        runner.crop(start)
        anchor = output[:, -1]
    if return_stats:
        from types import SimpleNamespace
        return SimpleNamespace(output_ids=output, acceptance_lengths=acceptance_lengths)
    return output
