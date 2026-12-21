"""Vanilla DFlash generate with CUDA-synced draft/verify timers and rejection logs.

Faithful copy of z-lab/dflash `dflash_generate` (greedy + sampling), plus
instrumentation only. No architecture changes.
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import torch
from torch import nn
from transformers.cache_utils import LinearAttentionCacheLayerMixin

from headstart.vendor.dflash.model import (
    DFlash2DraftModel,
    _crop_to,
    _cuda_time,
    _draft_value,
    _make_cache,
    _output_head,
    _raw_input_embeddings,
    _rejection_sample,
    _sampling_probs,
    _sample_probs,
    _validate_sampling,
    extract_context_feature,
    sample,
)


def _sync_time() -> float:
    if not torch.cuda.is_available():  # CPU tests: the dflash timer assumes a GPU
        return time.perf_counter()
    return _cuda_time()


def _recurrent_states(cache) -> list[dict]:
    """Recurrent states of the cache's linear-attention layers (Qwen3.5-family targets).

    `crop` rolls back KV and conv states but not these, so a verify pass that ends in a
    rejection leaves them advanced over the rejected tokens. Empty for plain-attention targets.
    """
    return [
        layer.recurrent_states
        for layer in getattr(cache, "layers", [])
        if isinstance(layer, LinearAttentionCacheLayerMixin)
        and any(layer.is_recurrent_states_initialized.values())
    ]


@torch.inference_mode()
def dflash_generate_profiled(
    model,
    target: nn.Module,
    input_ids: torch.LongTensor,
    max_new_tokens: int,
    stop_token_ids: list[int] | None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    block_size: int | None = None,
    record_events: bool = True,
    log_topk: int = 0,
    on_cycle=None,
    device_timing: bool = False,
    full_terminal_blocks: bool = False,
):
    """Same token-level behavior as vanilla DFlash, with per-cycle timings.

    `model` is the fast draft model; `target` is the main model.

    Cycle record fields
    -------------------
    start            : sequence index of the block anchor (previous bonus)
    verify_size      : B' <= block_size for this cycle
    proposed_block   : [anchor, d_1, ..., d_{B'-1}] actually verified
    accepted_drafts  : first mismatch index among drafts; == gamma on full accept
    r                : rejection position in the block (anchor is 0). None if
                       every draft token was accepted.
    bonus            : target token written at the first mismatch / after the block
    produced         : tokens committed this cycle (paper τ for this cycle)
    T_draft          : wall-clock for one full draft block pass (CUDA-synced)
    T_verify         : wall-clock for one target verification pass
    T_commit         : linear-attention targets only (0.0 otherwise). After a rejection
                       the recurrent states are restored to their saved pre-verify values and
                       the target is re-run on the committed prefix of the block; this is
                       the save + restore + re-run time. An engine with per-token
                       state checkpoints would not pay it, so it is kept out of T_verify.
    is_rejection     : accepted_drafts < gamma
    follows_rejection: this cycle's draft is a post-rejection redraft
    draft_topk_ids / draft_topk_logprobs : only when log_topk > 0. Per draft
                       position d_1..d_gamma, the drafter's top-k token ids and
                       log-probs (temperature-1 softmax), best first. Extracted
                       outside the T_draft timer. For a DFlash 2 drafter these
                       are the unary (pre-selector) logits; the proposed token
                       is the selector's pick and need not be top-1.
    drafter_kind     : "dflash2" when the draft came from a DFlash2DraftModel
                       (candidate selector), else "dflash".
    target_topk_ids / target_topk_logprobs : only when log_topk > 0. The
                       verify pass's top-k per block index 0..B'-1; entry i
                       predicts block position i + 1 given proposed_block[: i + 1].
                       For i >= r these are the target's *stale* predictions
                       (conditioned on the rejected token). Outside T_verify.

    `on_cycle(record, block_output_ids, draft_logits, output)` is called outside
    the timers for every recorded draft cycle (exp4 uses it to read the verify
    pass's per-layer hidden states). It must not modify its arguments.
    """
    _validate_sampling(temperature, top_p, top_k)
    # Shapes use: L=prompt length, B=verify size, V=vocabulary, D=hidden width.
    # input_ids: [1, L].
    num_input_tokens = input_ids.shape[1]
    # Maximum total length, including the prompt.
    max_length = num_input_tokens + max_new_tokens

    # Maximum tokens verified per cycle (often 16).
    block_size = model.block_size if block_size is None else block_size

    # Preallocate tokens and absolute positions: [1, L + max_new_tokens + 1].
    output_ids = torch.full(
        (1, max_length + (block_size if full_terminal_blocks else 0) + 1),
        model.mask_token_id,
        dtype=torch.long,
        device=target.device,
    )
    position_ids = torch.arange(output_ids.shape[1], device=target.device).unsqueeze(0)
    # KV caches store prior attention keys/values to avoid recomputation.
    past_key_values_target = _make_cache(target.config)
    past_key_values_draft = _make_cache(model.config)

    # Prefill = process the prompt once; logits are token scores: [1, 1, V].
    prefill_start = _sync_time()
    output = target(
        input_ids,
        position_ids=position_ids[:, :num_input_tokens],
        past_key_values=past_key_values_target,
        use_cache=True,
        logits_to_keep=1,
        output_hidden_states=block_size > 1,
    )

    output_ids[:, :num_input_tokens] = input_ids
    # First sampled token: [1, 1].
    output_ids[:, num_input_tokens : num_input_tokens + 1] = sample(
        output.logits, temperature, top_p, top_k
    )
    if block_size > 1:
        # Selected target-layer features passed to the draft: [1, C, D_ctx].
        target_hidden = extract_context_feature(output.hidden_states, model.target_layer_ids)
        # Remove any cache entries beyond the committed prompt.
        _crop_to(past_key_values_target, num_input_tokens)
    time_to_first_token = _sync_time() - prefill_start

    decode_start = _sync_time()
    acceptance_lengths = []
    cycles = []
    # `start` points to the committed token used as this cycle's anchor.
    start = num_input_tokens
    stop_tokens = (
        torch.tensor(stop_token_ids, dtype=output_ids.dtype, device=output_ids.device)
        if stop_token_ids is not None
        else None
    )

    stopped = stop_tokens is not None and torch.isin(output_ids[:, start], stop_tokens).any()
    prev_was_rejection = False

    while start + 1 < max_length and not stopped:
        # B includes the anchor; gamma (γ) = B - 1 speculative draft tokens.
        verify_size = block_size if full_terminal_blocks else min(block_size, max_length - start)
        gamma = verify_size - 1
        # block_output_ids/block_position_ids: [1, B].
        block_output_ids = output_ids[:, start : start + verify_size].clone()
        block_position_ids = position_ids[:, start : start + verify_size]

        T_draft = 0.0
        draft_events = verify_events = None
        draft_logits = None
        if verify_size > 1:
            t0 = _sync_time()
            if device_timing and input_ids.device.type == 'cuda':
                draft_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                draft_events[0].record()
            # Embed the anchor and masked draft placeholders: [1, B, D_target].
            noise_embedding = _raw_input_embeddings(
                target,
                block_output_ids,
                float(_draft_value(model.config, "input_embedding_scale", 1.0)),
            )
            draft_hidden = model(
                target_hidden=target_hidden,
                noise_embedding=noise_embedding,
                position_ids=position_ids[:, start - target_hidden.shape[1] : start + verify_size],
                past_key_values=past_key_values_draft,
                use_cache=True,
            )[:, 1 - verify_size :, :]  # [1, gamma, D_draft]
            # Discard uncommitted draft-cache positions.
            _crop_to(past_key_values_draft, start)
            if isinstance(model, DFlash2DraftModel):
                # Same computation as model.propose(), unrolled so the unary
                # logits stay available for --log-topk. draft_logits: [1, gamma, V].
                draft_logits = model.compute_logits(draft_hidden, _output_head(target))
                # draft_tokens: [1, gamma] = the selector's path through the
                # per-position top-k (not the argmax chain).
                draft_tokens, draft_indices, draft_probs = model.candidate_selector.select(
                    draft_hidden,
                    draft_logits,
                    block_output_ids[:, 0],
                    temperature,
                )
                block_output_ids[:, 1:] = draft_tokens
            else:
                # draft_logits/draft_probs: [1, gamma, V].
                draft_logits = model.compute_logits(draft_hidden, _output_head(target))
                if temperature > 0:
                    draft_probs = _sampling_probs(draft_logits, temperature, top_p, top_k)
                    block_output_ids[:, 1:] = _sample_probs(draft_probs)
                    draft_indices = None
                else:
                    block_output_ids[:, 1:] = torch.argmax(draft_logits, dim=-1)
            if draft_events is not None:
                draft_events[1].record()
            T_draft = _sync_time() - t0

        topk_ids = topk_logprobs = None
        if record_events and log_topk > 0 and draft_logits is not None:
            # Outside the timers: [gamma, k] ids and log-probs, best first.
            top = torch.log_softmax(draft_logits[0].float(), dim=-1).topk(log_topk, dim=-1)
            topk_ids = top.indices.tolist()
            topk_logprobs = [[round(x, 4) for x in row] for row in top.values.tolist()]

        # Linear-attention targets: save the recurrent states so a rejection can be undone.
        T_commit = 0.0
        recurrent = _recurrent_states(past_key_values_target) if verify_size > 1 else []
        if recurrent:
            t_snap = _sync_time()
            saved_recurrent_states = [
                {i: s.clone() for i, s in states.items() if s is not None} for states in recurrent
            ]
            T_commit += _sync_time() - t_snap

        t1 = _sync_time()
        if device_timing and input_ids.device.type == 'cuda':
            verify_events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            verify_events[0].record()
        # Verify all B positions in one target pass; logits: [1, B, V].
        output = target(
            block_output_ids,
            position_ids=block_position_ids,
            past_key_values=past_key_values_target,
            use_cache=True,
            output_hidden_states=verify_size > 1,
        )
        if verify_events is not None:
            verify_events[1].record()
        T_verify = _sync_time() - t1

        target_topk_ids = target_topk_logprobs = None
        if record_events and log_topk > 0 and verify_size > 1:
            # Outside the timers: [B, k] ids and log-probs, best first.
            top = torch.log_softmax(output.logits[0].float(), dim=-1).topk(log_topk, dim=-1)
            target_topk_ids = top.indices.tolist()
            target_topk_logprobs = [[round(x, 4) for x in row] for row in top.values.tolist()]

        if temperature > 0:
            # target_probs: [1, B, V].
            target_probs = _sampling_probs(output.logits, temperature, top_p, top_k)
            if verify_size > 1:
                # Rejection sampling accepts a draft prefix without bias.
                # `bonus` is the target correction/next token; both outputs are scalars.
                acceptance_length, bonus = _rejection_sample(
                    block_output_ids[:, 1:],
                    target_probs,
                    draft_probs,
                    draft_indices,
                )
            else:
                acceptance_length = 0
                bonus = _sample_probs(target_probs[:, -1])[0]
        else:
            # Greedy target choices: [1, B].
            posterior = torch.argmax(output.logits, dim=-1)
            if verify_size > 1:
                # Accept the longest matching draft prefix.
                acceptance_length = (
                    (block_output_ids[:, 1:] == posterior[:, :-1]).cumprod(dim=1).sum(dim=1)[0].item()
                )
            else:
                acceptance_length = 0
            bonus = posterior[:, acceptance_length][0]

        bonus_id = int(bonus.item()) if torch.is_tensor(bonus) else int(bonus)
        # Commit accepted drafts, then the target bonus; the anchor was already committed.
        output_ids[:, start : start + acceptance_length + 1] = block_output_ids[:, : acceptance_length + 1]
        output_ids[:, start + acceptance_length + 1] = bonus
        # New tokens this cycle: accepted drafts + one bonus (anchor excluded).
        produced = min(acceptance_length + 1, max_length - start - 1)
        if stop_tokens is not None:
            stop_indices = torch.isin(
                output_ids[0, start + 1 : start + produced + 1], stop_tokens
            ).nonzero(as_tuple=True)[0]
            if stop_indices.numel() > 0:
                produced = stop_indices[0].item() + 1
                stopped = True

        if recurrent and produced < verify_size:
            # The verify pass advanced the recurrent states over uncommitted tokens. Roll the
            # whole block back and re-run the target on the committed prefix block[:produced].
            t2 = _sync_time()
            _crop_to(past_key_values_target, start)
            for states, saved in zip(recurrent, saved_recurrent_states):
                for i, s in saved.items():
                    states[i].copy_(s)
            target(
                block_output_ids[:, :produced],
                position_ids=block_position_ids[:, :produced],
                past_key_values=past_key_values_target,
                use_cache=True,
            )
            T_commit += _sync_time() - t2

        # Rejection means at least one of the gamma drafts was not accepted.
        is_rejection = verify_size > 1 and acceptance_length < gamma
        # r is the rejected token's block index; index 0 is the anchor.
        r = (1 + int(acceptance_length)) if is_rejection else None

        if record_events:
            cycles.append(
                {
                    "start": int(start),  # sequence index of this cycle's anchor (last committed token)
                    "verify_size": int(verify_size),  # B: anchor + drafts verified together this cycle
                    "gamma": int(gamma),  # number of speculative draft tokens proposed (B - 1)
                    "proposed_block": block_output_ids[0].tolist(),  # [anchor, d_1, ..., d_gamma] sent to the target for verification
                    "accepted_drafts": int(acceptance_length),  # count of draft tokens matching the target, from the left; == gamma on full accept
                    "r": r,  # block index (anchor=0) of the first rejected draft; None if fully accepted
                    "bonus": bonus_id,  # target's own token: the correction at rejection, or its next token on full accept
                    "produced": int(produced),  # tokens committed this cycle = accepted_drafts + bonus (paper's tau)
                    "T_draft": float(T_draft),  # CUDA-synced wall-clock time for the draft model's forward pass
                    "T_verify": float(T_verify),  # CUDA-synced wall-clock time for the target model's verification pass
                    "T_commit": float(T_commit),  # linear-attention targets: save + rollback + re-run on the committed prefix; else 0.0
                    "is_rejection": bool(is_rejection),  # True if any draft token was rejected (accepted_drafts < gamma)
                    "follows_rejection": bool(prev_was_rejection and verify_size > 1),  # True if the prior cycle rejected and this cycle redrafted
                    "drafter_kind": "dflash2" if isinstance(model, DFlash2DraftModel) else "dflash",  # DFlash 2 proposes the selector path, not the argmax chain
                }
            )
            if topk_ids is not None:
                cycles[-1]["draft_topk_ids"] = topk_ids  # [gamma][k] drafter top-k token ids per draft position
                cycles[-1]["draft_topk_logprobs"] = topk_logprobs  # [gamma][k] matching log-probs
            if verify_events is not None:
                cycles[-1]['verify_gpu_ms'] = verify_events[0].elapsed_time(verify_events[1])
                cycles[-1]['native_draft_gpu_ms'] = (draft_events[0].elapsed_time(draft_events[1])
                                                    if draft_events is not None else 0.)
            if target_topk_ids is not None:
                cycles[-1]["target_topk_ids"] = target_topk_ids  # [B][k] target top-k from the verify pass; row i predicts block index i + 1
                cycles[-1]["target_topk_logprobs"] = target_topk_logprobs  # [B][k] matching log-probs
            if on_cycle is not None and verify_size > 1:
                on_cycle(cycles[-1], block_output_ids, draft_logits, output)

        # The bonus becomes the next cycle's anchor.
        start += produced
        # Keep only attention state for the committed prefix.
        _crop_to(past_key_values_target, start)
        acceptance_lengths.append(produced)

        if verify_size > 1:
            # Context retained for committed positions: [1, produced, D_ctx].
            target_hidden = extract_context_feature(output.hidden_states, model.target_layer_ids)[
                :, :produced, :
            ]

        prev_was_rejection = is_rejection

    output_ids = output_ids[:, : min(start + 1, max_length)]
    num_output_tokens = output_ids.shape[1] - num_input_tokens
    total_decode_time = _sync_time() - decode_start

    return SimpleNamespace(
        output_ids=output_ids,
        num_input_tokens=num_input_tokens,
        num_output_tokens=num_output_tokens,
        time_to_first_token=time_to_first_token,
        time_per_output_token=(total_decode_time / num_output_tokens) if num_output_tokens else float("inf"),
        total_decode_time=total_decode_time,
        acceptance_lengths=acceptance_lengths,
        cycles=cycles,
    )
