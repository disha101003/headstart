"""DSpark B8 fused selected-logit lookup and vanilla Markov readout, greedy BF16."""
from types import MethodType

import torch
import triton
import triton.language as tl


@triton.jit
def _tile_winner(values, ids, block, scores, winners, N: tl.constexpr):
    value = tl.max(values, axis=0)
    winner = tl.min(tl.where(values == value, ids, N), axis=0)
    tl.store(scores + block, value)
    tl.store(winners + block, winner)


@triton.jit
def _markov_bias(W1, W2, previous, ids, V: tl.constexpr, R: tl.constexpr):
    rank = tl.arange(0, R)
    emb = tl.load(W1 + previous * R + rank).to(tl.float32)
    weight = tl.load(W2 + ids[:, None] * R + rank[None, :], ids[:, None] < V, 0).to(tl.float32)
    return tl.sum(weight * emb[None, :], axis=1).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _correct_row(Unary, Which, Prev, W1, W2, Logits, Scores, Winners,
                 BranchStride: tl.constexpr, V: tl.constexpr, R: tl.constexpr, N: tl.constexpr):
    block = tl.program_id(0)
    ids = block * N + tl.arange(0, N)
    branch = tl.load(Which)
    unary = tl.load(Unary + branch * BranchStride + ids, ids < V, 0).to(tl.float32)
    bias = _markov_bias(W1, W2, tl.load(Prev), ids, V, R)
    corrected = (unary + bias).to(tl.bfloat16).to(tl.float32)
    tl.store(Logits + ids, corrected, ids < V)
    _tile_winner(tl.where(ids < V, corrected, -float('inf')), ids, block, Scores, Winners, V)


@triton.jit
def _finish_row(Scores, Winners, Output, Count: tl.constexpr, Width: tl.constexpr):
    j = tl.arange(0, Width)
    scores = tl.load(Scores + j, j < Count, -float('inf'))
    best = tl.argmax(scores, axis=0, tie_break_left=True)
    tl.store(Output, tl.load(Winners + best))


def fused_readout(head, unary, which, anchor, logits, tokens, scores, winners):
    # unary is [1, branches, 7, vocab], already projected during overlap.
    v = unary.size(-1)
    blocks = triton.cdiv(v, 32)
    for row in range(7):
        previous = anchor if row == 0 else tokens[0, row-1]
        _correct_row[(blocks,)](unary[0, 0, row], which, previous, head.markov_w1.weight,
            head.markov_w2.weight, logits[0, row], scores, winners,
            unary.stride(1), v, head.markov_rank, 32, enable_fp_fusion=False)
        _finish_row[(1,)](scores, winners, tokens[0, row], blocks, triton.next_power_of_2(blocks))


def install(runner, *, selected_vocab=False, markov_kernel=False):
    """Install the selected-branch readout on the parallel DSpark model."""
    native = runner.model.base.native
    head = native.markov_head
    v = native.config.vocab_size
    if ((not selected_vocab and not hasattr(runner, 'selected_unary')) or runner.graph is not None
            or head.markov_head_type != 'vanilla' or head.markov_w2.bias is not None
            or head.markov_rank != 256 or not all(
                w.is_contiguous() and w.dtype == torch.bfloat16 and w.shape == (v, 256)
                for w in (head.markov_w1.weight, head.markov_w2.weight))
            or runner.next_logits.shape != (1, 7, v) or not runner.next_logits.is_contiguous()):
        raise ValueError('Expected uncaptured BF16 DSpark B8 with vocabulary projection on all branches')
    scores = torch.empty(triton.cdiv(v, 32), device=runner.device, dtype=torch.float32)
    winners = torch.empty_like(scores, dtype=torch.int32)
    generator = torch.Generator(device=runner.device).manual_seed(46)
    # Compare the entire corrected distribution and the seven predecessor-dependent
    # choices to native for selections from the start, middle, and end of the grid.
    branches = runner.budget + runner.bonus_count
    unary = torch.randn((1, branches, 7, v), dtype=torch.bfloat16, device=runner.device, generator=generator)
    for branch, anchor_id in ((0, 0), ((branches-1)//2, 127), (branches-1, v-1)):
        which = torch.tensor([branch], device=runner.device)
        anchor = torch.tensor([anchor_id], device=runner.device)
        reference, logits = native.sample_draft_tokens(unary[:, branch], first_prev_token_ids=anchor, temperature=0.)
        actual, ids = torch.empty_like(logits), torch.empty_like(reference)
        fused_readout(head, unary, which, anchor, actual, ids, scores, winners)
        torch.testing.assert_close(ids, reference, rtol=0, atol=0)
        torch.testing.assert_close(actual, logits, rtol=0.016, atol=0.032)

    if selected_vocab or markov_kernel:
        only_branch = torch.zeros(1, dtype=torch.long, device=runner.device)
    if selected_vocab:
        from headstart.runtime.branch_selection import select_into
        runner.program.draft.return_hidden = True
        selected_hidden = runner.next_logits.new_empty((1, 7, native.config.hidden_size))

    if markov_kernel:
        sample_native = native.sample_draft_tokens

        def sample(self, base_logits, *, first_prev_token_ids, temperature=0., hidden_states=None):
            if (temperature != 0. or base_logits.shape != (1, 7, v)
                    or base_logits.dtype != torch.bfloat16 or not base_logits.is_contiguous()):
                return sample_native(base_logits, first_prev_token_ids=first_prev_token_ids,
                                     temperature=temperature, hidden_states=hidden_states)
            logits = torch.empty_like(base_logits)
            tokens = first_prev_token_ids.new_empty((1, 7))
            fused_readout(head, base_logits.unsqueeze(1), only_branch, first_prev_token_ids,
                          logits, tokens, scores, winners)
            return tokens, logits

        native.sample_draft_tokens = MethodType(sample, native)

    def select(self, which, needed):
        def readout():
            labels = torch.cat([self.pred[2], self.bonus_anchors], dim=1)
            anchor = labels.gather(1, which.reshape(1, 1))
            if selected_vocab:
                select_into(self.drafts, which, needed, selected_hidden)
                unary = native.compute_logits(native.norm(selected_hidden)).unsqueeze(1)
                index = only_branch
            else:
                assert self.drafts.shape == (1, self.budget + self.bonus_count, 7, v)
                assert self.drafts.stride(-1) == 1 and self.drafts.dtype == torch.bfloat16
                unary, index = self.drafts, which
            fused_readout(head, unary, index, anchor, self.next_logits, self.next_tokens, scores, winners)
        self._conditional(needed, readout)
    runner._select_next = MethodType(select, runner)
