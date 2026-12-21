"""DSpark readout that overlaps unary logits and defers only the Markov chain."""
from types import MethodType

import torch

from headstart.models.drafters.generalized_drafter import Proposal


def enable_deferred_markov(runner):
    """Run the native vanilla chain only for an exactly matched branch.

    Body, normalization and vocabulary projection remain on the speculative
    stream. The seven dependent Markov steps run after branch selection, using
    that branch's saved anchor. Initial/fallback proposals remain native.
    """
    d = runner.model.base
    if runner.graph is not None or runner.native_mode:
        raise ValueError('Enable on a parallel runner before graph capture')
    if d.kind != 'dspark' or d.native.config.markov_head_type != 'vanilla':
        raise ValueError('Deferred Markov readout requires vanilla DSpark')
    program = runner.program.draft
    if not hasattr(program, 'return_hidden') or program.return_hidden:
        raise ValueError('Install enable_complete first, without another readout override')
    program.return_hidden = True
    body = program.forward

    def unary(self, *args, **kwargs):
        hidden = body(*args, **kwargs)
        batch, branches, rows, width = hidden.shape
        normalized = d.native.norm(hidden.reshape(batch * branches, rows, width))
        return d.native.compute_logits(normalized).reshape(batch, branches, rows, -1)

    program.forward = MethodType(unary, program)
    runner.selected_unary = torch.empty_like(runner.next_logits)

    def select(self, which, needed):
        def readout():
            if self.device.type == 'cuda':
                from headstart.runtime.branch_selection import select_into
                select_into(self.drafts, which, needed, self.selected_unary)
            else:
                self.selected_unary.copy_(self.drafts[:, which[0]])
            labels = torch.cat([self.pred[2], self.bonus_anchors], 1)
            anchor = labels.gather(1, which.reshape(1, 1)).flatten()
            # VanillaMarkov ignores hidden_states; preserve its native BF16
            # rounding and predecessor-conditioned greedy tokens exactly.
            tokens, logits = d.native.sample_draft_tokens(
                self.selected_unary, first_prev_token_ids=anchor, temperature=0.)
            self._store_next_logits(Proposal(tokens, logits))
        self._conditional(needed, readout)

    runner._select_next = MethodType(select, runner)


def enable_deferred_readout(runner):
    """Keep anchor-conditioned body states; evaluate only the matched head.

    The selection hook runs before runner.anchor is updated. Select the anchor
    from the saved correction/bonus labels, never from that stale state.
    Fallback and initial drafting retain the complete native proposal path.
    """
    if runner.graph is not None or runner.native_mode:
        raise ValueError('Enable on a parallel runner before graph capture')
    if not hasattr(runner.program.draft, 'return_hidden'):
        raise ValueError('Install enable_complete first')
    runner.program.draft.return_hidden = True
    d = runner.model.base
    runner.selected_hidden = torch.empty((1, d.body_rows, d.config.hidden_size),
                                         device=runner.device, dtype=runner.next_logits.dtype)

    def select(self, which, needed):
        def readout():
            if self.device.type == 'cuda':
                from headstart.runtime.branch_selection import select_into
                select_into(self.drafts, which, needed, self.selected_hidden)
            else:
                self.selected_hidden.copy_(self.drafts[:, which[0]])
            labels = torch.cat([self.pred[2], self.bonus_anchors], 1)
            anchor = labels.gather(1, which.reshape(1, 1))
            proposal = self.model.base.proposal(self.selected_hidden[:, None], anchor)
            self._store_next_logits(Proposal(proposal.tokens[:, 0], proposal.logits[:, 0]))
        self._conditional(needed, readout)

    runner._select_next = MethodType(select, runner)
