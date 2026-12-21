"""Build parallel and sequential runners from the same native drafter."""
import torch
from headstart.models.drafters.generalized_drafter import GeneralizedDrafter, Proposal, load_native


class MatchedDrafter(GeneralizedDrafter):
    early_projection_is_packed = True

    def draft_prompt(self, anchor, start, block_size, context, positions):
        """Use the released decoder layers for the single uncached prompt block."""
        native = self.base.native
        rows = self.base.body_rows
        if block_size != rows + 1:
            raise ValueError('Prompt block size disagrees with the native drafter')
        tokens = anchor.new_full((anchor.numel(), rows), native.mask_token_id)
        tokens[:, 0] = anchor
        hidden = native.embed_tokens(tokens)
        draft_positions = start[:, None] + torch.arange(rows, device=anchor.device)
        position_ids = torch.cat([positions, draft_positions], dim=1)
        rotary = native.rotary_emb(hidden, position_ids)
        # The runner has already applied native.fc and native.hidden_norm to context.
        for layer in native.layers:
            hidden = layer(hidden_states=hidden, target_hidden_states=context,
                           attention_mask=None, position_ids=position_ids,
                           past_key_value=None, use_cache=False, position_embeddings=rotary)
        hidden = native.norm(hidden)
        tokens, logits = native.sample_draft_tokens(native.compute_logits(hidden),
            first_prev_token_ids=anchor, temperature=0., hidden_states=hidden)
        return Proposal(tokens, logits)

    def early_context(self, hidden):
        probe = hidden[self.base.config.probe_layer]
        packed = torch.cat([hidden.get(n+1, probe) for n in self.base.config.target_layer_ids], -1)
        return self.base.hidden_norm(self.base.fc(packed))


def generalized_model(spec, target):
    kind = 'dspark' if 'dspark' in spec['name'] else 'deepspec_dflash'
    native = load_native(kind, spec['draft'], target.device)
    cls = MatchedDrafter if spec['layout'] == 'matched' else GeneralizedDrafter
    return cls(native, target, kind, probe_layer=spec['layer']).eval().requires_grad_(False)
