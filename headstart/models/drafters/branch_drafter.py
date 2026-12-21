"""Construct masked candidate branches on the native DFlash body."""
import torch

from headstart.models.drafters.parallel import DFlashBackbone, draft_attention_mask
from headstart.models.drafters.branch_context import BranchDrafter as ContextDrafter


class BranchDrafter(ContextDrafter):
    def draft(self, anchor, anchor_position, length, context, context_mask, context_positions, suffix=None,
              context_kv=None):
        """Return the mask-row logits from the stock anchor and mask embeddings."""
        return self.base.readout(self.draft_hidden(
            anchor, anchor_position, length, context, context_mask, context_positions, suffix, context_kv))

    def draft_hidden(self, anchor, anchor_position, length, context, context_mask, context_positions, suffix=None,
                     context_kv=None):
        """Unnormalized mask-row states, also used by learned causal heads."""
        if length not in (8, 9, 16):
            raise ValueError('Only 8, 9, or 16-row draft blocks are supported')
        d = self.base
        anchor = anchor.reshape(-1)
        positions = anchor_position.reshape(-1, 1) + torch.arange(length, device=anchor.device)[None]
        tokens = torch.full((anchor.numel(), length), d.config.mask_token_id,
                            dtype=torch.long, device=anchor.device)
        tokens[:, 0] = anchor
        h = d.embed(tokens)
        cos, sin = d._rope(context_positions, positions, h) if context_kv is None else d.rotary_emb(h, positions)
        pack = getattr(self, 'inference_mask_factory', None)
        if pack is None:
            attention_mask = draft_attention_mask(context_mask, length, h)
        else:
            attention_mask = pack(context_mask[:, None], length, context_positions, positions)
        for index, layer in enumerate(d.body):
            h = layer(h, context, context_mask, cos, sin, trust=None,
                      context_kv=None if context_kv is None else context_kv[index], attention_mask=attention_mask)
        return h[:, 1:]

class CorrectionDrafter(BranchDrafter):
    supported_block_sizes = (8, 16)

    @classmethod
    def from_native(cls, spec, target):
        base = DFlashBackbone.from_dflash(
            spec['draft'], body_layers=tuple(range(5)), head_layers=(), dtype=torch.bfloat16,
            probe_layer=spec['layer'], probe_alternative_blend=True, probe_lookahead_mask=True,
            use_gates=False, use_trust_input=False, use_input_blend=False, use_attn_bias=False,
            use_update_gate=False, use_refine=False, use_broadcast=False)
        if base.config.block_size != spec['block_size']:
            raise ValueError("Native DFlash block width mismatch")
        return cls(base.to(target.device).bind_target(target)).eval().requires_grad_(False)

    def draft_choices(self, anchors, anchor_position, context, context_mask, context_positions,
                      block_size=8, input_embeddings=None, span_key_bias=None, context_kv=None, attention_kv=None):
        return self.base.readout(self.choice_hidden(anchors, anchor_position, context, context_mask,
            context_positions, block_size, input_embeddings, span_key_bias, context_kv, attention_kv))

    def choice_hidden(self, anchors, anchor_position, context, context_mask, context_positions,
                      block_size=8, input_embeddings=None, span_key_bias=None, context_kv=None, attention_kv=None):
        """[batch, branches, block_size-1, vocab] from ONE packed body pass.

        Choices share absolute positions and prefix K/V, but cannot see one
        another. A three-dimensional context mask gives each branch its own
        causal prefix while projecting the shared context only once per layer.
        """
        if anchors.ndim != 2 or not 1 <= anchors.shape[1] <= 24 or block_size not in (8,16):
            raise ValueError('Expected 1..24 correction or bonus branches of 8/16 rows')
        d = self.base
        batch, choices = anchors.shape
        rows = choices * block_size
        tokens = anchors.new_full((batch, choices, block_size), d.config.mask_token_id)
        tokens[:, :, 0] = anchors
        h = d.embed(tokens.reshape(batch, rows)) if input_embeddings is None else input_embeddings
        if h.shape != (batch, rows, d.config.hidden_size):
            raise ValueError('Packed input embeddings must preserve all branch rows')
        if anchor_position.ndim == 1:
            anchor_position = anchor_position[:,None].expand(-1,choices)
        positions = (anchor_position[:,:,None]+torch.arange(block_size,device=h.device)[None,None]).reshape(batch,rows)
        if context_mask.ndim == 3:
            prefix=context_mask.repeat_interleave(block_size,dim=1)[:,None]
            context_mask=context_mask.any(1)
        else:
            prefix = context_mask[:, None, None, :].expand(batch, 1, rows, -1)
        # Clear masked features before K/V projection as well as masking them.
        if context_kv is None:
            context = torch.where(context_mask[..., None], context, 0.)
        branch = torch.arange(rows, device=h.device) // block_size
        own = (branch[:, None] == branch[None, :])[None, None].expand(batch, 1, -1, -1)
        visibility = torch.cat([prefix, own], dim=-1)
        cos, sin = d._rope(context_positions, positions, h) if context_kv is None else d.rotary_emb(h, positions)
        if getattr(self, 'worker_flash_attention', False):
            from headstart.runtime.decoding.flash_drafter import FlashBranchMask
            if span_key_bias is not None:
                raise ValueError('FlashAttention cannot encode additive branch key biases')
            attention_mask = FlashBranchMask(prefix[:, 0, ::block_size], block_size)
        else:
            attention_mask = draft_attention_mask(context_mask, rows, h, visibility, span_key_bias)
        for index, layer in enumerate(d.body):
            h = layer(h, context, context_mask, cos, sin, trust=None, visibility=visibility,
                      span_key_bias=span_key_bias, context_kv=None if context_kv is None else context_kv[index],
                      attention_kv=None if attention_kv is None else attention_kv[2*index:2*index+2],
                      attention_mask=attention_mask)
        h = h.reshape(batch, choices, block_size, -1)[:, :, 1:]
        return h
