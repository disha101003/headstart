"""Expose native drafter layers to the parallel decoding kernels."""
import copy
import json
from pathlib import Path
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import rotate_half, Qwen3RotaryEmbedding
from headstart.models.drafters.parallel import DFlashBackbone
from headstart.models.drafters.branch_drafter import BranchDrafter


class Proposal(NamedTuple):
    tokens: torch.Tensor
    logits: torch.Tensor


def load_native(kind, path, device, dtype=torch.bfloat16):
    raw = json.loads((Path(path) / 'config.json').read_text())
    if kind == 'dflash2':
        from dflash.model import DFlash2DraftModel
        cfg = Qwen3Config(**raw['transformer_layer_config'])
        cfg.num_target_layers = 36
        cfg.is_causal = not raw['sliding_window_non_causal']
        cfg.dflash_config = dict(block_size=8, mask_token_id=raw['mask_token_id'],
            target_layer_ids=raw['aux_hidden_state_layer_ids'],
            conv_kernel_size=raw['conv_kernel_size'], conv_group_size=raw['conv_group_size'],
            selector_rank=raw['selector_rank'], selector_top_k=raw['selector_top_k'])
        cls = DFlash2DraftModel
    elif kind in ('dspark', 'deepspec_dflash'):
        from deepspec.modeling.dspark.qwen3.modeling import Qwen3DSparkModel
        cfg, cls = Qwen3Config(**raw), Qwen3DSparkModel
        if cfg.block_size != 7:
            raise ValueError('Expected a released seven-token DeepSpec checkpoint')
        if kind == 'dspark' and (cfg.markov_rank <= 0 or cfg.markov_head_type != 'vanilla'):
            raise ValueError('Expected a native vanilla Markov head')
        if kind == 'deepspec_dflash' and (cfg.markov_rank or cfg.enable_confidence_head):
            raise ValueError('Expected the released DFlash head configuration')
    else:
        raise ValueError(kind)
    cfg._attn_implementation = 'sdpa'
    # Explicit strict loading prevents accidentally timing random missing weights.
    with torch.device('meta'):
        model = cls(cfg)
        if kind == 'dflash2':
            # The speculators release includes its embedding and output head.
            # Retain these tensors rather than silently substituting the target.
            model.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            model.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
    weights = load_file(str(Path(path) / 'model.safetensors'))
    if kind == 'dflash2':
        for name in ('predecessor_codebook', 'successor_codebook'):
            key = 'candidate_selector.' + name
            if key in weights:
                weights[key + '.weight'] = weights.pop(key)
    model.load_state_dict(weights, strict=True, assign=True)
    # RoPE has nonpersistent buffers, so strict state loading cannot materialize
    # the buffers created by the meta constructor. Rebuild them from the config.
    model.rotary_emb = Qwen3RotaryEmbedding(cfg)
    return model.to(device=device, dtype=dtype).eval().requires_grad_(False)


class CachedAttention(nn.Module):
    """Native Q/K/V algebra with shared, immutable committed-context K/V."""
    def __init__(self, attention):
        super().__init__()
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'q_norm', 'k_norm'):
            setattr(self, name, getattr(attention, name))
        self.head_dim = attention.head_dim
        self.num_heads = self.q_proj.out_features // self.head_dim
        self.num_kv_heads = self.k_proj.out_features // self.head_dim
        self.rotary_rows = 0

    def project_context(self, context, cos, sin):
        b, n, _ = context.shape
        k = self.k_norm(self.k_proj(context).reshape(b, n, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(context).reshape(b, n, self.num_kv_heads, self.head_dim).transpose(1, 2)
        return k * cos[:, None] + rotate_half(k) * sin[:, None], v

    def forward(self, hidden, cos, sin, kv, mask, scratch=None):
        b, n, _ = hidden.shape
        if scratch is not None and getattr(self, 'fused_span_rotary', False):
            q, k, v = self.packed_span_qkv.into_cache(hidden, cos, sin, self, scratch, kv[0].shape[2])
        else:
            if getattr(self, 'packed_span_qkv', None) is not None:
                q, k, v = self.packed_span_qkv(hidden)
                q = self.q_norm(q.reshape(b, n, self.num_heads, self.head_dim)).transpose(1, 2)
                k = self.k_norm(k.reshape(b, n, self.num_kv_heads, self.head_dim)).transpose(1, 2)
                v = v.reshape(b, n, self.num_kv_heads, self.head_dim).transpose(1, 2)
            else:
                q = self.q_norm(self.q_proj(hidden).reshape(b, n, self.num_heads, self.head_dim)).transpose(1, 2)
                k = self.k_norm(self.k_proj(hidden).reshape(b, n, self.num_kv_heads, self.head_dim)).transpose(1, 2)
                v = self.v_proj(hidden).reshape(b, n, self.num_kv_heads, self.head_dim).transpose(1, 2)
            if self.rotary_rows and hidden.is_cuda:
                from headstart.runtime.decoding.drafter_kernels import rotary_pair
                q, k = rotary_pair(q, k, cos, sin, rows=self.rotary_rows)
            else:
                q = q * cos[:, None] + rotate_half(q) * sin[:, None]
                k = k * cos[:, None] + rotate_half(k) * sin[:, None]
            if scratch is None:
                k, v = torch.cat([kv[0], k], 2), torch.cat([kv[1], v], 2)
            else:
                length = kv[0].shape[2]
                scratch[0][:, :, length:length+n].copy_(k)
                scratch[1][:, :, length:length+n].copy_(v)
                k, v = (t[:, :, :length+n] for t in scratch)
        if mask is None or isinstance(mask, torch.Tensor):
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        else:
            out = mask.attend(q, k, v)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, -1))


class CachedLayer(nn.Module):
    def __init__(self, layer, body_rows):
        super().__init__()
        self.self_attn = CachedAttention(layer.self_attn)
        self.input_layernorm, self.post_attention_layernorm = layer.input_layernorm, layer.post_attention_layernorm
        self.mlp, self.body_rows = layer.mlp, body_rows
        self.attention_conv = getattr(layer, 'attention_conv', None)
        self.mlp_conv = getattr(layer, 'mlp_conv', None)

    def prepare(self, conv, h):
        if conv is None:
            return h, None
        # Convolution must restart at EVERY branch boundary, including its
        # output-side convolution. Packing branches as one sequence is wrong.
        shaped = h.reshape(-1, self.body_rows, h.shape[-1])
        flat, dynamic = conv.prepare(shaped)
        return flat.reshape_as(h), dynamic

    def finish(self, conv, h, dynamic):
        return h if conv is None else conv.finish(
            h.reshape(-1, self.body_rows, h.shape[-1]), dynamic).reshape_as(h)

    def forward(self, h, cos, sin, kv, mask, scratch=None):
        residual = h
        h, kernel = self.prepare(self.attention_conv, self.input_layernorm(h))
        delta = self.finish(self.attention_conv, self.self_attn(h, cos, sin, kv, mask, scratch), kernel)
        if getattr(self, 'fused_residual_norm', False):
            from headstart.runtime.decoding.fused_draft_dispatch import drafter_residual_norm
            residual, normalized = drafter_residual_norm(residual, delta, self.post_attention_layernorm)
            h, kernel = self.prepare(self.mlp_conv, normalized)
            return residual + self.finish(self.mlp_conv, self.mlp(h), kernel)
        h = residual + delta
        residual = h
        h, kernel = self.prepare(self.mlp_conv, self.post_attention_layernorm(h))
        return residual + self.finish(self.mlp_conv, self.mlp(h), kernel)


class NativeBackbone(nn.Module):
    probe = DFlashBackbone.probe
    fuse_probe_rank = DFlashBackbone.fuse_probe_rank

    def __init__(self, native, target, kind, *, probe_layer=28):
        super().__init__()
        self.native, self.kind = native, kind
        self.body_rows = 8 if kind == 'dflash2' else 7
        self.config = copy.deepcopy(native.config)
        self.config.block_size = 8
        self.config.probe_layer = probe_layer
        self.config.probe_alternative_blend = True
        self.config.target_layer_ids = list(native.target_layer_ids)
        self.config.mask_token_id = native.mask_token_id
        self.config.context_window = self.config.max_position_embeddings
        self.fc, self.hidden_norm = native.fc, native.hidden_norm
        self.rotary_emb = native.rotary_emb
        self.body = nn.ModuleList([CachedLayer(layer, self.body_rows) for layer in native.layers])
        self.register_buffer('_embed_weight', target.get_input_embeddings().weight.detach())
        self._lm_head = target.get_output_embeddings()
        d = self.config.hidden_size
        self.probe_down = nn.Linear(d, 256, bias=False, device=self.fc.weight.device, dtype=self.fc.weight.dtype)
        self.probe_up = nn.Linear(256, d, bias=False, device=self.fc.weight.device, dtype=self.fc.weight.dtype)
        for name, shape in [('probe_bias', ()), ('fuse_w1', ()), ('fuse_w2', (3,)), ('fuse_b', ())]:
            self.register_parameter(name, nn.Parameter(torch.zeros(shape, device=self.fc.weight.device, dtype=self.fc.weight.dtype)))

    def embed(self, tokens):
        # The acceptance probe is target-specific, including its embeddings.
        return F.embedding(tokens, self._embed_weight)

    def fuse_context(self, hidden):
        return self.hidden_norm(self.fc(hidden))

    def proposal(self, hidden, anchors):
        b, branches, rows, width = hidden.shape
        hidden = self.native.norm(hidden.reshape(b * branches, rows, width))
        if self.kind == 'dflash2':
            hidden = hidden[:, 1:]
            logits = self.native.compute_logits(hidden, self.native.lm_head)
            tokens = self.native.candidate_selector.select(hidden, logits, anchors.flatten(), 0.)[0]
        else:
            logits = self.native.compute_logits(hidden)
            tokens, logits = self.native.sample_draft_tokens(logits,
                first_prev_token_ids=anchors.flatten(), temperature=0., hidden_states=hidden)
        return Proposal(tokens.reshape(b, branches, 7), logits.reshape(b, branches, 7, -1))


class GeneralizedDrafter(BranchDrafter):
    def __init__(self, native, target, kind, *, probe_layer=28):
        super().__init__(NativeBackbone(native, target, kind, probe_layer=probe_layer))

    def draft_choices(self, anchors, anchor_position, context, context_mask, context_positions,
                      block_size=8, input_embeddings=None, span_key_bias=None, context_kv=None,
                      attention_kv=None, return_hidden=False, pack_mask=None):
        if block_size != 8 or input_embeddings is not None or span_key_bias is not None:
            raise ValueError('Generalization study supports clean B8 proposals only')
        d = self.base
        b, branches = anchors.shape
        n = d.body_rows
        tokens = anchors.new_full((b, branches, n), d.config.mask_token_id)
        tokens[:, :, 0] = anchors
        h = d.native.embed_tokens(tokens.reshape(b, branches*n))
        if anchor_position.ndim == 1:
            anchor_position = anchor_position[:, None].expand_as(anchors)
        positions = (anchor_position[..., None] + torch.arange(n, device=h.device)).reshape(b, -1)
        # An explicit None is reserved for one unpadded bidirectional prompt
        # block. An all-true tensor can select a different BF16 SDPA kernel.
        dense_prompt = context_mask is None
        if dense_prompt:
            if branches != 1 or context_kv is not None or attention_kv is not None or pack_mask is not None:
                raise ValueError('Unmasked prompt attention requires one uncached branch')
        elif context_mask.ndim == 2:
            context_mask = context_mask[:, None].expand(b, branches, -1)
        if pack_mask is None and not dense_prompt:
            pack_mask = getattr(self, 'inference_mask_factory', None)
        branch_mask = None
        if pack_mask is None and not dense_prompt:
            prefix = context_mask.repeat_interleave(n, 1)[:, None]
            branch_ids = torch.arange(branches*n, device=h.device) // n
            own = (branch_ids[:, None] == branch_ids[None, :])[None, None].expand(b, 1, -1, -1)
            branch_mask = torch.cat([prefix, own], -1)
        distance = None
        masks = {}
        cos, sin = d.rotary_emb(h, positions)
        if context_kv is None:
            cc, cs = d.rotary_emb(context, context_positions)
            context_kv = [layer.self_attn.project_context(context, cc, cs) for layer in d.body]
        for i, (layer, kv) in enumerate(zip(d.body, context_kv)):
            attention = d.native.layers[i].self_attn
            window = attention.sliding_window
            causal = d.kind == 'dflash2' and attention.is_causal
            policy = (window, causal)
            if dense_prompt and (window is not None or causal):
                raise ValueError('Unmasked prompt attention requires full bidirectional attention')
            if policy not in masks:
                if pack_mask is not None:
                    masks[policy] = pack_mask(context_mask, n, context_positions, positions, window, causal=causal)
                else:
                    visible = branch_mask
                    if window is not None or causal:
                        if distance is None:
                            keys = torch.cat([context_positions, positions], 1)
                            distance = positions[:, None, :, None] - keys[:, None, None, :]
                        if window is not None:
                            visible = visible & (distance.abs() < window)
                        if causal:
                            visible = visible & (distance >= 0)
                    masks[policy] = visible
            scratch = None if attention_kv is None else attention_kv[2*i:2*i+2]
            h = layer(h, cos, sin, kv, masks[policy], scratch)
        hidden = h.reshape(b, branches, n, -1)
        return hidden if return_hidden else d.proposal(hidden, anchors)

    def draft(self, anchor, anchor_position, length, context, context_mask, context_positions,
              suffix=None, context_kv=None, attention_kv=None):
        if suffix is not None:
            raise ValueError('Native proposals do not use held suffixes')
        out = self.draft_choices(anchor.reshape(-1, 1), anchor_position.reshape(-1, 1),
            context, context_mask, context_positions, block_size=length, context_kv=context_kv,
            attention_kv=attention_kv)
        return Proposal(out.tokens[:, 0], out.logits[:, 0])
