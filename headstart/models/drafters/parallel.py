"""DFlash backbone and routing probe for parallel correction drafting."""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Config,
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    rotate_half,
)

# Confidence features are scaled token log probability, scaled entropy, and the top-two probability gap.
N_CONF = 3


class DFlashBackboneConfig(Qwen3Config):
    model_type = "adaptive_dflash"

    def __init__(
        self,
        num_body_layers: int = 3,
        num_head_layers: int = 1,
        block_size: int = 16,
        span_size: int = 32,
        context_window: int | None = None,
        target_layer_ids: list[int] | None = None,
        num_target_layers: int = 36,
        probe_layer: int = 18,
        mask_token_id: int = 151669,
        probe_rank: int = 256,
        trust_hidden: int = 256,
        num_alternatives: int = 4,
        use_gates: bool = True,
        use_trust_input: bool = True,
        use_input_blend: bool = True,
        use_attn_bias: bool = True,
        use_update_gate: bool = True,
        use_refine: bool = True,
        use_conv: bool = False,
        use_broadcast: bool = True,
        broadcast_gate_bias: float = -4.0,
        trust_eps: float = 1e-2,
        loss_decay: float = 7.0,
        input_embedding_scale: float = 1.0,
        anchor_match_bypass: bool = False,
        probe_alternative_blend: bool = False,
        probe_lookahead_mask: bool = False,
        head_suffix_replacement: bool = False,
        head_replacement_keep_init: float = .95,
        head_replacement_hidden: int = 128,
        **kwargs,
    ):
        kwargs["num_hidden_layers"] = num_body_layers + num_head_layers
        kwargs.pop("layer_types", None)
        super().__init__(**kwargs)
        self.num_body_layers = num_body_layers
        self.num_head_layers = num_head_layers
        self.block_size = block_size
        self.span_size = span_size
        # None/0 selects the model's full position limit. Saved finite windows
        # retain their configured length.
        self.context_window = self.max_position_embeddings if context_window in (None, 0) else context_window
        if self.context_window <= 0:
            raise ValueError('context_window must be positive, or 0/None for full context')
        self.target_layer_ids = list(target_layer_ids) if target_layer_ids is not None else [1, 9, 17, 25, 33]
        self.num_target_layers = num_target_layers
        self.probe_layer = probe_layer  # hidden_states index n: input to verifier layer n (0 = embeddings)
        self.mask_token_id = mask_token_id
        self.probe_rank = probe_rank
        self.trust_hidden = trust_hidden
        self.num_alternatives = num_alternatives
        self.use_gates = use_gates
        self.use_trust_input = use_trust_input
        self.use_input_blend = use_input_blend
        self.use_attn_bias = use_attn_bias
        self.use_update_gate = use_update_gate
        self.use_refine = use_refine
        self.use_conv = use_conv
        self.use_broadcast = use_broadcast
        self.broadcast_gate_bias = broadcast_gate_bias
        self.trust_eps = trust_eps
        self.loss_decay = loss_decay
        self.input_embedding_scale = input_embedding_scale
        self.anchor_match_bypass = anchor_match_bypass
        self.probe_alternative_blend = probe_alternative_blend
        self.probe_lookahead_mask = probe_lookahead_mask
        self.head_suffix_replacement = head_suffix_replacement
        self.head_replacement_keep_init = head_replacement_keep_init
        self.head_replacement_hidden = head_replacement_hidden
        if head_suffix_replacement and not use_broadcast:
            raise ValueError('Head suffix replacement requires correction broadcast')
        if probe_lookahead_mask and not probe_alternative_blend:
            raise ValueError('Probe lookahead masking requires probe alternative blending')


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------


def _apply_rope(q, k, cos, sin):
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_len = q.shape[-2]
    q = q * cos[..., -q_len:, :] + rotate_half(q) * sin[..., -q_len:, :]
    k = k * cos + rotate_half(k) * sin
    return q, k


def draft_attention_mask(context_mask, span_size, like, visibility=None, span_key_bias=None):
    """One immutable mask shared by every ungated correction-drafter layer."""
    batch, length = context_mask.shape
    bias = torch.zeros(batch, length + span_size, dtype=like.dtype, device=like.device)
    bias[:, :length] = torch.where(context_mask, 0., float('-inf')).to(like.dtype)
    if span_key_bias is not None:
        bias[:, length:] = span_key_bias.to(like.dtype)
    mask = bias[:, None, None, :]
    if visibility is not None:
        mask = mask.masked_fill(~visibility, float('-inf'))
    return mask


class DFlashAttention(nn.Module):
    """DFlash attention over verified context and draft span keys and values."""

    def __init__(self, config: DFlashBackboneConfig, biased: bool):
        super().__init__()
        self.head_dim = config.head_dim
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        D = config.hidden_size
        self.q_proj = nn.Linear(D, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(D, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(D, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, D, bias=config.attention_bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.beta = nn.Parameter(torch.zeros(())) if biased else None
        self.trust_eps = config.trust_eps

    force_math = False  # training replay: mask gradients otherwise select a different SDPA kernel

    def project_context(self, ctx, cos, sin):
        """Context K/V for this layer; keys retain their absolute rotary positions."""
        B, C, _ = ctx.shape
        k, v = self.k_proj(ctx), self.v_proj(ctx)
        k = self.k_norm(k.reshape(B, C, self.num_kv_heads, self.head_dim)).transpose(1, 2)
        v = v.reshape(B, C, self.num_kv_heads, self.head_dim).transpose(1, 2)
        k = k * cos[:, None] + rotate_half(k) * sin[:, None]
        return k, v

    def forward(self, h, ctx, ctx_mask, cos, sin, trust, context_kv=None, attention_kv=None,
                visibility=None, span_key_bias=None, attention_mask=None):
        """context_kv: cached (K, V) of the C context rows (inference); keys/values are then projected
        for the span only. attention_kv: optional persistent [C + span_size] buffers whose prefix is
        context_kv; the span K/V are written into the suffix instead of concatenated."""
        B, S, _ = h.shape
        C = ctx_mask.shape[1]
        if context_kv is not None and attention_kv is not None and getattr(self, 'fused_span_rotary', False):
            q, k, v = self.packed_span_qkv.into_cache(h, cos, sin, self, attention_kv, C)
        else:
            if context_kv is not None and getattr(self, 'packed_span_qkv', None) is not None:
                q, k, v = self.packed_span_qkv(h)
                q = self.q_norm(q.view(B, S, self.num_heads, self.head_dim)).transpose(1, 2)
                k = self.k_norm(k.view(B, S, self.num_kv_heads, self.head_dim)).transpose(1, 2)
                v = v.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
            else:
                q = self.q_norm(self.q_proj(h).view(B, S, self.num_heads, self.head_dim)).transpose(1, 2)
                kv_in = torch.cat([ctx, h], dim=1) if context_kv is None else h
                N = kv_in.shape[1]
                k = self.k_norm(self.k_proj(kv_in).view(B, N, self.num_kv_heads, self.head_dim)).transpose(1, 2)
                v = self.v_proj(kv_in).view(B, N, self.num_kv_heads, self.head_dim).transpose(1, 2)
            q, k = _apply_rope(q, k, cos, sin)
            if context_kv is not None and attention_kv is None:
                k = torch.cat([context_kv[0], k], dim=2)
                v = torch.cat([context_kv[1], v], dim=2)
            elif context_kv is not None:
                if torch.is_grad_enabled():
                    raise ValueError("attention K/V scratch requires inference/no_grad mode")
                keys, values = attention_kv
                keys.narrow(2, C, S).copy_(k)
                values.narrow(2, C, S).copy_(v)
                k, v = keys.narrow(2, 0, C + S), values.narrow(2, 0, C + S)
        # Additive key bias: -inf on context padding, beta log(rho + eps) on span keys.
        if attention_mask is None:
            bias = torch.zeros(B, C + S, dtype=q.dtype, device=q.device)
            if C > 0:
                bias[:, :C] = torch.where(ctx_mask, 0.0, float("-inf")).to(q.dtype)
            if span_key_bias is not None:
                bias[:, C:] = bias[:, C:] + span_key_bias.to(q.dtype)
            mask = bias[:, None, None, :]
            if visibility is not None:
                mask = mask.masked_fill(~visibility, float('-inf'))
        else:
            mask = attention_mask
        if not isinstance(mask, torch.Tensor):
            out = mask.attend(q, k, v)
        elif self.force_math:
            with sdpa_kernel(SDPBackend.MATH):
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).reshape(B, S, -1))


class DFlashLayer(nn.Module):
    """DFlash attention and feed-forward residuals over the draft span."""

    def __init__(self, config: DFlashBackboneConfig, gated: bool):
        super().__init__()
        self.self_attn = DFlashAttention(config, biased=gated and config.use_attn_bias)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gated = gated
        self.c = nn.Parameter(torch.zeros(())) if (gated and config.use_update_gate) else None
        if gated and config.use_conv:
            raise ValueError('The retired trust-convolution drafter is unsupported')

    def forward(self, h, ctx, ctx_mask, cos, sin, trust=None, context_kv=None, attention_kv=None,
                visibility=None, span_key_bias=None, attention_mask=None):
        if trust is not None:
            raise ValueError('The adaptive DFlash backbone uses ungated span attention')
        delta = self.self_attn(self.input_layernorm(h), ctx, ctx_mask, cos, sin, None,
                               context_kv, attention_kv, visibility=visibility, span_key_bias=span_key_bias,
                               attention_mask=attention_mask)
        if getattr(self, 'fused_residual_norm', False):
            from headstart.runtime.decoding.fused_draft_dispatch import drafter_residual_norm
            h, normalized = drafter_residual_norm(h, delta, self.post_attention_layernorm)
            return h + self.mlp(normalized)
        h = h + delta
        return h + self.mlp(self.post_attention_layernorm(h))


# ---------------------------------------------------------------------------
# Drafter
# ---------------------------------------------------------------------------


class DFlashBackbone(nn.Module):
    def __init__(self, config: DFlashBackboneConfig):
        super().__init__()
        self.config = config
        D = config.hidden_size
        self.fc = nn.Linear(len(config.target_layer_ids) * D, D, bias=False)
        self.hidden_norm = Qwen3RMSNorm(D, eps=config.rms_norm_eps)
        self.body = nn.ModuleList([DFlashLayer(config, gated=config.use_gates) for _ in range(config.num_body_layers)])
        self.head = nn.ModuleList([DFlashLayer(config, gated=False) for _ in range(config.num_head_layers)])
        self.norm = Qwen3RMSNorm(D, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)

        self.probe_down = nn.Linear(D, config.probe_rank, bias=False)
        self.probe_up = nn.Linear(config.probe_rank, D, bias=False)
        nn.init.zeros_(self.probe_up.weight)
        self.probe_bias = nn.Parameter(torch.zeros(()))
        self.fuse_w1 = nn.Parameter(torch.ones(()))
        self.fuse_w2 = nn.Parameter(torch.zeros(N_CONF))
        self.fuse_b = nn.Parameter(torch.zeros(()))

        # References into the frozen target, kept out of this module's parameters / state dict.
        object.__setattr__(self, "_embed_weight", None)
        object.__setattr__(self, "_lm_head", None)

    # ---- target binding --------------------------------------------------

    def bind_target(self, target: nn.Module) -> "DFlashBackbone":
        """Use the frozen target's input embeddings and LM head (as DFlash does)."""
        head = getattr(target, "lm_head", None)
        object.__setattr__(self, "_embed_weight", target.get_input_embeddings().weight)
        object.__setattr__(self, "_lm_head", head if head is not None else target.get_output_embeddings())
        return self

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self._embed_weight) * self.config.input_embedding_scale

    def readout(self, h: torch.Tensor) -> torch.Tensor:
        return self._lm_head(self.norm(h))

    # ---- context ---------------------------------------------------------

    def fuse_context(self, taps: torch.Tensor) -> torch.Tensor:
        """[.., C, 5D] concatenated verifier taps -> [.., C, D] fused features F."""
        return self.hidden_norm(self.fc(taps))

    def _rope(self, ctx_positions: torch.Tensor, span_positions: torch.Tensor, like: torch.Tensor):
        pos = torch.cat([ctx_positions, span_positions], dim=1)
        return self.rotary_emb(like, pos)

    # ---- trust -----------------------------------------------------------

    def probe(self, h_n: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Probe logits z_i from the verifier's layer-n state at the position that predicts
        token i. ``tokens`` may be [B, n] or [B, n, K] to score alternatives."""
        proj = self.probe_up(self.probe_down(h_n.to(self.probe_down.weight.dtype)))
        emb = self.embed(tokens).to(proj.dtype)
        while proj.ndim < emb.ndim:
            proj = proj.unsqueeze(-2)
        z = (proj * emb).float().sum(-1) / math.sqrt(h_n.shape[-1])
        return z + self.probe_bias

    def fuse_probe_rank(self, held_logits, alternative_logits, conf):
        """Calibrate greedy agreement from held-vs-best-alternative probe scores.

        p/q is a sampling acceptance ratio: it can saturate even when a different
        token has higher verifier probability. The greedy conditioning path uses
        the probe ranking margin instead, with the existing fusion calibration.
        """
        margin=held_logits.float()-alternative_logits.float().amax(-1)
        return self.fuse_w1.float()*margin+conf.float()@self.fuse_w2.float()+self.fuse_b.float()

    @classmethod
    def from_dflash(
        cls,
        dflash_path: str | os.PathLike,
        body_layers: tuple[int, ...] = (0, 1, 2),
        head_layers: tuple[int, ...] = (4,),
        dtype=torch.float32,
        **config_overrides,
    ) -> "DFlashBackbone":
        """Build a DFlash backbone from a z-lab DFlash checkpoint directory: DFlash layers
        `body_layers` become the body, `head_layers` the head (design doc: layers 1-3 -> body,
        layer 5 -> head, 1-indexed). fc, hidden_norm and the final norm are copied; new parts
        keep their switched-off initialisation."""
        dflash_path = Path(dflash_path)
        d = Qwen3Config.from_pretrained(dflash_path)
        extra = getattr(d, "dflash_config", None) or {}
        cfg = d.to_dict()
        for k in ("architectures", "model_type", "transformers_version", "dflash_config", "num_hidden_layers", "layer_types",
                  "auto_map", "dtype", "torch_dtype", "max_window_layers", "block_size", "target_layer_ids", "mask_token_id",
                  "num_target_layers", "input_embedding_scale"):
            cfg.pop(k, None)
        cfg.update(
            tie_word_embeddings=True,
            num_body_layers=len(body_layers), num_head_layers=len(head_layers),
            block_size=int(extra.get("block_size", getattr(d, "block_size", 16))),
            target_layer_ids=extra.get("target_layer_ids", getattr(d, "target_layer_ids", None)),
            num_target_layers=getattr(d, "num_target_layers", 36),
            mask_token_id=int(extra.get("mask_token_id", getattr(d, "mask_token_id", 151669))),
            input_embedding_scale=float(extra.get("input_embedding_scale", 1.0)),
        )
        cfg["span_size"] = 2 * cfg["block_size"]
        cfg.update(config_overrides)
        model = cls(DFlashBackboneConfig(**cfg))
        src = load_file(dflash_path / "model.safetensors")
        mapping = {"fc.weight": "fc.weight", "hidden_norm.weight": "hidden_norm.weight", "norm.weight": "norm.weight"}
        for dst_prefix, layers in (("body", body_layers), ("head", head_layers)):
            for j, li in enumerate(layers):
                for k in src:
                    if k.startswith(f"layers.{li}."):
                        mapping[k] = f"{dst_prefix}.{j}." + k[len(f"layers.{li}.") :]
        state = {mapping[k]: v for k, v in src.items() if k in mapping}
        required = {key for key in model.state_dict()
                    if key.startswith(("body.", "head.", "fc.", "hidden_norm.", "norm."))}
        if required != state.keys():
            raise ValueError(f"Incompatible DFlash body tensors: {required ^ state.keys()}")
        model.load_state_dict(state, strict=False)
        return model.to(dtype)
