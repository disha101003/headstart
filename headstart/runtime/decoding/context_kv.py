"""Project confirmed verifier context and build static KV programs for branch drafting."""
import torch
from torch import nn
from transformers.cache_utils import Cache, DynamicLayer
from contextlib import contextmanager
from types import MethodType, SimpleNamespace
from torch.nn import functional as F


def confirmed_context(model, hidden_states, packed=None):
    if hasattr(model, 'confirmed_features'):
        if packed is not None:
            raise ValueError('Layer context requires unflattened target hidden states')
        return model.confirmed_features(hidden_states)
    base = model.base
    if packed is None:
        packed = torch.cat([hidden_states[n + 1] for n in base.config.target_layer_ids], -1)
    return base.fuse_context(packed)


class ContextProjector(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def forward(self, context, positions):
        cos, sin = self.base.rotary_emb(context, positions)
        result = []
        for layer in self.base.body:
            key, value = layer.self_attn.project_context(context, cos, sin)
            result.extend([key, value])
        return tuple(result)


class CommittedContextKV:
    def __init__(self, base, projector, capacity):
        shape = (1, base.config.num_key_value_heads, capacity, base.config.head_dim)
        self.buffers = tuple(torch.empty(shape, dtype=base.fc.weight.dtype, device=base.fc.weight.device)
                             for _ in range(2 * len(base.body)))
        self.projector, self.capacity, self.length = projector, capacity, 0

    def append(self, context, positions):
        count = context.shape[1]
        if count != positions.shape[1] or self.length + count > self.capacity:
            raise ValueError('Invalid committed context append')
        if count:
            for buffer, value in zip(self.buffers, self.projector(context, positions)):
                buffer[:, :, self.length:self.length + count].copy_(value)
        self.length += count

    def window(self, end, size):
        if not 0 <= end <= self.length:
            raise ValueError('Cannot read uncommitted context KV')
        start = max(0, end - size)
        return tuple(buffer[:, :, start:end] for buffer in self.buffers)


class CachedFreshProgram(nn.Module):
    def __init__(self, model, block_size):
        super().__init__()
        self.model, self.block_size = model, block_size
        self.register_buffer('target_embedding', model.base._embed_weight)
        self.target_head = model.base._lm_head

    def forward(self, anchor, position, context, mask, positions, *kv):
        pairs = tuple((kv[2*i], kv[2*i+1]) for i in range(len(self.model.base.body)))
        return self.model.draft(anchor, position, self.block_size, context, mask, positions, context_kv=pairs)


class CachedDraftProgram(CachedFreshProgram):
    def __init__(self, model, block_size, position_choices, *, return_hidden=False):
        super().__init__(model, block_size)
        self.position_choices = position_choices
        self.return_hidden = return_hidden
        self.taps = sorted(set(model.early_layers) | {model.base.config.probe_layer})

        self.projector = context_projector(model)

    def forward(self, context, mask, positions, start, position, anchors, *hidden_and_kv):
        d = self.model.base
        hidden, kv = hidden_and_kv[:len(self.taps)], hidden_and_kv[len(self.taps):]
        features = dict(zip(self.taps, hidden))
        anchor_position = (start if self.position_choices == 1 else start[:, None]) + position
        fresh = self.model.early_context(features)
        current = start + torch.arange(hidden[0].shape[1], device=context.device)[None]
        all_positions = torch.cat([positions, current], 1)
        valid = torch.cat([mask, torch.ones_like(current, dtype=torch.bool)], 1)
        if self.position_choices == 1:
            visibility = (valid & (all_positions < anchor_position[:, None])
                          & (all_positions >= anchor_position[:, None] - d.config.context_window))
            fresh_valid = visibility[:, positions.shape[1]:]
        else:
            visibility = (valid[:, None] & (all_positions[:, None] < anchor_position[:, :, None])
                          & (all_positions[:, None] >= anchor_position[:, :, None] - d.config.context_window))
            fresh_valid = visibility.any(1)[:, positions.shape[1]:]
        # Preserve the ordinary branch mask (including finite context windows).
        # Only the <=B fresh rows require new projections at the h28 hook.
        extension = self.projector(torch.where(fresh_valid[..., None], fresh, 0.), current)
        joined = tuple(torch.cat([old, new], 2) for old, new in zip(kv, extension))
        pairs = tuple((joined[2*i], joined[2*i+1]) for i in range(len(d.body)))
        if self.return_hidden:
            return self.model.choice_hidden(anchors, anchor_position, context, visibility, all_positions,
                                            block_size=self.block_size, context_kv=pairs)
        return self.model.draft_choices(anchors, anchor_position, context, visibility, all_positions,
                                       block_size=self.block_size, context_kv=pairs)


def quantize(x):
    group = min(32, x.shape[-1])
    if x.shape[-1] % group:
        raise ValueError('Head width must be divisible by the quantization group')
    grouped = x.float().reshape(*x.shape[:-1], x.shape[-1] // group, group)
    scale = (grouped.abs().amax(-1) / 127.).clamp_min(2.**-24).to(torch.float16)
    q = (grouped / scale.float()[..., None]).round().clamp(-127, 127).to(torch.int8)
    return q.reshape_as(x), scale


def dequantize(q, scale, dtype):
    grouped = q.float().reshape(*q.shape[:-1], scale.shape[-1], -1)
    return (grouped * scale.float()[..., None]).reshape_as(q).to(dtype)


def fake_quantize(x):
    q, scale = quantize(x.detach())
    return x + (dequantize(q, scale, x.dtype) - x).detach()


class LayerContextProjector(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, context, positions):
        return self.model.project_context(context, positions)


def context_projector(model):

    return LayerContextProjector(model) if hasattr(model, 'project_context') else ContextProjector(model.base)


class Int8ContextKV:
    def __init__(self, base, projector, capacity):
        self.projector, self.capacity, self.length = projector, capacity, 0
        self.dtype = base.fc.weight.dtype
        width = base.config.head_dim
        shape = (1, base.config.num_key_value_heads, capacity, width)
        groups = width // min(32, width)
        self.payloads = tuple(torch.empty(shape, device=base.fc.weight.device, dtype=torch.int8)
                              for _ in range(2 * len(base.body)))
        self.scales = tuple(torch.empty((*shape[:-1], groups), device=base.fc.weight.device, dtype=torch.float16)
                           for _ in self.payloads)

    def append(self, context, positions):
        count = context.shape[1]
        if count != positions.shape[1] or self.length + count > self.capacity:
            raise ValueError('Invalid INT8 committed context append')
        if count:
            for payload, scale_buffer, value in zip(self.payloads, self.scales, self.projector(context, positions)):
                q, scale = quantize(value)
                payload[:, :, self.length:self.length+count].copy_(q)
                scale_buffer[:, :, self.length:self.length+count].copy_(scale)
        self.length += count

    def window(self, end, size):
        if not 0 <= end <= self.length:
            raise ValueError('Cannot read uncommitted INT8 history')
        start = max(0, end - size)
        return tuple(dequantize(q[:, :, start:end], s[:, :, start:end], self.dtype)
                     for q, s in zip(self.payloads, self.scales))

    def allocated_bytes(self):
        return sum(x.numel() * x.element_size() for x in (*self.payloads, *self.scales))


def committed_cache(model, projector, capacity):

    cache = Int8ContextKV if getattr(model, 'kv_precision', 'bf16') == 'int8' else CommittedContextKV
    return cache(model.base, projector, capacity)


def taps(hidden_states, layer_ids: list[int]) -> torch.Tensor:
    """Concatenate the verifier taps (output of layer l = hidden_states[l + 1]) -> [B, T, 5D]."""
    return torch.cat([hidden_states[l + 1] for l in layer_ids], dim=-1)


class ReservedDynamicLayer(DynamicLayer):
    def __init__(self, capacity):
        super().__init__()
        self.capacity, self.length = capacity, 0

    def lazy_initialization(self, key_states, value_states):
        self.dtype, self.device = key_states.dtype, key_states.device
        self.keys = key_states.new_empty((*key_states.shape[:-2], self.capacity, key_states.shape[-1]))
        self.values = value_states.new_empty((*value_states.shape[:-2], self.capacity, value_states.shape[-1]))
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if torch.is_grad_enabled():
            raise ValueError('Reserved eager KV storage requires inference/no_grad')
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        end = self.length + key_states.shape[-2]
        if end > self.capacity:
            raise ValueError('Reserved eager KV capacity exceeded')
        self.keys[..., self.length:end, :].copy_(key_states)
        self.values[..., self.length:end, :].copy_(value_states)
        self.length = end
        return self.keys[..., :end, :], self.values[..., :end, :]

    def get_seq_length(self):
        return self.length

    def crop(self, tokens_to_remove):
        if tokens_to_remove < 0:
            self.length = max(0, self.length + tokens_to_remove)
        elif tokens_to_remove > 0:
            self.length = min(self.length, tokens_to_remove)

    def reset(self):
        self.length = 0


def reserved_cache(config, capacity):
    if capacity < 1 or config.model_type != 'qwen3' or any(
            t != 'full_attention' for t in getattr(config, 'layer_types', []) or []):
        raise ValueError('Reserved eager cache supports positive-capacity full-attention Qwen3 only')
    return Cache(layers=[ReservedDynamicLayer(capacity) for _ in range(config.num_hidden_layers)])


class PackedContextProjector(nn.Module):
    """Project every layer's context K/V in one GEMM with frozen packed weights."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        projections = [p for layer in base.body
                       for p in (layer.self_attn.k_proj, layer.self_attn.v_proj)]
        if any(p.bias is not None for p in projections):
            raise ValueError('Packed context projection requires bias-free K/V')
        self.register_buffer('weight', torch.cat([p.weight.detach() for p in projections]))

    def forward(self, context, positions):
        from transformers.models.qwen3.modeling_qwen3 import rotate_half
        b, n, _ = context.shape
        heads, width = self.base.config.num_key_value_heads, self.base.config.head_dim
        projected = F.linear(context, self.weight).split(heads * width, -1)
        cos, sin = self.base.rotary_emb(context, positions)
        result = []
        for i, layer in enumerate(self.base.body):
            k = layer.self_attn.k_norm(projected[2*i].reshape(b, n, heads, width)).transpose(1, 2)
            v = projected[2*i+1].reshape(b, n, heads, width).transpose(1, 2)
            result.extend([k * cos[:, None] + rotate_half(k) * sin[:, None], v])
        return tuple(result)


class StaticKVProgram(CachedDraftProgram):
    """Prefix, speculative context, and branch K/V share persistent storage.

Only B speculative-context rows and J*B branch rows are written at each cycle;
the committed prefix is already in place. The verifier waits for this reader
before committing any new context. Speculative rows never enter that prefix.
"""
    pack_mask = None

    def __init__(self, model, block_size, buffers, capacity):
        super().__init__(model, block_size, 2)
        self.buffers, self.capacity = buffers, capacity

    def forward(self, context, mask, positions, start, position, anchors, *hidden_and_kv):
        from headstart.models.drafters.parallel import draft_attention_mask
        d, block = self.model.base, self.block_size
        hidden = hidden_and_kv[:len(self.taps)]
        features = dict(zip(self.taps, hidden))
        anchor_position = start[:, None] + position
        current = start + torch.arange(hidden[0].shape[1], device=context.device)[None]
        all_positions = torch.cat([positions, current], 1)
        valid = torch.cat([mask, torch.ones_like(current, dtype=torch.bool)], 1)
        visibility = (valid[:, None] & (all_positions[:, None] < anchor_position[:, :, None])
                      & (all_positions[:, None] >= anchor_position[:, :, None] - d.config.context_window))
        fresh_valid = visibility.any(1)[:, self.capacity:]
        fresh = self.model.early_context(features)
        extension = self.projector(torch.where(fresh_valid[..., None], fresh, 0.), current)
        context_length = self.capacity + block
        for dst, src in zip(self.buffers, extension):
            dst[:, :, self.capacity:context_length].copy_(src)
        batch, choices = anchors.shape
        rows = choices * block
        tokens = anchors.new_full((batch, choices, block), d.config.mask_token_id)
        tokens[:, :, 0] = anchors
        h = d.embed(tokens.reshape(batch, rows))
        span_positions = (anchor_position[:, :, None] + torch.arange(block, device=h.device)).reshape(batch, rows)
        reduced = visibility.any(1)
        if self.pack_mask is None:
            prefix = visibility.repeat_interleave(block, dim=1)[:, None]
            branch = torch.arange(rows, device=h.device) // block
            own = (branch[:, None] == branch[None, :])[None, None]
            full_visibility = torch.cat([prefix, own], -1)
            attention_mask = draft_attention_mask(reduced, rows, h, full_visibility)
        else:
            attention_mask = self.pack_mask(visibility, block, all_positions, span_positions)
        cos, sin = d.rotary_emb(h, span_positions)
        for i, layer in enumerate(d.body):
            scratch = self.buffers[2*i:2*i+2]
            pairs = tuple(t[:, :, :context_length] for t in scratch)
            h = layer(h, context, reduced, cos, sin, trust=None,
                      context_kv=pairs, attention_kv=scratch, attention_mask=attention_mask)
        h = h.reshape(batch, choices, block, -1)[:, :, 1:]
        return h if self.return_hidden else d.readout(h)


def _enable_selected_readout(runner):
    """Keep branch hidden states; project vocabulary only for a reused branch."""
    from headstart.runtime.branch_selection import select_into
    runner.program.draft.return_hidden = True
    runner.selected_hidden = torch.empty((1, runner.Bk-1, runner.model.base.config.hidden_size),
        device=runner.device, dtype=runner.next_logits.dtype)

    def select(self, which, needed):
        def readout():
            select_into(self.drafts, which, needed, self.selected_hidden)
            self._store_next_logits(self.model.base.readout(self.selected_hidden))
        self._conditional(needed, readout)
    runner._select_next = MethodType(select, runner)


def _enable_compact_proposals(runner):
    """Move vocabulary statistics into overlap; hand off only compact proposals."""
    from headstart.runtime.decoding.drafter_kernels import proposal_inputs_fused
    b, device = runner.Bk, runner.device
    runner.compact_tokens = torch.zeros((1, b), dtype=torch.long, device=device)
    runner.compact_conf = torch.zeros((1, b, 11 if hasattr(runner.model.base, 'probability_head') else 3), dtype=torch.float32, device=device)
    runner.compact_alt = torch.zeros((1, b, 8), dtype=torch.long, device=device)
    old_state, old_parallel = runner._state, runner._parallel

    def state(self):
        return [*old_state(), self.compact_tokens, self.compact_conf, self.compact_alt]

    def store(self, logits):
        fields = proposal_inputs_fused(logits, logits.argmax(-1), self.anchor, chunk_entropy=True,
                                      with_alt_logp=hasattr(self.model.base, "probability_head"))
        for dst, src in zip((self.compact_tokens, self.compact_conf, self.compact_alt), fields):
            dst.copy_(src)

    def prepare(self, proposed=None):
        self.compact_tokens[:, 0].copy_(self.anchor)
        self.span = SimpleNamespace(tokens=self.compact_tokens, conf=self.compact_conf,
                                    alt_ids=self.compact_alt)
        return self.span.tokens

    def parallel(self):
        old_parallel()
        # Preserve the native top-k tie behavior and log-softmax implementation.
        # Each branch is a batch row, avoiding an unnecessary all-branch flatten copy.
        from headstart.runtime.branch_selection import proposal_inputs
        branches = self.drafts.shape[1]
        logits = self.drafts[0]
        self.branch_fields = proposal_inputs(logits, logits.argmax(-1),
                                             self.anchor.expand(branches), with_alt_logp=hasattr(self.model.base, "probability_head"))
        self.mark('d1')

    def select(self, which, needed):
        def copy():
            for dst, src in zip((self.compact_tokens, self.compact_conf, self.compact_alt), self.branch_fields):
                dst.copy_(src.index_select(0, which))
        self._conditional(needed, copy)

    runner._state = MethodType(state, runner)
    runner._store_next_logits = MethodType(store, runner)
    runner._prepare_span = MethodType(prepare, runner)
    runner._proposal_tokens = MethodType(lambda self: self.compact_tokens[:, 1:], runner)
    runner._parallel = MethodType(parallel, runner)
    runner._select_next = MethodType(select, runner)


@contextmanager
def _cached_rotary(base, cos, sin):
    module = base.rotary_emb
    had = 'forward' in module.__dict__
    original = module.forward
    def forward(self, x, position_ids):
        return cos[position_ids], sin[position_ids]
    module.forward = MethodType(forward, module)
    try:
        yield
    finally:
        if had:
            module.forward = original
        else:
            del module.forward


def enable_architecture(runner, *, readout=None, static_kv=False, packed_kv=False,
                        rotary_cache=False, fused_pointwise=False, fused_routing=False,
                        verifier_priority=False):
    if runner.graph is not None or not runner.cache_context or not runner.conditional_fallback:
        raise ValueError('Architecture experiments require uncaptured cached conditional adaptive runtime')
    if readout not in (None, 'selected', 'compact'):
        raise ValueError('Unknown readout mode')
    # Compact fallback relies on the pipeline's _store_next_logits hook.
    from headstart.runtime.decoding.parallel_cycle import PipelinedAdaptive
    if readout == 'compact' and not isinstance(runner, PipelinedAdaptive):
        raise ValueError('Compact proposals require the pipelined adaptive runner')
    d = runner.model.base
    if static_kv:
        rows = runner.max_len + runner.Bk + (runner.budget + runner.bonus_count)*runner.Bk
        shape = (1, d.config.num_key_value_heads, rows, d.config.head_dim)
        buffers = tuple(torch.zeros(shape, device=runner.device, dtype=d.fc.weight.dtype)
                        for _ in range(2*len(d.body)))
        runner.context_kv = buffers
        runner.program.draft = StaticKVProgram(runner.model, runner.Bk, buffers, runner.max_len).eval()
    if packed_kv:
        if hasattr(runner.model, 'project_context'):
            runner.projector = context_projector(runner.model).eval()
        else:
            runner.projector = PackedContextProjector(d).eval()
        runner.program.draft.projector = runner.projector
    if readout == 'selected':
        _enable_selected_readout(runner)
    elif readout == 'compact':
        _enable_compact_proposals(runner)
    if rotary_cache:
        if getattr(d.rotary_emb, 'rope_type', 'default') != 'default':
            raise ValueError('Cached rotary tables support fixed default RoPE only')
        positions = torch.arange(runner.max_len + 3*runner.Bk, device=runner.device)[None]
        with torch.inference_mode():
            cos, sin = d.rotary_emb(runner.features, positions)
        old_step = runner.step
        def step(self):
            if self.graph is None:
                with _cached_rotary(d, cos[0], sin[0]):
                    return old_step()
            return old_step()
        runner.step = MethodType(step, runner)
    if fused_pointwise:
        from headstart.runtime.decoding.drafter_kernels import enable_fused_pointwise
        enable_fused_pointwise(runner)
    if fused_routing:
        from headstart.runtime.branch_selection import enable_fused_routing
        enable_fused_routing(runner)
    if verifier_priority:
        if runner.device.type != 'cuda':
            raise ValueError('Verifier stream priority requires CUDA')
        runner.node_priority = True
        runner.verifier_priority_stream = torch.cuda.Stream(device=runner.device, priority=-1)
        previous = runner.step
        def priority_step(self):
            caller = torch.cuda.current_stream(self.device)
            stream = self.verifier_priority_stream
            stream.wait_stream(caller)
            with torch.cuda.stream(stream):
                result = previous()
            caller.wait_stream(stream)
            return result
        runner.step = MethodType(priority_step, runner)


class StaticGeneralizedProgram(CachedDraftProgram):
    pack_mask = None

    def __init__(self, model, buffers, capacity):
        super().__init__(model, 8, 2)
        self.buffers, self.capacity = buffers, capacity
        self.return_hidden = False

    def forward(self, context, mask, positions, start, position, anchors, *hidden_and_kv):
        d = self.model.base
        hidden = hidden_and_kv[:len(self.taps)]
        anchor_position = start[:, None]+position
        current = start+torch.arange(8, device=context.device)[None]
        all_positions = torch.cat([positions, current], 1)
        valid = torch.cat([mask, torch.ones_like(current, dtype=torch.bool)], 1)
        visible = (valid[:, None] & (all_positions[:, None] < anchor_position[..., None])
                   & (all_positions[:, None] >= anchor_position[..., None]-d.config.context_window))
        fresh = self.model.early_context(dict(zip(self.taps, hidden)))
        extension = self.projector(torch.where(visible.any(1)[:, self.capacity:, None], fresh, 0.), current)
        length = self.capacity+8
        for dst, src in zip(self.buffers, extension):
            dst[:, :, self.capacity:length].copy_(src)
        pairs = tuple((self.buffers[2*i][:, :, :length], self.buffers[2*i+1][:, :, :length])
                      for i in range(len(d.body)))
        return self.model.draft_choices(anchors, anchor_position, context, visible, all_positions,
                                       context_kv=pairs, attention_kv=self.buffers,
                                       return_hidden=self.return_hidden, pack_mask=self.pack_mask)


def enable_context_kv(runner):
    """Shared context/KV implementation, using ordinary PyTorch kernels."""
    if runner.graph is not None:
        raise ValueError('Install before capture')
    d = runner.model.base
    length = runner.max_len+8+(runner.budget+runner.bonus_count)*d.body_rows
    shape = (1, d.config.num_key_value_heads, length, d.config.head_dim)
    runner.context_kv = tuple(torch.zeros(shape, device=runner.device, dtype=d.fc.weight.dtype)
                              for _ in range(2*len(d.body)))
    runner.static_draft_kv = True
    runner.program.draft = StaticGeneralizedProgram(runner.model, runner.context_kv, runner.max_len).eval()
    enable_architecture(runner, packed_kv=True, rotary_cache=True)
    runner.generalized_optimization_stack = 'context_kv_only'
