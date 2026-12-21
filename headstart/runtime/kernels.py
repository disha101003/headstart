"""Qwen pointwise kernels for CUDA graph capture."""
from contextlib import contextmanager
import types

import torch
import triton
import triton.language as tl


@triton.jit
def _rope(X, C, S, Y, H: tl.constexpr, N: tl.constexpr, D: tl.constexpr,
          XS0: tl.constexpr, XS1: tl.constexpr, XS2: tl.constexpr,
          YS0: tl.constexpr, YS1: tl.constexpr, YS2: tl.constexpr,
          CS0: tl.constexpr, CS1: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    b, h, n = row // (H*N), (row // N) % H, row % N
    d = tl.arange(0, BLOCK)
    other = (d + D//2) % D
    x = tl.load(X+b*XS0+h*XS1+n*XS2+d, d < D, 0).to(tl.float32)
    r = tl.load(X+b*XS0+h*XS1+n*XS2+other, d < D, 0).to(tl.float32)
    r = tl.where(d < D//2, -r, r)
    c = tl.load(C+b*CS0+n*CS1+d, d < D, 0).to(tl.float32)
    s = tl.load(S+b*CS0+n*CS1+d, d < D, 0).to(tl.float32)
    dtype = X.dtype.element_ty
    a = (x*c).to(dtype).to(tl.float32)
    z = (r*s).to(dtype).to(tl.float32)
    tl.store(Y+b*YS0+h*YS1+n*YS2+d, a+z, d < D)


def rotary(x, cos, sin):
    """Apply RoPE to [batch, heads, tokens, head_dim] with per-token cos/sin tables."""
    if x.ndim != 4 or x.stride(-1) != 1 or cos.stride(-1) != 1 or cos.stride() != sin.stride():
        raise ValueError('Expected Qwen3 [batch, heads, tokens, head_dim] RoPE tensors')
    y = torch.empty_like(x)
    b, h, n, d = x.shape
    _rope[(b*h*n,)](x, cos, sin, y, h, n, d, *x.stride()[:3], *y.stride()[:3],
                   *cos.stride()[:2], triton.next_power_of_2(d), enable_fp_fusion=False)
    return y


# x * rsqrt(variance + eps), rounded to the input dtype, then multiplied by the weight.
@triton.jit
def _rms_tail(X, W, VAR, Y, D: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    x = tl.load(X+row*D+d, d < D, 0).to(tl.float32)
    w = tl.load(W+d, d < D, 0).to(tl.float32)
    variance = tl.load(VAR+row)
    scaled = (x*tl.rsqrt(variance+EPS)).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y+row*D+d, scaled*w, d < D)


def rms_native_reduction(module, x):
    """RMSNorm forward: the variance comes from PyTorch's own FP32 mean, so its
    reduction order is unchanged; only the elementwise tail is one kernel."""
    variance = x.float().pow(2).mean(-1, keepdim=True)
    x = x.contiguous()
    y = torch.empty_like(x)
    d = x.shape[-1]
    _rms_tail[(x.numel()//d,)](x, module.weight, variance, y, d, module.variance_epsilon,
                              triton.next_power_of_2(d), enable_fp_fusion=False)
    return y


def attention_forward(module, hidden_states, position_embeddings, attention_mask,
                      past_key_values=None, **kwargs):
    # Mirrors Qwen3Attention.forward, including the same attention backend
    # call; only RoPE is replaced by the Triton kernel.
    from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS, eager_attention_forward
    shape = (*hidden_states.shape[:-1], -1, module.head_dim)
    q = module.q_norm(module.q_proj(hidden_states).view(shape)).transpose(1, 2)
    k = module.k_norm(module.k_proj(hidden_states).view(shape)).transpose(1, 2)
    v = module.v_proj(hidden_states).view(shape).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = rotary(q, cos, sin), rotary(k, cos, sin)
    if past_key_values is not None:
        k, v = past_key_values.update(k, v, module.layer_idx)
    interface = ALL_ATTENTION_FUNCTIONS.get_interface(module.config._attn_implementation, eager_attention_forward)
    out, weights = interface(module, q, k, v, attention_mask, dropout=0.0,
                            scaling=module.scaling, sliding_window=module.sliding_window, **kwargs)
    out = out.reshape(*hidden_states.shape[:-1], -1).contiguous()
    return module.o_proj(out), weights


@contextmanager
def pointwise_capture(*roots, rms=False):
    """Temporarily replace the forward of every Qwen3Attention (and, with `rms`,
    every Qwen3RMSNorm) under `roots`. Inference only; restored on exit."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3RMSNorm
    saved, visited = [], set()
    try:
        for root in roots:
            for module in root.modules():
                if id(module) in visited:
                    continue
                visited.add(id(module))
                replacement = (attention_forward if type(module) is Qwen3Attention else
                               rms_native_reduction if rms and type(module) is Qwen3RMSNorm else None)
                if replacement is not None:
                    if module.training:
                        raise ValueError('Pointwise capture supports inference only')
                    had_instance_forward = 'forward' in module.__dict__
                    saved.append((module, had_instance_forward, module.forward))
                    module.forward = types.MethodType(replacement, module)
        yield
    finally:
        for module, had_instance_forward, original in reversed(saved):
            if had_instance_forward:
                module.forward = original
            else:
                del module.forward


def enable_pointwise_capture(runner, *roots, rms=False, apply_eager=False):
    """Patch the kernels in only for the step that warms up and captures the CUDA graph.

    With `apply_eager`, a runner that does not use graphs is patched on every
    step instead. Prefill always runs stock PyTorch.
    """
    original = runner.step

    def step(self):
        if (self.graph is None and self.use_graph) or (apply_eager and not self.use_graph):
            with pointwise_capture(*roots, rms=rms):
                return original()
        return original()

    runner.step = types.MethodType(step, runner)
