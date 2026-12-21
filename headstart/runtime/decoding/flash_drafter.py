"""FlashInfer FA2 attention for a single request's packed parallel branches."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack_branch_mask(PREFIX, CTX_POS, SPAN_POS, OUT, CONTEXT: tl.constexpr,
                      ROWS: tl.constexpr, BLOCK: tl.constexpr, WINDOW: tl.constexpr, CAUSAL: tl.constexpr,
                      BRANCH_STRIDE: tl.constexpr, KEY_STRIDE: tl.constexpr,
                      CTX_STRIDE: tl.constexpr, SPAN_STRIDE: tl.constexpr,
                      TILE: tl.constexpr):
    # FlashInfer flattens the entire [query, key] matrix before packing.
    # A byte can therefore contain the end of one row and the start of another.
    byte = tl.program_id(0) * TILE + tl.arange(0, TILE)
    shift = tl.arange(0, 8)
    bit = byte[:, None] * 8 + shift[None, :]
    width = CONTEXT + ROWS
    row, key = bit // width, bit % width
    branch = row // BLOCK
    prefix = tl.load(PREFIX + branch * BRANCH_STRIDE + key * KEY_STRIDE,
                     (row < ROWS) & (key < CONTEXT), other=False)
    own = (key >= CONTEXT) & ((key - CONTEXT) // BLOCK == branch)
    visible = (row < ROWS) & (prefix | own)
    if WINDOW > 0 or CAUSAL:
        qpos = tl.load(SPAN_POS + row * SPAN_STRIDE, row < ROWS, other=0)
        cpos = tl.load(CTX_POS + key * CTX_STRIDE, key < CONTEXT, other=0)
        spos = tl.load(SPAN_POS + (key - CONTEXT) * SPAN_STRIDE, key >= CONTEXT, other=0)
        distance = qpos - tl.where(key < CONTEXT, cpos, spos)
        if CAUSAL:
            visible = visible & (distance >= 0)
        if WINDOW > 0:
            visible = visible & (tl.abs(distance) < WINDOW)
    packed = tl.sum(visible.to(tl.int32) << shift[None, :], axis=1)
    tl.store(OUT + byte, packed.to(tl.uint8), byte * 8 < ROWS * width)


class PackedBranchMask:
    def __init__(self, data, rows, keys):
        self.data, self.rows, self.keys = data, rows, keys

    def attend(self, q, k, v):
        from flashinfer import single_prefill_with_kv_cache

        if (q.shape[0] != 1 or k.shape[0] != 1 or k.shape != v.shape
                or q.shape[2] != self.rows or k.shape[2] != self.keys):
            raise ValueError('Packed branch mask does not match Q/K/V geometry')
        # Persistent K/V windows are head-major views with a larger head stride.
        out = single_prefill_with_kv_cache(q[0].transpose(0, 1), k[0], v[0],
            packed_custom_mask=self.data, kv_layout='HND', causal=False, backend='fa2')
        return out.transpose(0, 1).unsqueeze(0)


def pack_branch_mask(prefix, block, context_positions, span_positions, window=None, *, causal=False):
    """Pack a layer's visible context and own branch, using absolute token positions."""
    batch, branches, context = prefix.shape
    rows = branches * block
    if (batch != 1 or not rows or block <= 0 or prefix.dtype != torch.bool
            or context_positions.shape != (1, context) or span_positions.shape != (1, rows)
            or (window is not None and window <= 0)):
        raise ValueError('Invalid single-request branch visibility or sliding window')
    keys = context + rows
    size = triton.cdiv(rows * keys, 8)
    data = torch.empty(size, device=prefix.device, dtype=torch.uint8)
    _pack_branch_mask[(triton.cdiv(size, 128),)](
        prefix, context_positions, span_positions, data, context, rows, block, window or 0, causal,
        prefix.stride(1), prefix.stride(2), context_positions.stride(1),
        span_positions.stride(1), 128)
    return PackedBranchMask(data, rows, keys)


@torch.jit.script_if_tracing
def _worker_flash_attention(query, keys, values, cu_query, cu_key, live):
    # Keep context length dynamic in the LibTorch trace and launch ATen directly
    # on the worker stream, without a Python-backed custom operator.
    branches = live.size(0)
    return torch.ops.aten._flash_attention_forward(
        query, keys, values, cu_query, cu_key, query.size(0) // branches,
        keys.size(0) // branches, 0., False, False,
        window_size_left=-1, window_size_right=-1, seqused_k=live, num_splits=1)[0]


class FlashBranchMask:
    """One noncausal FlashAttention sequence per DFlash branch.

    Each branch gathers its own span plus the visible context in original order.
    Fixed strides keep the layout capturable; seqused_k hides the padding.
    """
    def __init__(self, prefix, block):
        if prefix.shape[0] != 1:
            raise ValueError('Branch FlashAttention requires batch size one')
        branches, context = prefix.shape[1:]
        self.block = block
        self.width = context + block
        device = prefix.device
        own = torch.arange(branches * block, device=device).reshape(branches, block) + context
        shared = torch.arange(context, device=device).expand(branches, -1)
        indices = torch.cat((shared, own), dim=1)
        valid = torch.cat((prefix[0], torch.ones_like(own, dtype=torch.bool)), dim=1)
        order = torch.argsort((~valid).int(), dim=1, stable=True)
        self.indices = indices.gather(1, order).flatten()
        offsets = torch.arange(branches + 1, device=device, dtype=torch.int32)
        self.cu_q, self.cu_k = offsets * block, offsets * self.width
        self.live = valid.sum(dim=1, dtype=torch.int32)

    def attend(self, q, k, v):
        from torch.nn.attention.varlen import varlen_attn
        keys = k[0].transpose(0, 1).index_select(0, self.indices)
        values = v[0].transpose(0, 1).index_select(0, self.indices)
        query = q[0].transpose(0, 1)
        if torch.jit.is_tracing():
            out = _worker_flash_attention(query, keys, values, self.cu_q, self.cu_k, self.live)
        else:
            out = varlen_attn(query, keys, values, self.cu_q, self.cu_k,
                              self.block, self.width, seqused_k=self.live,
                              enable_gqa=True, num_splits=1)
        return out.transpose(0, 1).unsqueeze(0)


def pack_flash_branch_mask(prefix, block, context_positions, span_positions):
    return FlashBranchMask(prefix, block)


def generalized_branch_mask(prefix, block, context_positions, span_positions, window, *, causal):
    """Build the noncausal full-attention mask for a graphed DeepSpec drafter."""
    if window is not None or causal:
        raise ValueError('Expected noncausal full-attention draft layers')
    return FlashBranchMask(prefix, block)


def enable_flashinfer_drafter(runner):
    """Install on the parallel drafter only, after static KV setup and before capture."""
    from headstart.runtime.decoding.context_kv import StaticKVProgram
    from headstart.runtime.decoding.context_kv import StaticGeneralizedProgram

    program = runner.program.draft
    if (runner.graph is not None or getattr(runner, 'window_graphs', None)
            or getattr(runner, 'native_mode', False)
            or not isinstance(program, (StaticKVProgram, StaticGeneralizedProgram))):
        raise ValueError('FlashInfer branch attention requires an uncaptured adaptive static-KV runner')
    if (runner.device.type != 'cuda' or torch.cuda.get_device_capability(runner.device)[0] not in (8, 9)
            or program.model.training or program.model.base.fc.weight.dtype not in (torch.float16, torch.bfloat16)):
        raise ValueError('FlashInfer branch attention requires FP16/BF16 inference on Ampere or Hopper')
    try:
        import flashinfer
        if not callable(getattr(flashinfer, 'single_prefill_with_kv_cache', None)):
            raise ImportError('Missing FlashInfer prefill kernel')
    except ImportError as exc:
        raise ImportError('FlashInfer with single_prefill_with_kv_cache is required in the runtime environment') from exc
    program.pack_mask = pack_branch_mask
