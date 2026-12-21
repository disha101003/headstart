"""Target/cache wrappers and native DFlash draft graphs."""

from __future__ import annotations

import os

import torch
from torch import nn
from transformers import StaticCache

from dflash.model import (
    DFlashDraftModel,
    _crop_to,
    _draft_value,
    _make_cache,
    _output_head,
    _raw_input_embeddings,
)



class _NodePriorityGraph:
    """A captured graph instantiated with cudaGraphInstantiateFlagUseNodePriority.

    Stream capture records the capturing stream's priority on every kernel node (verifier stream
    high, body stream default), but torch instantiates without that flag, so on replay every node
    runs at the priority of the stream the graph is launched into. With the flag the body nodes
    forked inside the verifier graph keep their lower priority, as in the eager-verifier setting.
    Needs cuda-python (cuda.bindings). The torch graph is kept alive: it owns the cudaGraph_t and
    the graph's memory pool."""

    def __init__(self, g: torch.cuda.CUDAGraph):
        from cuda.bindings import runtime as rt

        self._rt, self.g = rt, g
        graph = rt.cudaGraph_t(g.raw_cuda_graph())
        err, _, n = rt.cudaGraphGetNodes(graph, 0)
        err, nodes, n = rt.cudaGraphGetNodes(graph, n)
        self.priorities: dict[int, int] = {}
        for nd in nodes:
            if rt.cudaGraphNodeGetType(nd)[1] == rt.cudaGraphNodeType.cudaGraphNodeTypeKernel:
                a = rt.cudaGraphKernelNodeGetAttribute(nd, rt.cudaLaunchAttributeID.cudaLaunchAttributePriority)[1]
                self.priorities[a.priority] = self.priorities.get(a.priority, 0) + 1
        err, self.exec = rt.cudaGraphInstantiateWithFlags(
            graph, int(rt.cudaGraphInstantiateFlags.cudaGraphInstantiateFlagUseNodePriority))
        assert err == rt.cudaError_t.cudaSuccess, err

    def replay(self) -> None:
        (err,) = self._rt.cudaGraphLaunch(self.exec, torch.cuda.current_stream().cuda_stream)
        assert err == self._rt.cudaError_t.cudaSuccess, err

    def __del__(self):
        try:
            self._rt.cudaGraphExecDestroy(self.exec)
        except Exception:
            pass


def _warm_and_capture(fn, pre=None, post=None, n_warmup: int = 2, node_priority: bool = False):
    """Run `fn` eagerly n_warmup times on the current stream, then capture it. `pre` / `post` run
    around every eager call, outside the capture (host-side state such as cache cursors must not
    be baked into the graph); `pre` also runs before the capture. Returns (graph, out)."""
    for _ in range(n_warmup):
        if pre is not None:
            pre()
        fn()
        if post is not None:
            post()
    if pre is not None:
        pre()
    g = torch.cuda.CUDAGraph(keep_graph=True) if node_priority else torch.cuda.CUDAGraph()
    stream = torch.cuda.current_stream()
    if stream == torch.cuda.default_stream():
        stream = None  # capture is not allowed on the default stream: torch.cuda.graph uses a side stream
    with torch.cuda.graph(g, stream=stream):
        out = fn()
    # The capture records kernels without executing them: no `post` here (device state did not
    # advance) and the caller must replay once to actually compute `out` for the current inputs.
    if node_priority:
        return _NodePriorityGraph(g), out
    return g, out


class _CacheCursor:
    """Write pointer of a transformers StaticCache. Every StaticLayer keeps `cumulative_length` on the
    device and writes new keys at cumulative_length .. +n (ignoring `cache_position`), advancing it
    in place. Once the layers are initialized (first prefill) their counters are replaced by views
    of one shared tensor, so repositioning all layers is a single fill_ and the host-side `value`
    mirrors the device."""

    def __init__(self, cache: StaticCache):
        self.cache = cache
        self.value = 0
        self._shared = None
        self._debug = bool(os.environ.get("DEBUG_CURSOR"))

    def _bind(self) -> bool:
        if self._shared is not None:
            return True
        layers = [l for l in self.cache.layers if getattr(l, "is_initialized", False)]
        if not layers:
            return False
        self._shared = torch.stack([l.cumulative_length.detach().clone() for l in layers]).to(layers[0].cumulative_length.device)
        for i, l in enumerate(layers):
            l.cumulative_length = self._shared[i]
        return True

    def set(self, value: int) -> None:
        if not self._bind():  # before the first prefill: the layers start at 0
            assert value == 0, "cannot position an uninitialized static cache"
            self.value = 0
            return
        if self._debug:
            dev = self._shared.tolist()
            assert all(v == self.value for v in dev), f"cache cursor out of sync: host {self.value}, device {dev}"
        if value != self.value:
            self._shared.fill_(value)
        self.value = value

    def advanced(self, n: int) -> None:
        self.value += n

    def resync(self) -> None:
        """Re-read the host mirror from the device after a graph moved the cursor itself (fused cycles)."""
        if self._bind():
            self.value = int(self._shared[0].item())


def dynamic_attention_options(target):
    if getattr(target, '_matched_attention', None):
        return dict(attention_mask={'full_attention': None}, flash_dynamic=True)
    return {}


class DynamicTarget:
    """The eager target with a DynamicCache: exactly the calls the loops made before."""

    use_graph = False

    def __init__(self, target: nn.Module, *, last_prefill_logit=False, cache_capacity=None, matched_attention=True):
        self.target = target
        self.cache = None
        self.last_prefill_logit = last_prefill_logit
        self.cache_capacity = cache_capacity
        self.attention_options = dynamic_attention_options(target) if matched_attention else {}

    def prefill(self, input_ids, position_ids):
        if self.cache_capacity is None:
            self.cache = _make_cache(self.target.config)
        else:
            from headstart.runtime.decoding.context_kv import reserved_cache
            self.cache = reserved_cache(self.target.config, self.cache_capacity)
        options = dict(logits_to_keep=1) if self.last_prefill_logit else {}
        return self.target(input_ids, position_ids=position_ids, past_key_values=self.cache,
                           use_cache=True, output_hidden_states=True, **options, **self.attention_options)

    def verify(self, block_ids, block_pos, start, key="plain", before_run=None, after_run=None):
        return self.target(block_ids, position_ids=block_pos, past_key_values=self.cache, use_cache=True, output_hidden_states=True,
                           **self.attention_options)

    def crop(self, length: int) -> None:
        _crop_to(self.cache, length)


class StaticTarget:
    """Target verify on a StaticCache, replayed as a CUDA graph for full-size blocks.

    `verify(key=...)` keeps one graph per key: "plain" is the bare forward; any other key is captured
    with `before_run()` executed before every warm-up/capture run (outside the capture) and
    `after_run()` at the end of the forward (inside it), so a caller can re-arm its hook
    for each run and joins the body stream inside the captured graph. The caller arms once itself
    before calling verify; replays and eager short cycles never call `before_run`. `after_run()`
    returns the body outputs during capture; replay passes those graph-specific outputs back
    as `after_run(captured_state)` so multiple runners can safely share one launcher.
    """

    def __init__(self, target: nn.Module, max_len: int, block_size: int, use_graph: bool = True, node_priority: bool = False):
        self.target, self.max_len, self.Bk = target, max_len, block_size
        self.use_graph = bool(use_graph and torch.cuda.is_available())
        self.node_priority = bool(node_priority)  # instantiate with per-node priorities (_NodePriorityGraph)
        self.device = target.device
        self.cache = StaticCache(config=target.config, max_cache_len=max_len)
        self.cursor = _CacheCursor(self.cache)
        self.key_pos = torch.arange(max_len, device=self.device)[None, None, None, :]  # [1,1,1,M]
        self.flash_offsets = (torch.arange(2, device=self.device, dtype=torch.int32)
                              if getattr(target, '_use_static_flash_verifier', False) else None)
        self.graphs: dict[str, dict] = {}
        self.n_graph = self.n_eager = 0

    def _mask(self, pos):  # pos [1, Q] -> bool [1, 1, Q, M], True = attend (causal, no stale rows)
        return self.key_pos <= pos[0][None, None, :, None]

    def _forward(self, ids, pos):
        return self.target(ids, position_ids=pos, attention_mask=self._mask(pos), past_key_values=self.cache, use_cache=True, output_hidden_states=True)

    def _forward_contiguous(self, ids, pos):
        """Verify consecutive rows ending at pos[-1] in a single request."""
        if self.flash_offsets is None:
            return self._forward(ids, pos)
        width = self.key_pos.shape[-1]
        live = (pos[:, -1] + 1).to(torch.int32)
        prefix = (self.flash_offsets * ids.shape[1], self.flash_offsets * width, live)
        options = {}
        if getattr(self.target, '_static_verifier_backend', None) == 'flashinfer':
            from flashinfer import packbits
            options['flash_mask'] = packbits(self._mask(pos).flatten(), bitorder='little')
        return self.target(ids, position_ids=pos, attention_mask={'full_attention': None},
                           flash_prefix=prefix, **options, past_key_values=self.cache, use_cache=True,
                           output_hidden_states=True)

    def prefill(self, input_ids, position_ids):
        L = input_ids.shape[1]
        assert L + self.Bk <= self.max_len, f"prompt {L} + block does not fit the static cache ({self.max_len})"
        self.cursor.set(0)
        out = self._forward(input_ids, position_ids)
        self.cursor.advanced(L)
        return out

    def _capture(self, key, block_ids, block_pos, start, before_run, after_run):
        st = {"ids": block_ids.clone(), "pos": block_pos.clone()}

        def pre():  # outside the capture: cache cursor + the launcher's static-buffer staging
            self.cursor.set(start)
            if before_run is not None:
                before_run()

        def run():  # captured: the forward (+ the launcher's fork from the hook) and the join
            out = self._forward(st["ids"], st["pos"])
            if after_run is not None:
                st["join_state"] = after_run()
            return out

        st["graph"], st["out"] = _warm_and_capture(run, pre, lambda: self.cursor.advanced(self.Bk), node_priority=self.node_priority)
        if self.node_priority:
            print(f"[graphed] StaticTarget key={key!r} node priorities (priority: kernel nodes) = {st['graph'].priorities}", flush=True)
        self.graphs[key] = st
        return st

    def verify(self, block_ids, block_pos, start, key="plain", before_run=None, after_run=None):
        B = block_ids.shape[1]
        assert start + B <= self.max_len
        if self.use_graph and B == self.Bk:
            st = self.graphs.get(key)
            if st is None:
                st = self._capture(key, block_ids, block_pos, start, before_run, after_run)
                if before_run is not None:
                    before_run()  # the capture consumed the launcher's armed state; re-arm for the replay
            st["ids"].copy_(block_ids)
            st["pos"].copy_(block_pos)
            self.cursor.set(start)
            st["graph"].replay()
            if after_run is not None:
                after_run(st["join_state"])
            self.cursor.advanced(B)
            self.n_graph += 1
            return st["out"]
        self.cursor.set(start)
        out = self._forward(block_ids, block_pos)
        if after_run is not None:
            after_run()
        self.cursor.advanced(B)
        self.n_eager += 1
        return out

    def crop(self, length: int) -> None:
        self.cursor.set(length)


class DFlashDraftGraph:
    """The DFlash drafter on a StaticCache with a CUDA graph for full cycles.

    Eager DFlash feeds the drafter the context features of the positions committed in the previous
    cycle (1..block_size rows). Here the last `block_size` committed positions are always re-fed (the
    K/V rows they overwrite are recomputed from the same features, so the cache is unchanged), which
    makes every full cycle the same shape: 16 context rows + 16 block rows, keys over the whole
    static cache with the mask `key position < start + block_size` (DFlash attention is
    bidirectional inside the block and sees every committed position).
    """

    def __init__(self, model: DFlashDraftModel, target: nn.Module, max_len: int, use_graph: bool = True):
        self.model, self.target, self.max_len = model, target, max_len
        self.use_graph = bool(use_graph and torch.cuda.is_available())
        self.Bk = model.block_size
        self.device = target.device
        self.cache = StaticCache(config=model.config, max_cache_len=max_len)
        self.cursor = _CacheCursor(self.cache)
        self.key_pos = torch.arange(max_len, device=self.device)[None, None, None, :]
        self.scale = float(_draft_value(model.config, "input_embedding_scale", 1.0))
        self.ring = None  # [1, Bk, D_ctx] features of positions [start - Bk, start)
        self.first_ctx = None  # the prompt's features, used eagerly by the first cycle
        self.st = None
        self.n_graph = self.n_eager = 0

    def reset(self, prompt_feats: torch.Tensor) -> None:
        assert prompt_feats.shape[1] >= self.Bk, "prompt shorter than one block"
        self.cursor.set(0)
        self.first_ctx = prompt_feats
        self.ring = prompt_feats[:, -self.Bk :].clone()

    def push(self, feats: torch.Tensor) -> None:
        """Context features of the positions committed this cycle ([1, produced, D_ctx])."""
        self.ring = torch.cat([self.ring, feats], dim=1)[:, -self.Bk :]

    def _run(self, ctx, ids, pos, limit):
        mask = self.key_pos < limit  # [1,1,1,M], broadcast over the block's queries
        hidden = self.model(
            target_hidden=ctx,
            noise_embedding=_raw_input_embeddings(self.target, ids, self.scale),
            position_ids=pos,
            attention_mask=mask.expand(1, 1, ids.shape[1], self.max_len),
            past_key_values=self.cache,
            use_cache=True,
        )[:, 1:, :]
        return torch.argmax(self.model.compute_logits(hidden, _output_head(self.target)), dim=-1)

    def _capture(self, ids, start):
        st = {
            "ctx": self.ring.clone(),
            "ids": ids.clone(),
            "pos": torch.arange(start - self.Bk, start + self.Bk, device=self.device)[None],
            "limit": torch.tensor(start + self.Bk, device=self.device),
        }

        st["graph"], st["out"] = _warm_and_capture(
            lambda: self._run(st["ctx"], st["ids"], st["pos"], st["limit"]),
            lambda: self.cursor.set(start - self.Bk),
            lambda: self.cursor.advanced(2 * self.Bk),
        )
        self.st = st

    def draft(self, block_ids: torch.Tensor, start: int) -> torch.Tensor:
        """Greedy drafts for block_ids = [anchor, MASK...] ([1, B]) -> [1, B-1]."""
        B = block_ids.shape[1]
        assert start + B <= self.max_len
        if self.first_ctx is not None:
            ctx, self.first_ctx = self.first_ctx, None
            n = ctx.shape[1]
            self.cursor.set(start - n)
            pos = torch.arange(start - n, start + B, device=self.device)[None]
            out = self._run(ctx, block_ids, pos, start + B)
            self.cursor.advanced(n + B)
            self.n_eager += 1
            return out
        if self.use_graph and B == self.Bk:
            if self.st is None:
                self._capture(block_ids, start)
            st = self.st
            st["ctx"].copy_(self.ring)
            st["ids"].copy_(block_ids)
            st["pos"].copy_(torch.arange(start - self.Bk, start + self.Bk, device=self.device)[None])
            st["limit"].fill_(start + self.Bk)
            self.cursor.set(start - self.Bk)
            st["graph"].replay()
            self.cursor.advanced(2 * self.Bk)
            self.n_graph += 1
            return st["out"]
        self.cursor.set(start - self.Bk)
        pos = torch.arange(start - self.Bk, start + B, device=self.device)[None]
        out = self._run(self.ring, block_ids, pos, start + B)
        self.cursor.advanced(self.Bk + B)
        self.n_eager += 1
        return out
