"""Schedule candidate preparation and capture the verifier prefix up to the probe."""
from types import MethodType, SimpleNamespace
import torch
import triton
import triton.language as tl
import gc
import hashlib
import json
from pathlib import Path


@triton.jit
def _distribution_parts(LOGITS, MAX, MASS, WEIGHTED, V: tl.constexpr,
                        ROW_STRIDE: tl.constexpr, CHUNKS: tl.constexpr, TILE: tl.constexpr):
    row, chunk = tl.program_id(0), tl.program_id(1)
    col = chunk * TILE + tl.arange(0, TILE)
    value = tl.load(LOGITS + row*ROW_STRIDE + col, col < V, -float('inf')).to(tl.float32)
    maximum = tl.max(value, 0)
    valid = (col < V) & (value > -float('inf'))
    shifted = tl.where(valid, value-maximum, 0.)
    weight = tl.where(valid, tl.exp(shifted), 0.)
    index = row*CHUNKS + chunk
    tl.store(MAX+index, maximum)
    tl.store(MASS+index, tl.sum(weight, 0))
    tl.store(WEIGHTED+index, tl.sum(weight*shifted, 0))


@triton.jit
def _proposal(LOGITS, MAX, MASS, WEIGHTED, TOP, PROPOSED, ANCHOR, TOKENS, CONF, ALT,
              V: tl.constexpr, ROW_STRIDE: tl.constexpr, CHUNKS: tl.constexpr,
              REDUCE: tl.constexpr):
    row = tl.program_id(0)
    chunks = tl.arange(0, REDUCE)
    maxima = tl.load(MAX + row*CHUNKS + chunks, chunks < CHUNKS, -float('inf'))
    mass = tl.load(MASS + row*CHUNKS + chunks, chunks < CHUNKS, 0.)
    weighted = tl.load(WEIGHTED + row*CHUNKS + chunks, chunks < CHUNKS, 0.)
    maximum = tl.max(maxima, 0)
    valid = (chunks < CHUNKS) & (mass > 0)
    offset = tl.where(valid, maxima-maximum, 0.)
    factor = tl.where(valid, tl.exp(offset), 0.)
    total = tl.sum(mass*factor, 0)
    log_total = tl.log(total)
    entropy = log_total - tl.sum((weighted + mass*offset)*factor, 0)/total

    lanes = tl.arange(0, 16)
    proposed = tl.load(PROPOSED+row)
    ids = tl.load(TOP+row*9+lanes, lanes < 9, -1)
    duplicate = tl.min(tl.where((lanes < 9) & (ids == proposed), lanes, 8), 0)
    rank = lanes + (lanes >= duplicate).to(tl.int32)
    alternatives = tl.load(TOP+row*9+rank, lanes < 8, 0)
    proposed_logp = tl.load(LOGITS+row*ROW_STRIDE+proposed).to(tl.float32)-maximum-log_total
    top0 = tl.load(TOP+row*9)
    top1 = tl.load(TOP+row*9+1)
    p0 = tl.exp(tl.load(LOGITS+row*ROW_STRIDE+top0).to(tl.float32)-maximum-log_total)
    p1 = tl.exp(tl.load(LOGITS+row*ROW_STRIDE+top1).to(tl.float32)-maximum-log_total)
    alternatives_logp = tl.load(LOGITS+row*ROW_STRIDE+alternatives, lanes < 8, 0).to(tl.float32)-maximum-log_total
    fields = CONF+(row+1)*11
    tl.store(fields, tl.maximum(proposed_logp, -20.) / 5.)
    tl.store(fields+1, entropy / 5.)
    tl.store(fields+2, p0-p1)
    tl.store(fields+3+lanes, alternatives_logp, lanes < 8)
    tl.store(ALT+(row+1)*8+lanes, alternatives, lanes < 8)
    tl.store(TOKENS+row+1, proposed)
    if row == 0:
        tl.store(TOKENS, tl.load(ANCHOR))
        tl.store(CONF+lanes, 0., lanes < 11)
        tl.store(ALT+lanes, 0, lanes < 8)


def install_compact(runner):
    def prepare(self, proposed=None):
        proposed = self._proposal_tokens() if proposed is None else proposed
        logits = self.next_logits
        assert logits.shape[0] == 1 and logits.stride(-1) == 1
        rows, vocab = logits.shape[1:]
        tile = 2048
        chunks = triton.cdiv(vocab, tile)
        maxima, mass, weighted = (logits.new_empty((rows,chunks), dtype=torch.float32) for _ in range(3))
        _distribution_parts[(rows,chunks)](logits, maxima, mass, weighted, vocab,
                                          logits.stride(1), chunks, tile, enable_fp_fusion=False)
        top = logits.topk(9, dim=-1).indices
        tokens = proposed.new_empty((1, rows+1))
        alternatives = proposed.new_empty((1, rows+1, 8))
        confidence = logits.new_empty((1, rows+1, 11), dtype=torch.float32)
        _proposal[(rows,)](logits, maxima, mass, weighted, top, proposed.contiguous(), self.anchor,
                           tokens, confidence, alternatives, vocab, logits.stride(1), chunks,
                           triton.next_power_of_2(chunks), enable_fp_fusion=False)
        self.span = SimpleNamespace(tokens=tokens, conf=confidence, alt_ids=alternatives)
        return tokens

    runner._prepare_span = MethodType(prepare,runner)


def schedule_preparation(runner, layer=2):
    from headstart.runtime.decoding.parallel_cycle import AdaptiveFusedCycle

    if runner.graph is not None or not runner.early_candidate_preparation:
        raise ValueError('Delay requires an uncaptured adaptive runner with early preparation')

    def tokens(self):
        self._deferred_proposal = self._proposal_tokens()
        return torch.cat([self.anchor[:, None], self._deferred_proposal], dim=1)

    def prepare():
        runner._conditional(runner.context_pending, runner._refresh_context)
        runner.mark('prep0')
        runner._prepare_span(runner._deferred_proposal)
        runner.program.probe.prepare(runner.span.tokens, runner.span.alt_ids)
        runner.mark('prep1')

    def launch(module, args, output):
        if not runner.armed:
            return
        if runner.stream is None:
            prepare()
        else:
            verifier = torch.cuda.current_stream(runner.device)
            runner.stream.wait_stream(verifier)
            with torch.cuda.stream(runner.stream):
                prepare()

    runner._cycle = MethodType(AdaptiveFusedCycle._cycle, runner)
    runner._prepare_candidates = MethodType(tokens, runner)
    runner.handles.append(runner.target.model.layers[layer-1].register_forward_hook(launch))


class SplitGraph:
    def __init__(self, prefix, suffix):
        self.prefix, self.suffix = prefix, suffix

    def replay(self):
        self.prefix.replay()
        self.suffix.replay()


def capture(fn, install_cut):
    import torch
    prefix, suffix = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    stream = torch.cuda.current_stream()
    if stream == torch.cuda.default_stream():
        stream = torch.cuda.Stream()
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    state = dict(cuts=0, active=None)

    def cut():
        assert state['active'] is prefix and state['cuts'] == 0
        prefix.capture_end()
        state['active'] = None
        suffix.capture_begin(pool=prefix.pool())
        state['active'] = suffix
        state['cuts'] += 1

    remove = install_cut(cut)
    try:
        with torch.cuda.stream(stream):
            prefix.capture_begin()
            state['active'] = prefix
            try:
                output = fn()
                assert state['cuts'] == 1 and state['active'] is suffix
            finally:
                if state['active'] is not None:
                    state['active'].capture_end()
                    state['active'] = None
    finally:
        remove()
    return SplitGraph(prefix, suffix), output


def gpu_gate(runner):
    """Test cross-graph tensors, shared pool, green join and conditional branch."""
    import torch
    x = torch.zeros(16, dtype=torch.int64, device=runner.device)
    out = torch.zeros_like(x)
    side = torch.zeros_like(x)
    pred = torch.ones((), dtype=torch.bool, device=runner.device)
    cut = lambda: None
    def fn():
        intermediate = x * 3 + 1
        cut()
        main = torch.cuda.current_stream()
        runner.stream.wait_stream(main)
        with torch.cuda.stream(runner.stream):
            side.copy_(intermediate + 4)
        main.wait_stream(runner.stream)
        out.copy_(side * 2)
        runner._conditional(pred, lambda: out.add_(7))
    def install_cut(callback):
        nonlocal cut
        cut = callback
        def remove():
            nonlocal cut
            cut = lambda: None
        return remove
    fn()
    torch.cuda.synchronize()
    graph, _ = capture(fn, install_cut)
    rows = []
    for value in (0, 1, 19):
        for branch in (False, True):
            x.fill_(value)
            pred.fill_(branch)
            graph.replay()
            expected = (value * 3 + 5) * 2 + (7 if branch else 0)
            assert torch.equal(out, torch.full_like(out, expected))
            rows.append(dict(input=value, conditional=branch, expected=expected, passed=True))
    return rows


def install(runner, boundary, destination):
    import headstart.runtime.decoding.fused as fused
    assert runner.graph is None and runner.use_graph and not hasattr(runner, 'window_graphs')
    assert not runner.events and not runner.profile_components and not runner.node_priority
    assert runner.stream is not None and runner.green_split.body_sms == 64
    assert boundary == runner.model.base.config.probe_layer - 1
    assert runner._cycle.__func__.__module__ == 'headstart.runtime.decoding.parallel_cycle'
    # There must be no green-stream launch before the split. The current H28
    # preparation hook is after our prepended split hook on that same layer.
    launch_layers = [i+1 for i,layer in enumerate(runner.target.model.layers)
        for hook in layer._forward_hooks.values() if hook.__module__ == __name__]
    assert launch_layers == [boundary]
    checks = gpu_gate(runner)
    original = fused._warm_and_capture
    evidence = dict(installed=True, boundary=boundary, gpu_checks=checks,
        verifier_changed=False, draft_sms=64, replay_launches=2,
        captured_graphs=0, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path = Path(destination)
    path.write_text(json.dumps(evidence, indent=2)+'\n')
    def split_capture(fn, pre=None, post=None, n_warmup=2, node_priority=False):
        if getattr(fn, '__self__', None) is not runner:
            return original(fn, pre, post, n_warmup, node_priority)
        assert not node_priority
        for _ in range(n_warmup):
            if pre is not None: pre()
            fn()
            if post is not None: post()
        if pre is not None: pre()
        def install_cut(cut):
            def at_boundary(module, inputs, output):
                assert runner.armed
                cut()
            handle = runner.target.model.layers[boundary-1].register_forward_hook(at_boundary, prepend=True)
            return handle.remove
        graph, output = capture(fn, install_cut)
        evidence['captured_graphs'] += 2
        path.write_text(json.dumps(evidence, indent=2)+'\n')
        return graph, output
    fused._warm_and_capture = split_capture
    return evidence
