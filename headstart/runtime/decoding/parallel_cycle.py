"""Capture the verifier and packed parallel drafting cycle for DFlash and DSpark."""
import time
from types import SimpleNamespace
import torch
from headstart.runtime.branch_selection import RankedBonus, parallel_program, proposal_inputs
from headstart.runtime.decoding.fused import _FusedCycle, _stop_index, CompleteFusedDFlash, sync
from headstart.runtime.decoding.graphed import StaticTarget
from headstart.runtime.decoding.context_kv import confirmed_context


def initial_draft(model, anchor, start, block_size, context, positions):
    """First proposal over the exact prompt length, outside graph capture."""
    if hasattr(model, 'draft_prompt'):
        return model.draft_prompt(anchor, start, block_size, context, positions)
    mask = None if getattr(model, 'unmasked_prompt_attention', False) else torch.ones_like(positions, dtype=torch.bool)
    return model.draft(anchor, start, block_size, context, mask, positions)


class NativePrefillStaticTarget(StaticTarget):
    """Native unpadded prefill, then copy exact KV rows into graph storage.

    Padded static prefill changes the attention reduction geometry relative to
    native DFlash. Prefill is outside graph capture, so there is no reason to
    introduce that numerical difference or pay attention over unused capacity.
    The copy and cache initialization remain inside measured request time.
    """
    def prefill(self, input_ids, position_ids):
        from dflash.model import _make_cache
        dynamic = _make_cache(self.target.config)
        from headstart.runtime.decoding.graphed import dynamic_attention_options
        options = dynamic_attention_options(self.target) if self.flash_offsets is not None else {}
        out = self.target(input_ids, position_ids=position_ids, past_key_values=dynamic, **options,
                          use_cache=True, output_hidden_states=True, logits_to_keep=1)
        length = input_ids.shape[1]
        for saved, fresh in zip(self.cache.layers, dynamic.layers):
            if not saved.is_initialized:
                saved.lazy_initialization(fresh.keys, fresh.values)
            saved.keys[..., :length, :].copy_(fresh.keys)
            saved.values[..., :length, :].copy_(fresh.values)
        self.cursor._bind()
        self.cursor._shared.fill_(length)
        self.cursor.value = length
        out.past_key_values = self.cache
        return out


class AdaptiveFusedCycle(_FusedCycle):
    is_student = True

    def __init__(self, model, target, max_len, budget, block_size=8, *, use_graph=True,
                 conditional_fallback=True, cache_context=True, bonus_count=None,
                 profile_components=False, early_candidate_preparation=None):
        _FusedCycle.__init__(self, block_size, target.device, use_graph, False)
        if not 1 <= budget <= 12 or block_size not in (8, 16):
            raise ValueError('Expected 1..12 correction branches at block size 8 or 16')
        self.model, self.target, self.max_len = model, target, max_len
        if getattr(model, 'kv_precision', 'bf16') == 'int8':
            raise ValueError('INT8 storage uses the eager encoded-cache reference; CUDA INT8 attention is not implemented')
        self.budget, self.bonus = budget, True
        self.bonus_count = budget if bonus_count is None else bonus_count
        if not 1 <= self.bonus_count <= 12:
            raise ValueError('Expected 1..12 bonus branches')
        self.bonus_flag = torch.zeros(1, device=target.device, dtype=torch.bool)
        self.conditional_fallback, self._fallback_warmed = conditional_fallback, False
        if self.use_graph and conditional_fallback and not hasattr(torch.cuda.CUDAGraph, 'begin_capture_to_if_node'):
            raise RuntimeError('CUDA conditional graph support is required')
        self.runner = NativePrefillStaticTarget(target, max_len+2*block_size, block_size, use_graph=False)
        d, device = model.base, self.device
        self.features = torch.zeros(1, max_len+2*block_size, getattr(model, 'context_width', d.config.hidden_size), device=device, dtype=d.fc.weight.dtype)
        self.positions = torch.arange(max_len+2*block_size, device=device)[None]
        self.out_ids = torch.full((1, max_len+2*block_size), d.config.mask_token_id, device=device, dtype=torch.long)
        self.anchor = torch.zeros(1, device=device, dtype=torch.long)
        self.next_logits = torch.zeros(1, block_size-1, d.config.vocab_size, device=device, dtype=d.fc.weight.dtype)
        # Argmax is consumed on another stream. Persistent storage prevents
        # the main-stream allocator from recycling its temporary too early.
        self.proposal_tokens = torch.empty(1, block_size-1, device=device, dtype=torch.long)
        self.maximum = torch.zeros(1, device=device, dtype=torch.long)
        self.packed = torch.zeros(6+3*budget+self.bonus_count, device=device, dtype=torch.long)
        self.program = parallel_program(model, budget, block_size)
        self.cache_context = cache_context
        self.context_kv = None
        if cache_context:
            from headstart.runtime.decoding.context_kv import CachedDraftProgram
            from headstart.runtime.decoding.context_kv import context_projector
            self.projector = context_projector(model).eval()
            self.program.draft = CachedDraftProgram(model, block_size, 2).eval()
            shape = (1, d.config.num_key_value_heads, max_len+2*block_size, d.config.head_dim)
            self.context_kv = tuple(torch.zeros(shape, dtype=d.fc.weight.dtype, device=device)
                                    for _ in range(2*len(d.body)))
        self.readout = RankedBonus(target, self.bonus_count).eval()
        native = getattr(self, 'native_mode', False)
        self.stream = torch.cuda.Stream(device=device) if native and device.type == 'cuda' else None
        if device.type == 'cuda' and not native:
            # The two-device subclass installs its draft stream on the remote GPU.
            if model.base.fc.weight.device == device:
                from headstart.runtime.branch_selection import enable_green_draft
                enable_green_draft(self)
        if early_candidate_preparation is None:
            early_candidate_preparation = self.use_graph
        self.set_candidate_preparation('overlap' if early_candidate_preparation
                                       and not getattr(self, 'native_mode', False) else 'baseline')
        self.profile_components = profile_components
        self.armed, self.hidden, self.handles = False, {}, []
        self.events = ({name: torch.cuda.Event(enable_timing=True, external=True)
                        for name in (('v0', 'v1', 'd0', 'd1', 'f0', 'f1') +
                                     (('p0', 'p1', 'b0', 'b1', 'body0', 'body1', 'r0', 'r1')
                                      if profile_components else ()))}
                       if device.type == 'cuda' else {})
        for n in self.program.taps:
            self.handles.append(target.model.layers[n-1].register_forward_hook(self._hook(n)))

    def _hook(self,n):
        def hook(module,args,value):
            if not self.armed:return
            self.hidden[n]=value[0] if isinstance(value,tuple) else value
            if n==self.model.base.config.probe_layer:
                if self.stream is None:self._parallel()
                else:
                    main=torch.cuda.current_stream(self.device)
                    self.stream.wait_stream(main)
                    with torch.cuda.stream(self.stream):self._parallel()
        return hook

    def _state(self):
        return [self.start,self.out_ids,self.features,self.anchor,self.next_logits]

    def _arm(self):
        # A warmup trajectory may consist entirely of reuse hits. Initialize the
        # padded fresh path before capture even if that branch is never taken.
        if self.use_graph and self.conditional_fallback and not self._fallback_warmed:
            self._fresh(self.anchor,self.start)
            self._fallback_warmed=True

    def _fallback_if_needed(self,needed):
        if self.use_graph and torch.cuda.is_current_stream_capturing():
            # Match PyTorch's torch.cond capture mechanism, but write directly
            # into persistent next_logits. No Dynamo tracing or merged temporary
            # logits, and no CPU predicate read occurs inside capture or replay.
            graph=torch.cuda.CUDAGraph.get_currently_capturing_graph()
            graph.begin_capture_to_if_node(needed.reshape(()))
            try:
                self.next_logits.copy_(self._fresh(self.anchor,self.start))
            finally:
                graph.end_capture_to_conditional_node()
        elif bool(needed):  # CPU reference / uncaptured CUDA warmup only
            self.next_logits.copy_(self._fresh(self.anchor,self.start))

    def close(self):
        for handle in self.handles:handle.remove()
        self.handles=[]

    def mark(self, name):
        if name in self.events:
            self.events[name].record()

    def _conditional(self, condition, body):
        if self.use_graph and torch.cuda.is_current_stream_capturing():
            graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
            graph.begin_capture_to_if_node(condition.reshape(()))
            try:
                body()
            finally:
                graph.end_capture_to_conditional_node()
        elif bool(condition):
            body()

    def _parallel(self):
        self.mark('d0')
        hidden = [self.hidden[n] for n in self.program.taps]
        self.mark('p0')
        probe = self.program.probe
        if getattr(probe, 'fused_handoff', False):
            acceptance, scores = probe.scores(self.span.conf, hidden)
        else:
            self.pred = probe(self.span.tokens, self.span.alt_ids, self.span.conf, *hidden)
        self.mark('p1')
        self.mark('b0')
        self.bonus_anchors = self.readout(self.hidden[self.model.base.config.probe_layer][:, self.Bk-1])
        self.mark('b1')
        if getattr(probe, 'fused_handoff', False):
            self.pred, positions, anchors = probe.handoff(
                acceptance, scores, self.span.alt_ids[:, 1:], self.bonus_anchors, self.Bk)
        else:
            positions = torch.cat([self.pred[0], torch.full_like(self.bonus_anchors, self.Bk)], 1)
            anchors = torch.cat([self.pred[2], self.bonus_anchors], 1)
        kv = tuple(t[:, :, :self.max_len] for t in self.context_kv) if self.context_kv is not None else ()
        self.mark('body0')
        self.drafts = self.program.draft(self.context, self.mask, self.cpos, self.start, positions, anchors, *hidden, *kv)
        self.mark('body1')
        self.mark('d1')

    def _fresh(self, anchor, start):
        cpos = self.positions[:, :self.max_len]
        mask = (cpos < start[:, None]) & (cpos >= start[:, None]-self.model.base.config.context_window)
        # The draft body already masks prefix features before K/V projection.
        pairs = (tuple((self.context_kv[2*i][:, :, :self.max_len], self.context_kv[2*i+1][:, :, :self.max_len])
                       for i in range(len(self.model.base.body))) if self.context_kv is not None else None)
        return self.model.draft(anchor, start, self.Bk, self.features[:, :self.max_len], mask, cpos, context_kv=pairs)

    def set_candidate_preparation(self, mode, *, audit=False):
        """Configure before capture; projected-key caching remains opt-in."""
        from headstart.runtime.decoding.probe_scoring import PreparedProbe
        if self.graph is not None or mode not in ('baseline', 'overlap', 'cached'):
            raise ValueError('Candidate preparation requires an uncaptured runner and a known mode')
        if getattr(self, 'native_mode', False) and mode != 'baseline':
            raise ValueError('Candidate preparation is adaptive-only')
        original = self.program.probe
        if isinstance(original, PreparedProbe):
            original = original.original
        self.program.probe = (PreparedProbe(original, cached=mode=='cached', audit=audit).eval()
                              if mode != 'baseline' else original)
        self.probe_preparation_mode = mode
        self.early_candidate_preparation = mode != 'baseline'

    def _proposal_tokens(self):
        torch.argmax(self.next_logits, dim=-1, out=self.proposal_tokens)
        return self.proposal_tokens

    def _prepare_span(self, proposed=None):
        proposed = self._proposal_tokens() if proposed is None else proposed
        tokens, conf, alternatives = proposal_inputs(
                self.next_logits, proposed, self.anchor, with_alt_logp=hasattr(self.model.base, "probability_head"))
        self.span = SimpleNamespace(tokens=tokens, conf=conf, alt_ids=alternatives)
        return tokens

    def _prepare_candidates(self):
        """Verifier tokens are ready before candidate statistics and embeddings.

        The draft stream prepares inputs while the verifier runs its early
        layers. Its existing H28 wait orders scoring after both inputs arrive;
        the existing commit join protects next_logits/anchor from overwrite.
        """
        if not self.early_candidate_preparation:
            self.mark('prep0')
            tokens = self._prepare_span()
            self.mark('prep1')
            return tokens
        proposed = self._proposal_tokens()
        tokens = torch.cat([self.anchor[:, None], proposed], 1)

        def prepare():
            self.mark('prep0')
            self._prepare_span(proposed)
            if hasattr(self.program.probe, 'prepare'):
                self.program.probe.prepare(self.span.tokens, self.span.alt_ids)
            self.mark('prep1')

        if self.stream is None:
            prepare()
        else:
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream):
                prepare()
        return tokens

    def _store_next_logits(self, logits):
        self.next_logits.copy_(logits)

    def _select_next(self, which, needed):
        self._store_next_logits(self.drafts[torch.arange(1, device=self.device), which])

    def _cycle(self):
        d, start = self.model.base, self.start
        tokens = self._prepare_candidates()
        # The copy prevents the concurrent feature-cache commit racing with the
        # side-stream prefix projection. Only this confirmed prefix is shared.
        self.context = (self.features[:, :self.max_len] if self.cache_context else
                        self.features[:, :self.max_len].clone())
        self.cpos = self.positions[:, :self.max_len]
        self.mask = (self.cpos < start[:, None]) & (self.cpos >= start[:, None]-d.config.context_window)
        pos = (start+self.ar)[None]
        self.runner.cursor._shared.copy_(start.expand_as(self.runner.cursor._shared))
        self.hidden, self.armed = {}, True
        self.mark('v0')
        out = self.runner._forward_contiguous(tokens, pos)
        self.mark('v1')
        self.armed = False
        post = out.logits.argmax(-1)
        committed = confirmed_context(self.model, out.hidden_states)
        self._finish_cycle(tokens, post, committed)

    def _finish_cycle(self, tokens, post, committed):
        """Commit and route on the drafter device, after an authoritative verdict."""
        start, B = self.start, self.Bk
        pos = (start+self.ar)[None]
        accepted = (tokens[:, 1:] == post[:, :-1]).long().cumprod(1).sum(1)
        correction = post.gather(1, accepted[:, None])
        produced = torch.minimum(accepted+1, self.maximum-start-1)
        self.out_ids.index_copy_(1, start+self.ar, tokens)
        self.out_ids.index_copy_(1, start+accepted+1, correction)
        first = _stop_index(self.out_ids, start, produced, self.ar, self.stop)
        produced = torch.where(first >= 0, first+1, produced)
        next_start = start+produced
        self.features.index_copy_(1, start+self.ar, committed)
        self._wait_for_draft_submission()
        if self.stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
        # The branch reader is finished before writing projected confirmed KV.
        # h28 substitute features remain private to the speculative pass.
        self._commit_context(committed, pos)
        match = (self.pred[0] == (accepted+1)[:, None]) & self.pred[1] & (self.pred[2] == correction) & (accepted < B-1)[:, None]
        bmatch = (self.bonus_anchors == correction) & (accepted == B-1)[:, None]
        hit, bhit = match.any(1), bmatch.any(1)
        which = torch.where(hit, match.long().argmax(1), bmatch.long().argmax(1)+self.budget)
        code = which+1
        hit = hit | bhit
        need_next = (first < 0) & (next_start+1 < self.maximum)
        self.mark('r0')
        self._select_next(which, hit & need_next)
        self.mark('r1')
        route = torch.where(hit, code, torch.zeros_like(code))
        self.anchor.copy_(correction[:, 0])
        self.packed.copy_(torch.cat([accepted, produced, first, route, correction[:, 0],
            self.pred[0][0], self.pred[1][0].long(), self.pred[2][0], self.bonus_anchors[0],
            torch.ones_like(self.bonus_flag).long()]))
        start.copy_(next_start)
        self.mark('f0')
        if self.conditional_fallback:
            self._fallback_if_needed(~hit & need_next)
        else:
            fresh = self._fresh(self.anchor, self.start)
            self.next_logits.copy_(torch.where(hit[:, None, None], self.next_logits, fresh))
        self.mark('f1')

    def _wait_for_draft_submission(self):
        """Eager workers may join here, after verdict work has been enqueued."""

    def _commit_context(self, committed, positions):
        if self.context_kv is not None:
            for buffer, value in zip(self.context_kv, self.projector(committed, positions)):
                # FP32 master norm weights can promote projected keys under
                # autocast. Match prefill's copy_ conversion at the cache boundary.
                buffer.index_copy_(2, positions[0], value.to(dtype=buffer.dtype))

    def cycle_timings(self, route):
        if not self.events:
            return {}
        e = self.events
        row = dict(verify_ms=e['v0'].elapsed_time(e['v1']),
                   speculative_draft_ms=e['d0'].elapsed_time(e['d1']),
                   fallback_draft_ms=e['f0'].elapsed_time(e['f1']) if route == 'fallback' else 0.,
                   draft_after_verify_ms=max(0., e['v1'].elapsed_time(e['d1'])))
        if self.profile_components:
            row.update(probe_ms=e['p0'].elapsed_time(e['p1']),
                       selected_readout_ms=e['r0'].elapsed_time(e['r1']))
        if self.profile_components:
            row.update(bonus_readout_ms=e['b0'].elapsed_time(e['b1']),
                       packed_body_ms=e['body0'].elapsed_time(e['body1']))
        return row

    @torch.inference_mode()
    def generate(self, input_ids, max_new, stops, audit_reference=None):
        length, B, K = input_ids.shape[1], self.Bk, self.budget
        J = self.bonus_count
        maximum = length+max_new
        if maximum > self.max_len:
            raise ValueError('Graph capacity exceeded')
        self._set_stop(stops)
        self.maximum.fill_(maximum)
        self.features.zero_()
        self.armed = False
        began = sync(self.device)
        out = self.runner.prefill(input_ids, self.positions[:, :length])
        self.runner.crop(length)
        self.out_ids[:, :length].copy_(input_ids)
        self.anchor.copy_(out.logits[:, -1].argmax(-1))
        self.out_ids[:, length].copy_(self.anchor)
        self.features[:, :length].copy_(confirmed_context(self.model, out.hidden_states))
        if self.context_kv is not None:
            for buffer, value in zip(self.context_kv, self.projector(self.features[:, :length], self.positions[:, :length])):
                buffer[:, :, :length].copy_(value)
        self.start.fill_(length)
        stopped = bool(stops and int(self.anchor) in stops)
        if max_new > 1 and not stopped:
            self._store_next_logits(initial_draft(self.model, self.anchor, self.start, B,
                                                  self.features[:, :length], self.positions[:, :length]))
        prefill = sync(self.device)-began
        start, source, cycles = length, 'initial', []
        began = sync(self.device)
        while start+1 < maximum and not stopped:
            t0 = time.perf_counter()
            self.step()
            values = self.packed.tolist()
            accepted, produced, first, code, correction = values[:5]
            stopped = first >= 0
            terminal = stopped or start+produced+1 >= maximum
            route = ('terminal' if terminal else 'fallback' if code == 0 else
                     f'choice_{code}' if code <= K else f'bonus_{code-K}')
            row = dict(start=start, block_size=B, verify_size=B, accepted_drafts=accepted, produced=produced,
                is_rejection=accepted < B-1 and produced == accepted+1,
                repair_eligible=accepted < B-1 and produced == accepted+1 and not terminal,
                bonus_eligible=accepted == B-1 and produced == B and not terminal,
                proposal_source=source, route=route, correction=correction,
                branch_positions=values[5:5+K], branch_valid=values[5+K:5+2*K],
                anchors=values[5+2*K:5+3*K], bonus_candidates=values[5+3*K:5+3*K+J],
                bonus_prepared=True, correction_prepared=True,
                speculative_body_rows=(K+J)*B, cycle_host_seconds=time.perf_counter()-t0,
                single_cuda_graph=self.use_graph, fresh_draft_executed=route == 'fallback',
                correction_budget=K, bonus_budget=J,
                uncensored=produced == accepted+1 and not stopped)
            row.update(self.cycle_timings(route))
            cycles.append(row)
            source, start = route, start+produced
        elapsed = sync(self.device)-began
        self.runner.cursor.resync()
        output = self.out_ids[:, :start+1].clone()
        return SimpleNamespace(output_ids=output, num_output_tokens=output.shape[1]-length,
            cycles=cycles, total_decode_time=elapsed, time_to_first_token=prefill,
            acceptance_lengths=[c['produced'] for c in cycles])


class TimedNativeFused(CompleteFusedDFlash):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.events = {name: torch.cuda.Event(enable_timing=True, external=True)
                       for name in ('v0', 'v1', 'f0', 'f1')}

    def _verify_part(self):
        self.events['v0'].record()
        super()._verify_part()

    def _mark_verify_end(self):
        self.events['v1'].record()
        super()._mark_verify_end()

    def _draft_part(self):
        self.events['f0'].record()
        accepted, bonus, produced, first = self._hand
        next_start = self.start+produced
        needed = (first < 0) & (next_start+1 < self.maximum)
        if self.use_graph and torch.cuda.is_current_stream_capturing():
            graph = torch.cuda.CUDAGraph.get_currently_capturing_graph()
            graph.begin_capture_to_if_node(needed.reshape(()))
            try:
                super()._draft_part()
            finally:
                graph.end_capture_to_conditional_node()
        elif bool(needed):
            super()._draft_part()
        self.start.copy_(next_start)
        self.packed.copy_(torch.cat([accepted, produced, first, torch.zeros_like(accepted), bonus[:, 0],
                                   torch.zeros(16, device=self.device, dtype=torch.long)]))
        self.events['f1'].record()

    def component_timings(self):
        e = self.events
        return dict(verify_ms=e['v0'].elapsed_time(e['v1']),
                    native_draft_ms=e['f0'].elapsed_time(e['f1']),
                    fallback_draft_ms=e['f0'].elapsed_time(e['f1']))


class PipelinedAdaptive(AdaptiveFusedCycle):
    def __init__(self, *args, **kwargs):
        if kwargs.get('cache_context', True) is False or kwargs.get('conditional_fallback', True) is False:
            raise ValueError('Pipelined context requires cached KV and conditional fallback')
        super().__init__(*args, **kwargs)
        if self.model.base.fc.weight.device != self.target.device:
            raise ValueError('Pipelined context currently supports single-device execution')
        self.pending_context = torch.zeros(1,self.Bk,getattr(self.model, 'context_width', self.model.base.config.hidden_size),
            device=self.device,dtype=self.model.base.fc.weight.dtype)
        self.pending_positions = torch.zeros(1,self.Bk,device=self.device,dtype=torch.long)
        self.context_pending = torch.zeros((),device=self.device,dtype=torch.bool)

    def _state(self):
        return [*super()._state(),self.pending_context,self.pending_positions,self.context_pending]

    def _refresh_context(self):
        super()._commit_context(self.pending_context,self.pending_positions)
        self.context_pending.fill_(False)

    def _commit_context(self, committed, positions):
        self.pending_context.copy_(committed)
        self.pending_positions.copy_(positions)
        self.context_pending.fill_(True)

    def _cycle(self):
        # During uncaptured graph warmup, read the flag on its producer stream.
        # Capture still records the conditional refresh on the draft stream.
        if self.stream is not None and (not self.use_graph or torch.cuda.is_current_stream_capturing()):
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream):
                self._conditional(self.context_pending,self._refresh_context)
        elif bool(self.context_pending):
            self._refresh_context()
        super()._cycle()

    def _fallback_if_needed(self, needed):
        def fallback():
            self._refresh_context()
            self._store_next_logits(self._fresh(self.anchor,self.start))
        self._conditional(needed,fallback)

    @torch.inference_mode()
    def generate(self,*args,**kwargs):
        self.context_pending.fill_(False)
        return super().generate(*args,**kwargs)


def enable_prepacked_early_projection(runner):
    """Fold the frozen H28 substitution weight concatenation out of capture."""
    import types
    from headstart.models.drafters.branch_context import early_context_policy, LEGACY_CONTEXT
    model=runner.model
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Prepacked projection requires a frozen inference model')
    if getattr(model, 'early_projection_is_packed', False):
        return  # This model applies the existing contiguous native fusion matrix directly.
    if early_context_policy(model.base.config) == LEGACY_CONTEXT:
        # Omit-late checkpoints already project all available taps with one early_fc.
        return
    width=model.base.config.hidden_size
    weights=[]
    for index,layer in enumerate(n+1 for n in model.base.config.target_layer_ids):
        if layer==34:
            weights.append(model.base.fc.weight[:,index*width:(index+1)*width])
        else:
            column=model.early_layers.index(layer)
            weights.append(model.early_fc.weight[:,column*width:(column+1)*width])
    runner.prepacked_early_weight=torch.cat(weights,-1).detach()
    original=runner.step
    def step(self):
        if self.graph is not None and self.use_graph:return original()
        if hasattr(model,'_inference_early_weight'):raise RuntimeError('Concurrent model capture is not supported')
        model._inference_early_weight=self.prepacked_early_weight
        try:return original()
        finally:del model._inference_early_weight
    runner.step=types.MethodType(step,runner)


class GeneralizedCycle(PipelinedAdaptive):
    def __init__(self, *args, native=False, **kwargs):
        self.native_mode = native
        super().__init__(*args, **kwargs)
        self.next_tokens = torch.zeros((1, 7), dtype=torch.long, device=self.device)
        self.static_draft_kv = False
        self.fused_proposals = False
        self.direct_selection = False

    def _state(self):
        return [*super()._state(), self.next_tokens]

    def _hook(self, n):
        return (lambda module, args, value: None) if self.native_mode else super()._hook(n)

    def _store_next_logits(self, proposal):
        self.next_tokens.copy_(proposal.tokens)
        self.next_logits.copy_(proposal.logits)

    def _proposal_tokens(self):
        # Preserve selector/Markov decisions rather than recomputing argmax.
        return self.next_tokens

    def _prepare_span(self, proposed=None):
        if self.native_mode:
            return torch.cat([self.anchor[:, None], self.next_tokens], 1)
        proposed = self.next_tokens if proposed is None else proposed
        if self.fused_proposals:
            from headstart.runtime.decoding.drafter_kernels import proposal_inputs_fused
            tokens, conf, alternatives = proposal_inputs_fused(
                self.next_logits, proposed, self.anchor, chunk_entropy=True,
                with_alt_logp=hasattr(self.model.base, "probability_head"))
        else:
            tokens, conf, alternatives = proposal_inputs(
                self.next_logits, proposed, self.anchor, with_alt_logp=hasattr(self.model.base, "probability_head"))
        self.span = SimpleNamespace(tokens=tokens, conf=conf, alt_ids=alternatives)
        return tokens

    def _select_next(self, which, needed):
        from headstart.models.drafters.generalized_drafter import Proposal
        if self.direct_selection:
            from headstart.runtime.branch_selection import select_into
            select_into(self.drafts.logits, which, needed, self.next_logits, gated=True)
            select_into(self.drafts.tokens[..., None], which, needed,
                        self.next_tokens[..., None], gated=True)
            return
        def select():
            batch = torch.arange(1, device=self.device)
            self._store_next_logits(Proposal(self.drafts.tokens[batch, which], self.drafts.logits[batch, which]))
        self._conditional(needed, select)

    def _fresh(self, anchor, start):
        if not self.static_draft_kv:
            return super()._fresh(anchor, start)
        cpos = self.positions[:, :self.max_len]
        mask = (cpos < start[:, None]) & (cpos >= start[:, None]-self.model.base.config.context_window)
        pairs = tuple((self.context_kv[2*i][:, :, :self.max_len],
                       self.context_kv[2*i+1][:, :, :self.max_len])
                      for i in range(len(self.model.base.body)))
        return self.model.draft(anchor, start, 8, self.features[:, :self.max_len], mask, cpos,
                                context_kv=pairs, attention_kv=self.context_kv)

    def _finish_cycle(self, tokens, post, committed):
        if not self.native_mode:
            return super()._finish_cycle(tokens, post, committed)
        accepted = (tokens[:, 1:] == post[:, :-1]).long().cumprod(1).sum(1)
        correction = post.gather(1, accepted[:, None])
        produced = torch.minimum(accepted+1, self.maximum-self.start-1)
        self.out_ids.index_copy_(1, self.start+self.ar, tokens)
        self.out_ids.index_copy_(1, self.start+accepted+1, correction)
        first = _stop_index(self.out_ids, self.start, produced, self.ar, self.stop)
        produced = torch.where(first >= 0, first+1, produced)
        pos = (self.start+self.ar)[None]
        self.features.index_copy_(1, self.start+self.ar, committed)
        if self.stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
        self._commit_context(committed, pos)
        self.packed.zero_()
        self.packed[:5].copy_(torch.cat([accepted, produced, first, torch.zeros_like(accepted), correction[:, 0]]))
        self.start.add_(produced)
        self.anchor.copy_(correction[:, 0])
        self.mark('f0')
        self._fallback_if_needed((first < 0) & (self.start+1 < self.maximum))
        self.mark('f1')

    def cycle_timings(self, route):
        if not self.native_mode:
            return super().cycle_timings(route)
        if not self.events:
            return {}
        e = self.events
        return dict(verify_ms=e['v0'].elapsed_time(e['v1']),
                    fallback_draft_ms=e['f0'].elapsed_time(e['f1']))

    @torch.inference_mode()
    def generate(self, *args, **kwargs):
        result = super().generate(*args, **kwargs)
        if self.native_mode:
            for cycle in result.cycles:
                cycle.update(speculative_body_rows=0, bonus_prepared=False,
                             correction_prepared=False, correction_budget=0, bonus_budget=0)
        else:
            for cycle in result.cycles:
                cycle['speculative_body_rows'] = (self.budget+self.bonus_count)*self.model.base.body_rows
        return result
