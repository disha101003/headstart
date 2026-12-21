"""Shared CUDA cycle capture and native DFlash decoding."""

from __future__ import annotations

import time
from types import SimpleNamespace

import torch

from dflash.model import extract_context_feature, sample

from headstart.runtime.decoding.graphed import DFlashDraftGraph, StaticTarget, _warm_and_capture


def _sync_time() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def _stop_index(out_ids, start, produced, ar, stop):
    """First index i < produced with out_ids[start + 1 + i] a stop token, else -1 ([1] long)."""
    if stop is None:
        return torch.full_like(produced, -1)
    cand = out_ids[0].index_select(0, start + 1 + ar)
    hit = (cand[:, None] == stop[None]).any(1) & (ar < produced)
    return torch.where(hit.any(), hit.int().argmax(), -1).reshape(1)


class _FusedCycle:
    """Shared capture / replay / decode loop. Subclasses define _cycle() (device only) and the
    tensors to restore around the eager warm-up runs (which really execute)."""

    def __init__(self, block_size: int, device, use_graph: bool, node_priority: bool):
        self.Bk = block_size
        self.device = device
        self.use_graph = bool(use_graph and torch.cuda.is_available())
        self.node_priority = bool(node_priority)
        self.graph = None
        self.stop = None
        self.n_graph = self.n_eager = 0
        self.ev_verify = None
        self.ar = torch.arange(block_size, device=device)
        self.start = torch.zeros(1, dtype=torch.long, device=device)
        self.packed = torch.zeros(2, dtype=torch.long, device=device)

    def _state(self) -> list[torch.Tensor]:
        raise NotImplementedError

    def _arm(self) -> None:
        pass

    def _cycle(self) -> None:
        raise NotImplementedError

    def _set_stop(self, stop_token_ids):
        stop = torch.tensor(stop_token_ids, dtype=torch.long, device=self.device) if stop_token_ids else None
        if self.graph is not None:
            same = (stop is None) == (self.stop is None) and (stop is None or torch.equal(stop, self.stop))
            assert same, "a fused graph is captured for one stop-token list"
            return
        self.stop = stop

    def _mark_verify_end(self) -> None:
        if self.ev_verify is not None:
            self.ev_verify.record()

    def step(self) -> None:
        if not self.use_graph:
            self._arm()
            self._cycle()
            self.n_eager += 1
            return
        if self.graph is None:
            # One event for the runner's lifetime: every captured graph holds a record
            # node for it, so replacing it on a later capture (one graph per key
            # window) would leave earlier graphs recording into a destroyed event.
            if self.ev_verify is None:
                self.ev_verify = torch.cuda.Event(enable_timing=True, external=True)
            snap = [t.clone() for t in self._state()]

            def pre():
                for t, s in zip(self._state(), snap):
                    t.copy_(s)
                self._arm()

            if getattr(self, 'single_stream_eager_warmup', False):
                # Keep host-launched draft and verifier work on one stream until capture.
                # Each window's actual graph still forks onto the original green stream.
                draft_stream = self.stream
                assert draft_stream is not None and self.green_split.body_sms == 64
                self.stream = None
                try:
                    for _ in range(2):
                        pre()
                        self._cycle()
                    torch.cuda.synchronize(self.device)
                finally:
                    self.stream = draft_stream
                self.graph, _ = _warm_and_capture(self._cycle, pre, n_warmup=0,
                                                  node_priority=self.node_priority)
                self.single_stream_warmup_captures += 1
            else:
                self.graph, _ = _warm_and_capture(self._cycle, pre, node_priority=self.node_priority)
            for t, s in zip(self._state(), snap):  # the capture recorded but did not execute
                t.copy_(s)
            del snap
            if getattr(self, '_window_capture_only', False):
                return
        self.graph.replay()
        self.n_graph += 1

    def decode(self, L: int, max_length: int, record_events: bool):
        """Runs cycles from position L; returns (start, cycles, acceptance_lengths, decode seconds).

        T_wall is host time from the end of the previous cycle's bookkeeping to this cycle's sync
        (replay launch + GPU + the one sync); T_gpu the GPU span of the replay (events around it);
        T_verify_g / T_after_g split T_gpu at the end of the verify forward (in-graph event)."""
        Bk, cycles, lengths = self.Bk, [], []
        ev = self.use_graph
        e0 = torch.cuda.Event(enable_timing=True) if ev else None
        e1 = torch.cuda.Event(enable_timing=True) if ev else None
        start, stopped = L, False
        t_decode = _sync_time()
        t_prev = t_decode
        while start + Bk <= max_length and not stopped:
            if ev:
                e0.record()
            self.step()
            if ev:
                e1.record()
            acc, first = self.packed.tolist()  # the cycle's only host synchronization
            t_sync = time.perf_counter()
            produced = acc + 1
            if first >= 0:
                produced, stopped = first + 1, True
            if record_events:
                c = {"start": start, "verify_size": Bk, "gamma": Bk - 1, "accepted_drafts": acc, "produced": produced,
                     "is_rejection": acc < Bk - 1, "T_wall": t_sync - t_prev, "verify_graph": bool(ev)}
                if ev:
                    c["T_gpu"] = e0.elapsed_time(e1) / 1e3
                    try:
                        c["T_verify_g"] = e0.elapsed_time(self.ev_verify) / 1e3
                        c["T_after_g"] = c["T_gpu"] - c["T_verify_g"]
                    except RuntimeError:
                        c["T_verify_g"] = c["T_after_g"] = float("nan")
                cycles.append(c)
            start += produced
            lengths.append(produced)
            t_prev = time.perf_counter()
        return start, cycles, lengths, _sync_time() - t_decode


class FusedDFlash(_FusedCycle):
    """DFlash with the same structure: verify -> acceptance -> drafter in one graph, one sync."""

    def __init__(self, model, target, runner: StaticTarget, draft: DFlashDraftGraph, max_len: int,
                 use_graph: bool = True, node_priority: bool = False):
        super().__init__(model.block_size, runner.device, use_graph, node_priority)
        self.model, self.target, self.runner, self.draft = model, target, runner, draft
        Bk, dev = self.Bk, self.device
        self.max_len = max_len
        self.out_ids = torch.full((1, max_len + Bk), model.mask_token_id, dtype=torch.long, device=dev)
        self.position_ids = torch.arange(max_len + Bk, device=dev)[None]
        self.dfeat = None  # [1, max_len + Bk, n_taps * D], allocated at the first prefill
        self.ar2 = torch.arange(2 * Bk, device=dev)
        self.ids = torch.zeros(1, Bk, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, Bk, dtype=torch.long, device=dev)
        self.dids = torch.full((1, Bk), model.mask_token_id, dtype=torch.long, device=dev)
        self.dpos = torch.zeros(1, 2 * Bk, dtype=torch.long, device=dev)
        self.limit = torch.zeros((), dtype=torch.long, device=dev)
        self.ctx = None

    def _state(self):
        return [self.start, self.ids, self.out_ids, self.dfeat]

    def _verify_part(self):
        start, ar = self.start, self.ar
        self.pos.copy_((start + ar)[None])
        cur = self.runner.cursor._shared
        cur.copy_(start.expand_as(cur))
        out = self.runner._forward_contiguous(self.ids, self.pos)
        self._mark_verify_end()
        post = out.logits.argmax(-1)
        acc = (self.ids[:, 1:] == post[:, :-1]).long().cumprod(1).sum(1)
        bonus = post.gather(1, acc[:, None])
        produced = acc + 1
        self.out_ids.index_copy_(1, start + ar, self.ids)
        self.out_ids.index_copy_(1, start + produced, bonus)
        first = _stop_index(self.out_ids, start, produced, ar, self.stop)
        self.dfeat.index_copy_(1, start + ar, extract_context_feature(out.hidden_states, self.model.target_layer_ids))
        self._hand = (acc, bonus, produced, first)

    def _draft_part(self):
        """The drafter for the next block: last Bk committed features re-fed (as DFlashDraftGraph)."""
        Bk, start, ar = self.Bk, self.start, self.ar
        acc, bonus, produced, first = self._hand
        ns = start + produced
        self.ctx.copy_(self.dfeat.index_select(1, ns - Bk + ar))
        self.dids[:, :1].copy_(bonus)
        self.dpos.copy_((ns - Bk + self.ar2)[None])
        self.limit.copy_((ns + Bk)[0])
        dcur = self.draft.cursor._shared
        dcur.copy_((ns - Bk).expand_as(dcur))
        drafts = self.draft._run(self.ctx, self.dids, self.dpos, self.limit)
        self.ids[:, :1].copy_(bonus)
        self.ids[:, 1:].copy_(drafts)
        start.copy_(ns)
        self.packed.copy_(torch.cat([acc, first]))

    def _cycle(self):
        self._verify_part()
        self._draft_part()


@torch.inference_mode()
def dflash_generate_fused(fused: FusedDFlash, input_ids, max_new_tokens, stop_token_ids, record_events=True):
    """Greedy DFlash decode with one graph (one host sync) per cycle."""
    model, runner, draft = fused.model, fused.runner, fused.draft
    Bk = fused.Bk
    L = input_ids.shape[1]
    max_length = L + max_new_tokens
    assert max_length + Bk <= fused.max_len, "prompt + max_new does not fit the fused buffers"
    fused._set_stop(stop_token_ids)
    out_ids, position_ids = fused.out_ids, fused.position_ids

    t_prefill = _sync_time()
    out_ids.fill_(model.mask_token_id)
    out = runner.prefill(input_ids, position_ids[:, :L])
    out_ids[:, :L] = input_ids
    out_ids[:, L] = sample(out.logits[:, -1], 0.0)
    prompt_feats = extract_context_feature(out.hidden_states, model.target_layer_ids)
    if fused.dfeat is None:
        fused.dfeat = torch.zeros(1, fused.max_len + Bk, prompt_feats.shape[-1], dtype=prompt_feats.dtype, device=fused.device)
        fused.ctx = torch.zeros(1, Bk, prompt_feats.shape[-1], dtype=prompt_feats.dtype, device=fused.device)
    fused.dfeat[:, :L] = prompt_feats
    runner.crop(L)
    draft.reset(prompt_feats)
    block = out_ids[:, L : L + Bk].clone()
    block[:, 1:] = draft.draft(block, L)  # the first draft reads the whole prompt (eager, as DFlashDraftGraph)
    assert draft.cursor._bind()
    fused.ids.copy_(block)
    fused.start.fill_(L)
    time_to_first_token = _sync_time() - t_prefill

    start, cycles, lengths, decode_s = fused.decode(L, max_length, record_events)
    runner.cursor.resync()
    draft.cursor.resync()
    output_ids = out_ids[:, : min(start + 1, max_length)].clone()
    n_out = output_ids.shape[1] - L
    return SimpleNamespace(output_ids=output_ids, num_input_tokens=L, num_output_tokens=n_out,
                           time_to_first_token=time_to_first_token, total_decode_time=decode_s,
                           time_per_output_token=decode_s / n_out if n_out else float("inf"),
                           acceptance_lengths=lengths, cycles=cycles)


def sync(device):
    if device.type=='cuda':torch.cuda.synchronize(device)
    return time.perf_counter()


def _decode_native_complete(fused, length, maximum, record_events=True):
    """Verify full terminal blocks while committing only cap/EOS-permitted tokens."""
    cycles, lengths = [], []
    start, source, block = length, 'initial', fused.Bk
    stopped = bool(fused.stop is not None and torch.isin(fused.out_ids[:, length], fused.stop).any())
    began = sync(fused.device)
    while start + 1 < maximum and not stopped:
        t0 = time.perf_counter()
        fused.step()
        accepted, produced, first, _, correction = fused.packed.tolist()[:5]
        stopped = first >= 0
        terminal = stopped or start + produced + 1 >= maximum
        route = 'terminal' if terminal else 'fallback'
        row = dict(start=start, verify_size=block, accepted_drafts=accepted, produced=produced,
            is_rejection=accepted < block-1 and produced == accepted+1,
            repair_eligible=accepted < block-1 and produced == accepted+1 and not terminal,
            bonus_eligible=accepted == block-1 and produced == block and not terminal,
            proposal_source=source, route=route, correction=correction,
            cycle_host_seconds=time.perf_counter()-t0, single_cuda_graph=fused.use_graph,
            speculative_body_rows=0)
        if hasattr(fused, 'component_timings'):
            row.update(fused.component_timings())
        cycles.append(row)
        lengths.append(produced)
        source, start = route, start + produced
    return start, cycles, lengths, sync(fused.device)-began


class CompleteFusedDFlash(FusedDFlash):
    """Existing cached DFlash whole-cycle graph, with exact cap/EOS handling."""
    is_student=False
    bonus=False

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.maximum=torch.zeros(1,device=self.device,dtype=torch.long)
        self.packed=torch.zeros(21,device=self.device,dtype=torch.long)

    def _verify_part(self):
        super()._verify_part()
        accepted,bonus,produced,first=self._hand
        produced=torch.minimum(produced,self.maximum-self.start-1)
        first=torch.where((first>=0)&(first<produced),first,torch.full_like(first,-1))
        produced=torch.where(first>=0,first+1,produced)
        self._hand=accepted,bonus,produced,first

    def _draft_part(self):
        # Parent writes two fields; temporarily provide its expected output view.
        packed=self.packed;self.packed=packed[:2]
        super()._draft_part()
        self.packed=packed
        accepted,bonus,produced,first=self._hand
        self.packed.copy_(torch.cat([accepted,produced,first,torch.zeros_like(accepted),bonus[:,0],
            torch.zeros(16,device=self.device,dtype=torch.long)]))

    def decode(self,length,maximum,record_events=True):
        self.maximum.fill_(maximum)
        return _decode_native_complete(self,length,maximum,record_events)


class AutoregressiveCycle(_FusedCycle):
    """Autoregressive decoding, one token per cycle, with native prefill and a static verifier cache."""
    def __init__(self, target, capacity, temperature=0.0):
        from headstart.runtime.decoding.parallel_cycle import NativePrefillStaticTarget
        super().__init__(1, target.device, True, False)
        self.temperature = float(temperature)
        self.target = target
        self.runner = NativePrefillStaticTarget(target, capacity, 1, use_graph=False)
        self.ids = torch.zeros(1, 1, dtype=torch.long, device=target.device)
        self.out_ids = torch.zeros(1, capacity, dtype=torch.long, device=target.device)

    def _state(self):
        return [self.ids, self.start, self.out_ids]

    def _sample(self, logits):
        if self.temperature > 0:
            from headstart.runtime.sequential_decoding import categorical, probabilities
            return categorical(probabilities(logits, self.temperature))
        return logits.argmax(-1)

    def _cycle(self):
        self.runner.cursor._shared.copy_(self.start.expand_as(self.runner.cursor._shared))
        out = self.runner._forward_contiguous(self.ids, self.start[None])
        self.ids.copy_(self._sample(out.logits))
        self.start.add_(1)
        self.out_ids.index_copy_(1, self.start, self.ids)

    @torch.inference_mode()
    def generate_prepared(self, input_ids, max_new, stops):
        length = input_ids.shape[1]
        self.out_ids[:, :length].copy_(input_ids)
        out = self.runner.prefill(input_ids, torch.arange(length, device=self.device)[None])
        self.ids.copy_(self._sample(out.logits[:, -1:]))
        self.start.fill_(length)
        self.out_ids[:, length:length+1].copy_(self.ids)
        position = length
        while position+1 < length+max_new and int(self.ids[0, 0]) not in stops:
            self.step()
            position += 1
        self.runner.cursor.resync()
        return SimpleNamespace(output_ids=self.out_ids[:, :position+1].clone(), cycles=[])

    def prepare(self, prompt_index):
        pass
