"""Score candidate branches and route the verified outcome to the chosen proposal."""
from functools import lru_cache
from weakref import finalize
import torch
import types
import triton
import triton.language as tl
from types import MethodType
from dataclasses import dataclass
from torch import nn


DRAFT_SMS = 64


def _ok(result):
    """Unwrap a cuda.bindings driver result, raising on a CUDA error."""
    err, *rest = result if isinstance(result, tuple) else (result,)
    from cuda.bindings import driver as drv
    if err != drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver error {err}")
    return rest[0] if len(rest) == 1 else tuple(rest)


class GreenSplit:
    """A green context holding exactly DRAFT_SMS SMs of one GPU.

    `stream()` creates streams whose work runs on those SMs.
    """
    def __init__(self, device_index):
        from cuda.bindings import driver as drv

        self.device_index = device_index
        with torch.cuda.device(device_index):
            torch.cuda.init()
            dev = _ok(drv.cuDeviceGet(device_index))
            sm = _ok(drv.cuDeviceGetDevResource(dev, drv.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM))
            groups, count, rest = _ok(drv.cuDevSmResourceSplitByCount(1, sm, 0, DRAFT_SMS))
            if count != 1 or groups[0].sm.smCount != DRAFT_SMS:
                raise RuntimeError(f'GPU {device_index} cannot allocate exactly {DRAFT_SMS} draft SMs')
            self.total_sms = sm.sm.smCount
            self.body_sms = groups[0].sm.smCount
            self.rest_sms = rest.sm.smCount
            desc = _ok(drv.cuDevResourceGenerateDesc([groups[0]], 1))
            self._context = _ok(drv.cuGreenCtxCreate(desc, dev, drv.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM))

    def stream(self):
        from cuda.bindings import driver as drv
        handle = _ok(drv.cuGreenCtxStreamCreate(self._context, drv.CUstream_flags.CU_STREAM_NON_BLOCKING, 0))
        stream = torch.cuda.ExternalStream(int(handle), self.device_index)
        finalize(stream, drv.cuStreamDestroy, handle)
        return stream

    def describe(self):
        return dict(total_sms=self.total_sms, body_sms=self.body_sms, rest_sms=self.rest_sms)


@lru_cache(maxsize=None)
def _device_split(device_index):
    return GreenSplit(device_index)


def draft_context(device):
    """The GreenSplit of `device`; created once per GPU and cached."""
    index = torch.device(device).index
    return _device_split(torch.cuda.current_device() if index is None else index)


def enable_green_draft(runner, n_body=DRAFT_SMS):
    """Move the runner's drafter stream into the green context.

    Install before graph capture. Calling it again keeps the existing stream.
    """
    if n_body != DRAFT_SMS:
        raise ValueError(f'Adaptive drafting requires {DRAFT_SMS} SMs')
    if runner.graph is not None:
        raise ValueError('Configure the draft stream before CUDA graph capture')
    if getattr(runner, 'green_split', None) is None:
        runner.green_split = draft_context(runner.device)
        runner.stream = runner.green_split.stream()
        runner.green_partition_verifier = False


@triton.jit
def _select(SRC, WHICH, NEEDED, DST, N: tl.constexpr,
            ROWS: tl.constexpr, VOCAB: tl.constexpr,
            BRANCH_STRIDE: tl.constexpr, ROW_STRIDE: tl.constexpr,
            VOCAB_STRIDE: tl.constexpr, GATED: tl.constexpr,
            BLOCK: tl.constexpr):
    active = tl.load(NEEDED) if GATED else True
    if active:
        branch = tl.load(WHICH)
        offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        source = branch * BRANCH_STRIDE + (offset // VOCAB) * ROW_STRIDE + (offset % VOCAB) * VOCAB_STRIDE
        value = tl.load(SRC + source, offset < N, 0)
        tl.store(DST + offset, value, offset < N)


def select_into(drafts, which, needed, destination, *, gated=False):
    """Copy one branch without materializing a gather; optional GPU predicate.

    A false predicate leaves destination unchanged. The caller must overwrite it
    on fallback, or stop decoding, before reading it again.
    """
    if drafts.ndim != 4 or drafts.shape[0] != 1:
        raise ValueError('Expected [1, branches, rows, vocabulary]')
    if destination.shape != (1, *drafts.shape[2:]) or not destination.is_contiguous():
        raise ValueError('Expected contiguous destination matching one branch')
    if destination.dtype != drafts.dtype or destination.device != drafts.device:
        raise ValueError('Source and destination must share dtype and device')
    if which.numel() != 1 or needed.numel() != 1:
        raise ValueError('Expected scalar branch and predicate')
    rows, vocab = drafts.shape[2:]
    n = rows * vocab
    _select[(triton.cdiv(n, 1024),)](
        drafts, which, needed, destination, n, rows, vocab,
        *drafts.stride()[1:], gated, 1024)


def enable_direct_selection(runner, *, gated=False):
    if runner.graph is not None:
        raise ValueError('Enable direct selection before capture')

    def select(self, which, needed):
        select_into(self.drafts, which, needed, self.next_logits, gated=gated)

    runner._select_next = types.MethodType(select, runner)


# Single-request kernel. Compares the proposed block TOK with the verifier tokens
# POST, finds the accepted prefix, the verifier's token after it (`correction`:
# the replacement token after a rejection, the bonus token after a full accept)
# and the first stop token, and writes the committed tokens to OUTPUT. It then
# matches that token against the K rejection branches (POS, VALID, CAND) and the
# J bonus candidates (BONUS).
# PACKED is the per-cycle record read by the host. CONTROL = [next start,
# verifier's token, branch index]. FLAGS = [reuse a branch, draft sequentially].
# With WRITE_STATE, START and ANCHOR are also advanced in place.
@triton.jit
def _route(TOK, POST, START, MAXIMUM, STOPS, POS, VALID, CAND, BONUS,
           OUTPUT, PACKED, CONTROL, FLAGS, ANCHOR, B: tl.constexpr, K: tl.constexpr,
           J: tl.constexpr, NS: tl.constexpr, W: tl.constexpr, SW: tl.constexpr,
           WRITE_STATE: tl.constexpr):
    i = tl.arange(0, W)
    start = tl.load(START)
    maximum = tl.load(MAXIMUM)
    proposal = tl.load(TOK+i+1, i<B-1, -1)
    posterior = tl.load(POST+i, i<B, -2)
    accepted = tl.min(tl.where((i<B-1) & (proposal != posterior), i, B-1), 0)
    correction = tl.load(POST+accepted)
    produced = tl.minimum(accepted+1, maximum-start-1)
    stop_ids = tl.load(STOPS+tl.arange(0, SW), tl.arange(0, SW)<NS, -1)
    emitted = tl.where(i<accepted, proposal, correction)
    eos = tl.sum(((emitted[:, None] == stop_ids[None, :]) &
                  (tl.arange(0, SW)[None, :]<NS)).to(tl.int32), 1) > 0
    first = tl.min(tl.where(eos & (i<produced), i, B), 0)
    first = tl.where(first<B, first, -1)
    produced = tl.where(first>=0, first+1, produced)
    next_start = start+produced
    pos = tl.load(POS+i, i<K, 0)
    valid = tl.load(VALID+i, i<K, False)
    candidates = tl.load(CAND+i, i<K, -1)
    bonus = tl.load(BONUS+i, i<J, -1)
    matches = (i<K) & valid & (pos==accepted+1) & (candidates==correction) & (accepted<B-1)
    bmatches = (i<J) & (bonus==correction) & (accepted==B-1)
    selected = tl.min(tl.where(matches, i, K), 0)
    bselected = tl.min(tl.where(bmatches, i, J), 0)
    hit = (selected<K) | (bselected<J)
    which = tl.where(selected<K, selected, tl.where(bselected<J, bselected, 0)+K)
    need_next = (first<0) & (next_start+1<maximum)
    # Match the old full-block write followed by correction without a store race.
    tokens = tl.load(TOK+i, i<B, 0)
    tokens = tl.where(i==accepted+1, correction, tokens)
    tl.store(OUTPUT+start+i, tokens, i<B)
    if accepted+1==B:
        tl.store(OUTPUT+start+B, correction)
    tl.store(PACKED, accepted)
    tl.store(PACKED+1, produced)
    tl.store(PACKED+2, first)
    tl.store(PACKED+3, tl.where(hit, which+1, 0))
    tl.store(PACKED+4, correction)
    tl.store(PACKED+5+i, pos, i<K)
    tl.store(PACKED+5+K+i, valid.to(tl.int64), i<K)
    tl.store(PACKED+5+2*K+i, candidates, i<K)
    tl.store(PACKED+5+3*K+i, bonus, i<J)
    tl.store(PACKED+5+3*K+J, 1)
    tl.store(CONTROL, next_start)
    tl.store(CONTROL+1, correction)
    tl.store(CONTROL+2, which)
    tl.store(FLAGS, hit & need_next)
    tl.store(FLAGS+1, (~hit) & need_next)
    if WRITE_STATE:
        tl.store(START, next_start)
        tl.store(ANCHOR, correction)


def route_into(tokens, post, start, maximum, stops, prediction, bonus, output, packed, control, flags,
               *, next_anchor=None):
    b, k, j = tokens.shape[-1], prediction[0].shape[-1], bonus.shape[-1]
    ns = 0 if stops is None else stops.numel()
    _route[(1,)](tokens, post, start, maximum, start if stops is None else stops,
        *prediction[:3], bonus, output, packed, control, flags, start if next_anchor is None else next_anchor,
        b, k, j, ns, triton.next_power_of_2(max(b,k,j)), triton.next_power_of_2(max(1,ns)),
        next_anchor is not None, num_warps=4)


def enable_fused_routing(runner):
    if runner.graph is not None:
        raise ValueError('Install routing before capture')
    runner.routing_control = torch.empty(3, device=runner.device, dtype=torch.long)
    runner.routing_flags = torch.empty(2, device=runner.device, dtype=torch.bool)

    def finish(self, tokens, post, committed):
        positions = (self.start+self.ar)[None]
        self.features.index_copy_(1, self.start+self.ar, committed)
        if self.stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)
        self._commit_context(committed, positions)
        direct = getattr(self, 'route_writes_state', False)
        route_into(tokens, post, self.start, self.maximum, self.stop, self.pred,
                   self.bonus_anchors, self.out_ids, self.packed,
                   self.routing_control, self.routing_flags, next_anchor=self.anchor if direct else None)
        self.mark('r0')
        self._select_next(self.routing_control[2:3], self.routing_flags[:1])
        self.mark('r1')
        if not direct:
            self.anchor.copy_(self.routing_control[1:2])
            self.start.copy_(self.routing_control[:1])
        self.mark('f0')
        self._fallback_if_needed(self.routing_flags[1:2])
        self.mark('f1')
    runner._finish_cycle = MethodType(finish, runner)


# ============================================================================
# Rank likely first-rejection positions and choose the replacement tokens for each rejection branch
# ============================================================================


@torch.jit.script
def proposal_inputs(logits: torch.Tensor, tokens: torch.Tensor, anchor: torch.Tensor,
                    with_alt_logp: bool = False):
    """Only the three span fields read by correction workers; same confidence math."""
    lp = torch.log_softmax(logits.float(), dim=-1)
    logq = lp.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).clamp_min(-20.)
    p = lp.exp()
    top = p.topk(9, dim=-1)
    entropy = -p.mul_(lp).sum(-1)
    margin = top.values[..., 0] - top.values[..., 1]
    is_token = top.indices == tokens.unsqueeze(-1)
    drop = torch.where(is_token.any(-1), is_token.float().argmax(-1), torch.full_like(tokens, 8))
    ranks = torch.arange(8, device=logits.device)
    keep = ranks + (ranks >= drop.unsqueeze(-1)).long()
    alternatives = top.indices.gather(-1, keep)
    confidence = torch.stack([logq / 5., entropy / 5., margin], dim=-1)
    if with_alt_logp:
        confidence = torch.cat([confidence, lp.gather(-1, alternatives)], dim=-1)
    return (torch.cat([anchor.reshape(-1, 1), tokens], 1),
            torch.cat([torch.zeros_like(confidence[:, :1]), confidence], 1),
            torch.cat([torch.zeros_like(alternatives[:, :1]), alternatives], 1))


@dataclass
class ChoicePrediction:
    """Rejection-branch prediction: 1-based positions, validity, anchor tokens, and alternatives sorted by score."""
    position: torch.Tensor
    has_position: torch.Tensor
    anchors: torch.Tensor
    ranked_tokens: torch.Tensor


def predict_choices(acceptance, candidates, scores, choices):
    """Pick the most likely first-rejection position and its top `choices` replacement tokens.

    `has_position` is false when accepting the whole block is more likely than
    a rejection at that position.
    """
    if choices not in (2, 4) or candidates.shape[-1] != 8 or scores.shape != candidates.shape:
        raise ValueError('Select two or four anchors from exactly eight alternatives')
    survival = acceptance.cumprod(-1)
    previous = torch.cat([torch.ones_like(survival[:, :1]), survival[:, :-1]], -1)
    failure, position = (previous * (1-acceptance)).max(-1)
    # The stable sort keeps the drafter's order among tied scores.
    order = scores.argsort(dim=-1, descending=True, stable=True)
    ranked = candidates.gather(-1, order)
    anchors = ranked[torch.arange(position.numel(), device=position.device), position, :choices]
    return ChoicePrediction(position+1, failure > survival[:, -1], anchors, ranked)


def branch_allocation(choices, position_choices, choices_per_position=None):
    """Replacement tokens per ranked position: uniform, or (2, 1) for two positions."""
    if choices not in (2, 4) or position_choices not in (1, 2, 4):
        raise ValueError('Expected one/two/four positions and two/four anchors per position')
    counts = (choices,)*position_choices if choices_per_position is None else tuple(choices_per_position)
    if counts != (choices,)*position_choices and not (choices == 2 and position_choices == 2 and counts == (2,1)):
        raise ValueError('Only uniform allocation or P1=2, P2=1 is supported')
    return counts


def predict_multi_choices(acceptance,candidates,scores,choices,position_choices,choices_per_position=None):
    """Rank the `position_choices` most likely first-rejection positions and take replacement tokens at each.

    Returns one position, validity flag and anchor per branch. All branches are
    invalid when accepting the whole block is more likely than any single
    rejection. Padded positions keep the shape constant for short final blocks
    and are never valid.
    """
    counts = branch_allocation(choices, position_choices, choices_per_position)
    if position_choices==1:
        return predict_choices(acceptance,candidates,scores,choices)
    survival=acceptance.cumprod(-1)
    previous=torch.cat([torch.ones_like(survival[:,:1]),survival[:,:-1]],-1)
    failure=previous*(1-acceptance)
    # Pad so that `position_choices` entries exist even for a one-position block.
    padded=torch.cat([failure,torch.full_like(failure[:,:1].expand(-1,position_choices-1),-1.)],-1)
    selected=padded.argsort(dim=-1,descending=True,stable=True)[:,:position_choices]
    valid=(selected<failure.shape[1]) & (failure.amax(-1)>survival[:,-1])[:,None]
    # Map padded (invalid) selections to row zero. torch.where is used instead of
    # clamp_max because a traced shape bound is a CPU scalar tensor, which CUDA
    # clamp_max rejects.
    selected=torch.where(selected<failure.shape[1],selected,torch.zeros_like(selected))
    order=scores.argsort(dim=-1,descending=True,stable=True)
    ranked=candidates.gather(-1,order)
    batch=torch.arange(candidates.shape[0],device=candidates.device)[:,None]
    at_positions = ranked[batch,selected]
    anchors = torch.cat([at_positions[:,i,:count] for i,count in enumerate(counts)],dim=1)
    positions = torch.cat([(selected[:,i:i+1]+1).expand(-1,count) for i,count in enumerate(counts)],dim=1)
    branch_valid = torch.cat([valid[:,i:i+1].expand(-1,count) for i,count in enumerate(counts)],dim=1)
    return ChoicePrediction(positions,branch_valid,anchors,ranked)


def position_logits(drafter, held, alternatives, confidence, count=8, weights=None, mode='margin'):
    """Acceptance logit for each proposed token.

    'margin' mode compares the held token's probe logit with the first `count`
    alternatives in drafter order (replacement selection still uses all eight).
    It uses the drafter's `fuse_probe_rank`, or with explicit `weights` a linear
    form over [margin, logq/5, entropy/5, top-two probability gap, bias].
    'probe' mode uses only the held-token logit, optionally calibrated by
    [scale, bias].
    """
    if mode not in ('margin', 'probe'):
        raise ValueError('Position mode must be margin or probe')
    if mode == 'probe':
        if weights is None:
            return held.float()
        if weights.shape != (2,):
            raise ValueError('Probe-only calibration requires scale and bias')
        return held.float()*weights[0]+weights[1]
    if count not in (4, 8) or alternatives.shape[-1] != 8:
        raise ValueError('Position scorer requires four or eight of eight alternatives')
    scores = alternatives[..., :count]
    if weights is None:
        return drafter.fuse_probe_rank(held, scores, confidence)
    if weights.shape != (5,):
        raise ValueError('Expected five position calibration weights')
    margin = held.float()-scores.float().amax(-1)
    return weights[0]*margin+confidence.float()@weights[1:4]+weights[4]


def branch_context(old, old_mask, old_positions, fresh, current_positions, anchor_position, window):
    """Join committed and fresh context for one branch anchored at `anchor_position`.

    Rows at or after the anchor, or outside the context window that ends at the
    anchor, are masked and their features zeroed, so values from a rejected
    suffix (including NaNs) cannot enter the K/V projections.
    """
    context = torch.cat([old, fresh], dim=1)
    positions = torch.cat([old_positions, current_positions], dim=1)
    valid = torch.cat([old_mask, torch.ones_like(current_positions, dtype=torch.bool)], dim=1)
    valid = valid & (positions < anchor_position[:, None]) & (positions >= anchor_position[:, None]-window)
    context = torch.where(valid[..., None], context, torch.zeros_like(context))
    return context, valid, positions


def multi_branch_context(old,old_mask,old_positions,fresh,current_positions,anchor_positions,window):
    """Several branches at once: one shared context tensor and a visibility mask per branch."""
    positions=torch.cat([old_positions,current_positions],1)
    context=torch.cat([old,fresh],1)
    valid=torch.cat([old_mask,torch.ones_like(current_positions,dtype=torch.bool)],1)
    masks=(valid[:,None,:] & (positions[:,None,:]<anchor_positions[:,:,None])
           & (positions[:,None,:]>=anchor_positions[:,:,None]-window))
    context=torch.where(masks.any(1)[...,None],context,0.)
    return context,masks,positions


# ============================================================================
# Tensor programs for scoring and drafting candidate branches
# ============================================================================


class ProbeProgram(nn.Module):
    """Routing probe: scores each proposed token and its eight alternatives on the probe-layer tap and predicts the rejection branches."""
    def __init__(self, model, choices, position_alternatives=8, position_mode='margin', weights=None,
                 block_size=8,position_choices=1,choices_per_position=None):
        super().__init__()
        self.model, self.choices = model, choices
        self.choices_per_position = choices_per_position
        self.position_alternatives, self.position_mode = position_alternatives, position_mode
        self.block_size,self.position_choices=block_size,position_choices
        self.register_buffer('position_weights', weights)
        # Registered as a buffer so tracing does not embed the embedding table as a constant.
        self.register_buffer('target_embedding', model.base._embed_weight)
        self.target_head = model.base._lm_head
        self.taps = sorted(set(model.early_layers) | {model.base.config.probe_layer})

    def forward(self, tokens, alternatives, confidence, *hidden):
        d = self.model.base
        features = dict(zip(self.taps, hidden))
        h = features[d.config.probe_layer][:, :-1]
        # One probe call scores the held token and its eight alternatives.
        combined = d.probe(h, torch.cat([tokens[:, 1:, None], alternatives[:, 1:]], -1)).float()
        held, scores = combined[..., 0], combined[..., 1:]
        conf = confidence[:, 1:]
        acceptance = position_logits(d, held, scores, conf, self.position_alternatives,
                                     self.position_weights, self.position_mode).sigmoid()
        pred = predict_multi_choices(acceptance,alternatives[:,1:],scores,self.choices,self.position_choices,self.choices_per_position)
        return (pred.position, pred.has_position, pred.anchors, pred.ranked_tokens,
                torch.cat([held[..., None], scores, conf], -1))


class DraftProgram(nn.Module):
    """Draft one block per branch from its anchor, using the committed context plus the current block's early-tap features."""
    def __init__(self, model, block_size, position_choices):
        super().__init__()
        self.model = model
        self.block_size, self.position_choices = block_size, position_choices
        self.register_buffer('target_embedding', model.base._embed_weight)
        self.target_head = model.base._lm_head
        self.taps = sorted(set(model.early_layers) | {model.base.config.probe_layer})

    def forward(self, context, mask, positions, start, position, anchors, *hidden):
        d = self.model.base
        features = dict(zip(self.taps, hidden))
        anchor_position = (start if self.position_choices==1 else start[:,None]) + position
        fresh = self.model.early_context(features)
        current = start + torch.arange(hidden[0].shape[1], device=context.device)[None]
        context_fn=branch_context if self.position_choices==1 else multi_branch_context
        ctx = context_fn(context, mask, positions, fresh, current,
                             anchor_position, d.config.context_window)
        # Only for a drafter that defines `suffix_inputs` (extra input embeddings
        # for the block). Neither drafter in headstart/models does.
        if getattr(self.model, 'uses_verifier_suffix', False):
            inputs=self.model.suffix_inputs(anchors,position,features[d.config.probe_layer])
            return self.model.draft_choices(anchors,anchor_position,*ctx,block_size=self.block_size,
                                           input_embeddings=inputs)
        if getattr(self.model, 'uses_rejected_suffix', False):
            tokens, confidence = hidden[len(self.taps):]
            inputs = self.model.suffix_inputs(anchors, position, tokens, (confidence[...,0]*5).exp())
            return self.model.draft_choices(anchors,anchor_position,*ctx,block_size=self.block_size,
                                           input_embeddings=inputs)
        return self.model.draft_choices(anchors,anchor_position,*ctx,block_size=self.block_size)


class ChoiceProgram(nn.Module):
    """A probe program paired with a draft program; `forward` runs them in sequence."""
    def __init__(self, model, choices, position_alternatives=8, position_mode='margin', weights=None,
                 block_size=8, position_choices=1, choices_per_position=None):
        super().__init__()
        self.probe = ProbeProgram(model, choices, position_alternatives, position_mode, weights,
                                  block_size, position_choices, choices_per_position)
        self.draft = DraftProgram(model, block_size, position_choices)
        self.taps = self.probe.taps
        self.uses_rejected_suffix = getattr(model, 'uses_rejected_suffix', False)

    def forward(self, tokens, alternatives, confidence, context, mask, positions, start, *hidden):
        pred = self.probe(tokens, alternatives, confidence, *hidden)
        extra = (tokens, confidence) if self.uses_rejected_suffix else ()
        logits = self.draft(context, mask, positions, start, pred[0], pred[2], *hidden, *extra)
        return (*pred[:4], logits, pred[4])


# ============================================================================
# Choose the rejection branches jointly over rejection position and replacement token, and the bonus candidates
# ============================================================================
# Every position that could be the first rejection has eight alternative tokens
# from the drafter. A (position, token) pair is ranked by
# P(first rejection at the position) * softmax(probe token scores at the position),
# and the top `budget` pairs become rejection branches. This is a routing heuristic,
# not a calibrated probability over the vocabulary, and it never sees the
# verifier's final answer. Bonus candidates are alternatives for the single
# bonus position, not consecutive tokens.


def parallel_scores(base, hidden, held, scores, fields):
    """Acceptance probability per position and token scores per alternative.

    `fields[..., :3]` are the drafter confidence features. A drafter with a
    `probability_head` refines both outputs using the remaining fields.
    """
    confidence = fields[..., :3]
    head = getattr(base, 'probability_head', None)
    count = head.margin_count if head is not None else 8
    accept = position_logits(base, held, scores, confidence, count=count)
    if head is not None:
        accept, scores = head(hidden, accept, scores, fields[..., 3:])
    return accept.sigmoid(), scores, confidence


def parallel_prediction(acceptance, candidates, scores, budget):
    """Select the top `budget` (position, token) rejection branches by first-rejection mass.

    Returns the branch positions (1-based within the block), a validity mask, the
    branch anchor tokens, and each position's alternatives sorted by score.
    """
    survival = acceptance.cumprod(-1)
    previous = torch.cat([torch.ones_like(survival[:, :1]), survival[:, :-1]], -1)
    mass = (previous * (1 - acceptance))[..., None] * scores.float().softmax(-1)
    # Pad with -1 so `budget` entries can always be selected, even from a short
    # block; padded selections are marked invalid.
    flat = mass.flatten(1)
    padded = torch.cat([flat, flat.new_full((flat.shape[0], budget), -1.)], 1)
    selected = padded.argsort(dim=-1, descending=True, stable=True)[:, :budget]
    valid = selected < flat.shape[1]
    safe = torch.where(valid, selected, torch.zeros_like(selected))
    position = safe // candidates.shape[-1] + 1
    anchors = candidates.flatten(1).gather(1, safe)
    ranked = candidates.gather(-1, scores.argsort(dim=-1, descending=True, stable=True))
    return position, valid, anchors, ranked


# Already-submitted two-H200 jobs import this name from their saved grid driver.
adaptive_prediction = parallel_prediction


class ParallelProbe(ProbeProgram):
    """Routing probe: scores each proposed token and its alternatives on the probe-layer tap, returns `budget` rejection branches."""
    def __init__(self, model, budget, block_size):
        super().__init__(model, 2, block_size=block_size, position_choices=2)
        self.budget = budget

    def forward(self, tokens, alternatives, confidence, *hidden):
        d = self.model.base
        h = hidden[self.taps.index(d.config.probe_layer)][:, :-1]
        combined = d.probe(h, torch.cat([tokens[:, 1:, None], alternatives[:, 1:]], -1)).float()
        held, scores = combined[..., 0], combined[..., 1:]
        conf = confidence[:, 1:]
        acceptance, scores, conf = parallel_scores(d, h, held, scores, conf)
        prediction = parallel_prediction(acceptance, alternatives[:, 1:], scores, self.budget)
        return (*prediction,
                torch.cat([held[..., None], scores, conf], -1))


class RankedBonus(nn.Module):
    """Top-`count` tokens from a verifier hidden state, read through the verifier's final norm and output head."""
    def __init__(self, target, count):
        super().__init__()
        self.norm, self.head, self.count = target.model.norm, target.get_output_embeddings(), count

    def forward(self, hidden):
        return self.head(self.norm(hidden)).float().topk(self.count, dim=-1).indices


def parallel_program(model, budget, block_size):
    """Build the probe and branch-drafting programs for `budget` rejection branches."""
    program = ChoiceProgram(model, 2, block_size=block_size, position_choices=2, choices_per_position=(2, 2))
    program.probe = ParallelProbe(model, budget, block_size)
    return program.eval()
