"""Configure early verifier features and the drafter layers that wait for later context."""
import torch
from contextlib import nullcontext
from pathlib import Path
from types import MethodType
from headstart.checkpoint_io import verify_checksum
import inspect
import os
from torch.nn import functional as F
from headstart.eval.campaign import ENGINE_DIR, MODEL_PRESETS, calibration_id, context_fit, read


def install_delayed_layers(run,layer):
    program=run.program.draft
    ordinary=program.forward
    pending=None
    captured=[]
    import os
    measure=(os.environ.get('PROFILE_DRAFT_STAGES')=='1' or os.environ.get('BODY_OVERLAP_EVENTS')=='1')
    if measure:
        events=[torch.cuda.Event(enable_timing=True,external=True) for _ in range(2)]
        run.parallel_stage_marks=[events]
    def defer(*args,**kwargs):
        nonlocal pending
        if not run.armed:return ordinary(*args,**kwargs)
        assert pending is None
        pending=(args,kwargs)
        return None
    def launch(module,args,out):
        nonlocal pending
        if not run.armed:return
        assert pending is not None, "H28 has not submitted the packed body"
        saved,kwargs=pending
        pending=None
        if run.stream is None:
            run.drafts=ordinary(*saved,**kwargs)
            return
        run.stream.wait_stream(torch.cuda.current_stream(run.device))
        with torch.cuda.stream(run.stream):
            if measure:events[0].record()
            run.drafts=ordinary(*saved,**kwargs)
            if measure:events[1].record()
            if torch.cuda.is_current_stream_capturing():captured.append(True)
    program.forward=defer
    run.handles.append(run.target.model.layers[layer-1].register_forward_hook(launch))
    def audit():
        assert captured and pending is None
        return dict(body_launch_after_layer=layer,probe_layer=run.model.base.config.probe_layer,captured=True)
    run.pilot_head_audit=audit


def configure_parallel_drafter(run):
    """Patch the decoding engine ``run`` for the current pair. Call before graph capture."""
    pair = os.environ['OVERLAP_MODEL_PAIR']
    variant = os.environ['LM_VARIANT']
    context_tap = read(MODEL_PRESETS)[pair]['context_tap']
    from headstart.runtime import branch_optimizations as kernels
    # Pair-specific readout of the candidate branches.
    if pair == '4b-dflash':
        kernels.install_dflash_branch_readout(run, 'gpu', groups=1)
    elif pair == '4b-dflash-b16':
        kernels.install_vocabulary_readout(run, 'folded16k', early_quarters=4)
        kernels.install_packed_projections(run, mlp=True)
    elif pair == '8b-dspark':
        kernels.install_fp8_branch_mlp(run)

    # Flag-selected optimizations, shared by several pairs.
    late_fit = '-pairfitlate' in variant
    # Predict the final verifier tap from the routing-probe tap.
    if '-pairfitprobe' in variant:
        apply_tap_prediction(run, late=False)
    # FP8 MLP for the candidate branches.
    if '-fastbranches' in variant:
        before_mlp = getattr(run, 'pilot_head_audit', dict)
        kernels.install_fp8_branch_mlp(run)
        mlp = run.pilot_head_audit
        run.pilot_head_audit = lambda: dict(before_mlp(), branch_mlp=mlp())
    # Branch attention that reads each KV tile once per group of query heads.
    if '-groupedkv' in variant:
        before_attention = run.pilot_head_audit
        attention = kernels.install_grouped_kv_attention(run, parts=1, kv_tile=64)
        run.pilot_head_audit = lambda: dict(before_attention(), speculative_attention=attention())
    # The last two drafter layers wait for the observed final verifier tap, and
    # the pretrained drafter's vocabulary head runs in FP8. With `-pairfitlateN`
    # the earlier layers use a prediction of the final tap made from tap N.
    if '-observedtail2' in variant:
        install_late_context_layers(run, 2)
        kernels.install_packed_head(run)
        if late_fit:
            tap = next(flag.removeprefix('pairfitlate') for flag in variant.split('-') if flag.startswith('pairfitlate'))
            assert int(tap) == context_tap
            if pair == '4b-dspark':
                install_fitted_context(run, context_tap)
            else:
                apply_tap_prediction(run, late=True, mid_tap=context_tap)
    # FP8 vocabulary head without the split body.
    if '-nativepackedfp8' in variant:
        kernels.install_packed_head(run)
    # Nominate bonus tokens from a 16384-token shortlist.
    if '-pairbonus16k' in variant:
        before_bonus = getattr(run, 'pilot_head_audit', dict)
        kernels.install_bonus_shortlist(run, columns=16384, fp8=False)
        bonus = run.pilot_head_audit
        run.pilot_head_audit = lambda: dict(before_bonus(), bonus_nomination=bonus())
    # 4b-dflash: the last two drafter layers wait for the final verifier tap.
    if '-hybrid4b' in variant:
        install_hybrid_context(run)
    # Qwen3-4B DFlash pairs: the early context uses a fitted prediction of the
    # final verifier tap; each pair names its fit in its own environment variable.
    if '-fitted-' in variant:
        before_fit = run.pilot_head_audit
        install_fitted_context(run, context_tap)
        fit = run.pilot_head_audit
        run.pilot_head_audit = lambda: dict(before_fit(), context_fit=fit())


# ============================================================================
# Run the last layers of a pretrained drafter on the observed final verifier tap
# ============================================================================
# The early drafter layers start while the verifier is still running; the last
# ``count`` layers wait until the final tap has been computed and use it directly.
# Enabled by ``-observedtail2`` (4b-dspark, 8b-dflash, 14b-dflash, 14b-dspark)
# with two late layers. The split itself is done by the engine's installer for
# the drafter kind.


def install_late_context_layers(run, count):
    """Split the drafter body so its last ``count`` layers run after the final verifier tap."""
    base=run.model.base
    from headstart.runtime.preparation.kv_cache import install as split
    assert base.kind == 'dspark' or (base.kind == 'deepspec_dflash' and base.native.markov_head is None)
    assert 0<count<len(base.body)
    assert hasattr(run.program.draft,'write_extension')
    previous=getattr(run,'pilot_head_audit',dict)
    split(run,len(run.model.base.body)-count,share_commit=True,direct_extension=True)
    def audit():
        return dict(previous(),observed_tail_layers=count,observed_tail_branches=run.budget+run.bonus_count,early_body_layers=len(run.model.base.body)-count)
    run.pilot_head_audit=audit


# ============================================================================
# Predict the final verifier tap from an earlier tap when building the drafter context
# ============================================================================
# Drafting starts before the verifier reaches its last tap. A linear regression
# fitted offline
# estimates the final tap from an earlier one, and is folded into the drafter's
# context projection. ``-pairfitprobe`` (8b-dspark and both 14B pairs) predicts from the
# routing-probe tap; ``-pairfitlateN`` (4b-dspark N=30, 8b-dflash N=31) predicts
# from tap N and delays the drafter body until that tap exists.


def apply_tap_prediction(run,late=False,mid_tap=None):
    """Replace ``run.model.early_context`` with the folded prediction. Install before graph capture.

    The source tap is the routing-probe tap by default, two layers before the
    final tap when ``late`` is set, or ``mid_tap`` when given. ``PAIR_CONTEXT_GAIN``
    (default 1) scales the learned correction.
    """
    base=run.model.base
    taps=tuple(i+1 for i in base.config.target_layer_ids)
    probe=base.config.probe_layer
    when=taps[-1]-2 if late else probe
    if mid_tap is not None:
        assert late and probe in (28,29) and taps[-1]==34
        assert mid_tap in (30,31)
        when=mid_tap
    folder=ENGINE_DIR/'pair-context-fit'/calibration_id(os.environ['OVERLAP_MODEL_PAIR'], when)
    meta=context_fit(folder.name)
    assert meta['model_pair'].split('-')[0]==os.environ['OVERLAP_MODEL_PAIR'].split('-')[0]
    assert tuple(meta['native_taps'])==taps and meta['probe']==probe
    details=meta['estimates'][str(when)]
    path=folder/f'tap-{when}.pt'
    verify_checksum(path, details['sha256'])
    weights=base.fc.weight.detach()
    d=base.config.hidden_size
    assert base.fc.bias is None and weights.shape==(d,d*len(taps))
    shift=torch.load(path,weights_only=True,map_location=run.device)
    gain=float(os.environ.get('PAIR_CONTEXT_GAIN','1'))
    assert 0<=gain<=1
    now,delta=(shift*gain).split(d) if gain!=1 else shift.split(d)
    # The fit is h_final = h_now + h_now W_now + (h_now - h_previous) W_delta,
    # where h_previous is the second-to-last tap the drafter reads. Fold it into
    # the last two column blocks of the context projection.
    last=weights[:,-d:].float()
    packed=weights.clone()
    packed[:,-2*d:-d].copy_(weights[:,-2*d:-d].float()-last@delta.T)
    packed[:,-d:].copy_(last+last@(now+delta).T)
    previous=getattr(run,'pilot_head_audit',dict)
    scheduled=None
    pending=None
    retained=[]
    # The source tap is later than the taps the engine collects: capture that
    # verifier layer's output with a hook and delay the drafter body until then.
    if late:
        def observe(module,args,out):
            nonlocal pending
            if run.armed:
                assert pending is None
                pending=out[0] if isinstance(out,tuple) else out
        run.handles.append(run.target.model.layers[when-1].register_forward_hook(observe))
        install_delayed_layers(run,when)
        scheduled=run.pilot_head_audit
        finish=run._finish_cycle
        def join(*args,**kwargs):
            try:return finish(*args,**kwargs)
            finally:retained.clear()
        run._finish_cycle=join
    original=run.model.early_context
    checked=[]
    captured=False
    def project(hidden):
        nonlocal captured,pending
        if not run.armed or probe not in hidden:return original(hidden)
        h=pending if late else hidden[when]
        assert h is not None
        if late:retained.append(h)
        pending=None
        result=base.hidden_norm(F.linear(torch.cat([*(hidden[t] for t in taps[:-1]),h],-1),packed))
        if torch.cuda.is_current_stream_capturing():captured=True
        elif len(checked)<2:
            # Warm-up check: folding must match predicting the tap explicitly and
            # passing it through the unmodified context projection.
            a=h.float(); prev=hidden[taps[-2]].float()
            predicted=a+a@now+(a-prev)@delta
            direct=base.fuse_context(torch.cat([*(hidden[t] for t in taps[:-1]),predicted.to(h.dtype)],-1))
            err=float((result.float()-direct.float()).norm()/direct.float().norm().clamp_min(1.e-8))
            assert err<.015,err
            checked.append(err)
        return result
    run.model.early_context=project
    def audit():
        assert captured and checked and pending is None
        return dict(previous(),fitted_context=dict(tap=when,checkpoint=details['sha256'],residual_gain=gain,
                    residual_mse=details['relative_residual_mse'],folded_errors=checked,
                    schedule=scheduled() if scheduled else None))
    run.pilot_head_audit=audit


# ============================================================================
# Predict the final verifier tap for the drafter context of the Qwen3-4B pairs
# ============================================================================
# The drafter's context projection reads verifier tap h34, which does not exist
# yet when drafting starts. A linear map fitted offline predicts h34 from an
# earlier tap (28, 30, 32 or 33, as recorded in the fit's ``metrics.json``). The
# map is folded into the projection weights, so the context costs one linear
# layer as before. When the prediction tap is later than 28 the drafter body is
# delayed until that tap exists. Installed by ``-fitted-`` (4b-dflash,
# 4b-dflash-b16).


def install_fitted_context(run, tap):
    """Fold a three-term calibration into the 4B drafter's native projection."""
    base = run.model.base
    folder = ENGINE_DIR/'context-fit'/calibration_id(os.environ['OVERLAP_MODEL_PAIR'], tap)
    metrics = context_fit(folder.name)
    checkpoint = folder/'shift.pt'
    verify_checksum(checkpoint, metrics['sha256'])
    shift = torch.load(checkpoint,weights_only=True,map_location=run.device)
    taps = tuple(i+1 for i in base.config.target_layer_ids)
    assert taps[-1]==34 and run.model.base.config.probe_layer==28 and all(t<28 for t in taps[:-1])
    prediction_tap=metrics.get('prediction_tap',28)
    assert prediction_tap in (28,30,32,33)
    w = base.fc.weight.detach().clone()
    d = w.size(0)
    assert w.size(1)==d*len(taps)
    last = w[:,-d:].float()
    # Fold the fit into the projection. With the three-term basis the prediction
    # is a sum of maps applied to h_p, h_p-h26 and h26-h18 (p = prediction tap),
    # which redistributes onto the columns of taps 18, 26 and the final slot.
    # Otherwise it is h_p + h_p @ shift, which only changes the final slot.
    if metrics.get('basis')==[f'h{prediction_tap}',f'h{prediction_tap}-h26','h26-h18']:
        assert shift.shape==(3*d,d) and tuple(taps[-3:])==(18,26,34)
        h28,delta26,delta18 = shift.split(d,dim=0)
        for tap,residual in ((18,-delta18),(26,delta18-delta26),(34,h28+delta26)):
            slot=taps.index(tap)
            col=w[:,slot*d:(slot+1)*d]
            col.copy_(col.float()+last @ residual.T)
    else:
        assert shift.shape==(d,d)
        w[:,-d:].copy_(last + last @ shift.T)
    norm = base.hidden_norm
    captured = False
    original = run.model.early_context
    observed=None
    launch_tap=prediction_tap
    # A prediction tap other than 28 is captured from that verifier layer's
    # output with a hook.
    if prediction_tap!=28:
        def save(mod,args,out):
            nonlocal observed
            if run.armed:
                assert observed is None
                observed=out[0] if isinstance(out,tuple) else out
        run.handles.append(run.target.model.layers[prediction_tap-1].register_forward_hook(save,prepend=True))
    # Delay the start of the drafter body until the tap it needs has been computed.
    if launch_tap!=28:
        install_delayed_layers(run,launch_tap)
        schedule_audit=run.pilot_head_audit
    def context(hidden):
        nonlocal captured,observed
        if not run.armed or 28 not in hidden:
            return original(hidden)
        fresh=hidden[28] if prediction_tap==28 else observed
        assert fresh is not None
        x=torch.cat([*(hidden[t] for t in taps[:-1]),fresh],dim=-1)
        observed=None
        captured |= torch.cuda.is_current_stream_capturing()
        return norm(F.linear(x,w,base.fc.bias))
    run.model.early_context = context
    def audit():
        assert captured and observed is None
        details=schedule_audit() if launch_tap!=28 else {}
        return dict(details,branch_context_fit=metrics['sha256'],captured=True,body_start_layer=launch_tap,context_input_layer=prediction_tap,
                    validation_relative_mse=min(metrics['relative_residual_mse'].values()))
    run.pilot_head_audit = audit


# ============================================================================
# Split the DFlash drafter body so its last two layers use the observed final verifier tap
# ============================================================================
# The first layers run on early verifier taps while the verifier is still
# working. When the verifier produces the last tap the drafter reads, the exact
# context is fused from it, written to the late layers' candidate-context KV
# slots, and the last two layers and the readout run on the drafter stream.
# Installed by ``-hybrid4b`` (4b-dflash).


def transform(source):
    """Rewrite the source of the engine's branch forward pass.

    The layer loop stops after the early layers, and instead of reading out
    tokens the function hands its state to ``self._tail_defer`` and returns None.
    """
    marker = '    for i, layer in enumerate(d.body):'
    assert source.count(marker) == 1
    source = source.replace(marker, '    for i, layer in enumerate(d.body[:self._tail_early_layers]):')
    end = '''    h = h.reshape(batch, choices, block, -1)[:, :, 1:]
    return h if self.return_hidden else d.readout(h)'''
    assert source.count(end) == 1
    return source.replace(end, '''    self._tail_defer(h, context, reduced, cos, sin, attention_mask,
                     fresh_valid, current, batch, choices, block, context_length)
    return None''')


def install_hybrid_context(runner):
    """Install the split forward pass and the hook that finishes it at the final verifier tap.

    Requires a five-layer drafter body with a static-KV draft program and a
    drafter stream. Install before graph capture.
    """
    tail_layers=2
    previous=runner.pilot_head_audit
    import torch
    from headstart.runtime.preparation.kv_cache import dflash_forward
    from headstart.runtime.decoding.context_kv import StaticKVProgram

    program, model = runner.program.draft, runner.model
    base = model.base
    assert runner.graph is None and runner.stream is not None and runner.use_graph
    assert not runner.profile_components
    assert runner.Bk in (8,16) and len(base.body) == 5 and tail_layers in (1, 2)
    assert isinstance(program, StaticKVProgram) and not program.return_hidden
    original=program.forward.__func__
    assert original in (StaticKVProgram.forward,dflash_forward)
    assert not hasattr(program, '_tail_defer') and not hasattr(model, 'confirmed_features')
    assert getattr(model, 'context_scope', 'speculative_only') == 'speculative_only'
    taps = [n + 1 for n in base.config.target_layer_ids]
    assert taps == sorted(taps) and taps[-1] > base.config.probe_layer
    assert set(taps[:-1]).issubset(runner.program.taps)
    early = len(base.body) - tail_layers
    pending = None

    def defer(h, context, reduced, cos, sin, attention_mask,
              fresh_valid, current, batch, choices, block, context_length):
        """Called at the end of the early layers: store a closure that runs the late layers."""
        nonlocal pending
        assert runner.armed and pending is None and batch == 1 and block == runner.Bk
        assert choices == runner.budget + runner.bonus_count


        def finish(late_hidden):
            value = h
            features = [runner.hidden[tap] for tap in taps[:-1]] + [late_hidden]
            exact = base.fuse_context(torch.cat(features, dim=-1))
            # Only the candidate-context KV slots past `capacity` are rewritten,
            # after the early layers have read them. The committed context is
            # still written by the normal commit path.
            fresh=torch.where(fresh_valid[..., None],exact,0.)
            if hasattr(program,'write_extension'):
                program.write_extension(fresh,current,program.capacity)
            else:
                extension=program.projector(fresh,current)
                for i in range(2*early,len(program.buffers)):
                    program.buffers[i][:,:,program.capacity:context_length].copy_(extension[i])
            for i in range(early, len(base.body)):
                scratch = program.buffers[2*i:2*i+2]
                pairs = tuple(t[:, :, :context_length] for t in scratch)
                value = base.body[i](value, context, reduced, cos, sin, trust=None,
                    context_kv=pairs, attention_kv=scratch, attention_mask=attention_mask)
            value = value.reshape(batch, choices, block, -1)[:, :, 1:]
            runner.drafts = base.readout(value)
        pending = finish

    def finish_at_native_tap(module, args, output):
        """Forward hook on the verifier layer that produces the final tap: run the late layers."""
        nonlocal pending
        if not runner.armed:
            return
        assert pending is not None
        # Eager warm-up may run without a drafter stream; then the late layers
        # run inline. Otherwise they run on the drafter stream, which first
        # waits for the verifier stream that produced the tap.
        if runner.stream is not None:
            runner.stream.wait_stream(torch.cuda.current_stream(runner.device))
        with torch.cuda.stream(runner.stream) if runner.stream is not None else nullcontext():
            pending(output[0] if isinstance(output, tuple) else output)
        pending = None

    import textwrap
    source = textwrap.dedent(inspect.getsource(original))
    transformed = transform(source)
    namespace = dict(original.__globals__)
    exec(compile(transformed, str(Path(__file__).resolve()), 'exec'), namespace)
    program._tail_early_layers = early
    program._tail_defer = defer
    program.forward = MethodType(namespace[original.__name__], program)
    runner.handles.append(runner.target.model.layers[taps[-1]-1].register_forward_hook(finish_at_native_tap))
    def audit():
        assert pending is None
        return dict(previous(),small_tail_qkv=None,stage_kv_layers=None,early_body_layers=early,observed_tail_layers=tail_layers,tail_context_tap=taps[-1])
    runner.pilot_head_audit=audit
