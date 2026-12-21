"""Measure one arm on its assigned H200, with an identical request list for every arm."""
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
from headstart.runtime.decoding.sequential import build as sequential
from headstart.training.common import load_target
from headstart.training.common import configure_stable_numerics

from headstart.eval.campaign import model_plan, probe_directory

ROOT = Path(__file__).resolve().parent
PLAN = model_plan()


def parallel_runner(pair, cfg, target, capacity, windows, budget, *, dspark_selected_vocab=False,
                    dspark_markov_kernel=False):
    if windows or capacity != 2048:
        raise ValueError('This evaluation requires fixed 2,048-token CUDA graphs')
    from headstart.models.bonus_adapter import install_bonus_adapter
    from headstart.runtime.decoding.fused_draft_dispatch import enable_fused_draft_dispatch
    from headstart.runtime.decoding.context_kv import enable_architecture
    from headstart.runtime.decoding.parallel_cycle import PipelinedAdaptive, enable_prepacked_early_projection
    from headstart.models.checkpoints import install_routing_probe
    folder = os.environ.get('MIXED_PROBE_CHECKPOINT_DIR') or probe_directory(pair)
    spec = cfg['spec']
    k, b = map(int, budget.split('+'))
    if spec['layout'] in ('fusion', 'collected'):
        from headstart.models.drafters.branch_drafter import CorrectionDrafter
        from headstart.runtime.branch_selection import enable_green_draft
        from headstart.runtime.decoding.drafter_kernels import enable_capture_kernels, enable_proposal
        from headstart.runtime.branch_selection import enable_direct_selection
        model = CorrectionDrafter.from_native(spec, target)
        probe_audit = install_routing_probe(model.base, folder)
        run = PipelinedAdaptive(model, target, capacity, k, block_size=spec['block_size'], bonus_count=b)
        enable_architecture(run, static_kv=True, packed_kv=True, rotary_cache=True,
                            fused_pointwise=True, fused_routing=True, verifier_priority=False)
        enable_green_draft(run)
        enable_prepacked_early_projection(run)
        enable_capture_kernels(run, rope_rows=8, packed_mask=False)
        enable_proposal(run, chunk_entropy=True)
        enable_direct_selection(run, gated=True)
    else:
        from headstart.models.drafters.load_pair import generalized_model
        from headstart.runtime.decoding.parallel_cycle import GeneralizedCycle
        from headstart.runtime.decoding.context_kv import enable_context_kv
        from headstart.runtime.decoding.drafter_kernels import enable_fused_pointwise
        model = generalized_model(spec, target)
        probe_audit = install_routing_probe(model.base, folder)
        run = GeneralizedCycle(model, target, capacity, k, bonus_count=b, native=False, use_graph=True)
        enable_context_kv(run)
        enable_architecture(run, fused_routing=True, verifier_priority=False)
        enable_prepacked_early_projection(run)
        enable_fused_pointwise(run, preserve_context_kv=True)
        for layer in model.base.body:
            layer.self_attn.rotary_rows = 8
        run.fused_proposals = run.direct_selection = True
        policy = dict(stack='fresh generalized parallel extra CUDA', fused_routing=True,
                      packed_kv=True, rotary_cache=True, direct_selection=True, fused_proposals=True)
    run.probe_audit = probe_audit
    install_bonus_adapter(run,cfg['bonus'])
    enable_fused_draft_dispatch(run)
    policy = dict(draft_sms=run.green_split.body_sms, packed_gate_up=True, packed_span_qkv=True, fused_candidate_scores=True,
        fused_calibration=True, fused_repair_rank_and_handoff=True, fused_bonus_residual_norm=True,
        fused_routing_state=True, fused_proposals=True, direct_selection=True)
    from headstart.runtime.decoding.fused_draft_dispatch import enable_fused_proposal_features
    enable_fused_proposal_features(run, fuse_cache_and_norm=True)
    markov = 'dspark' in pair
    if (dspark_selected_vocab or dspark_markov_kernel) and not markov:
        raise ValueError('These readout variants require DSpark')
    if markov:
        from headstart.runtime.decoding.dspark_readout import enable_deferred_markov
        from headstart.runtime.decoding.fused_readout import install
        assert run.Bk == 8
        run.single_stream_eager_warmup = True
        run.single_stream_warmup_captures = 0
        policy['pre_capture_warmup'] = 'two single-stream eager cycles per CUDA graph window'
        if not dspark_selected_vocab:
            enable_deferred_markov(run)
        install(run, selected_vocab=dspark_selected_vocab, markov_kernel=dspark_markov_kernel)
    else:
        assert not getattr(run.program.draft, 'return_hidden', False)
    tap = PLAN['probe_layers'][pair]
    assert run.model.base.config.probe_layer == tap and tap in run.program.taps
    assert run.green_split.body_sms == 64 and not run.green_partition_verifier
    assert not run.node_priority and not hasattr(run, 'verifier_priority_stream')
    assert run.route_writes_state and run.packed_drafter_mlp_enabled
    assert all(layer.fused_residual_norm and layer.self_attn.fused_span_rotary
               for layer in run.model.base.body)
    policy.update(verifier_priority=False,
        vocabulary_branches=1 if dspark_selected_vocab else k+b, deferred_fused_markov=markov,
        dspark_markov_kernel=dspark_markov_kernel, probe_layer=tap,
        fused_cache_rotary=True, fused_residual_norm=True)
    run.events.clear()
    return run, run.generate, policy


@torch.inference_mode()
def measure(pair, arm, shard, mode, parallel_attention=None):
    from headstart.runtime.decoding.fused import AutoregressiveCycle
    cfg = PLAN['pairs'][pair]
    size = pair.split('-')[0]
    width = cfg['spec']['block_size']
    capacity, windows = PLAN['capacity'][size], PLAN['windows'][size]
    assert torch.cuda.device_count()==1 and 'H200' in torch.cuda.get_device_name()
    configure_stable_numerics()
    torch.manual_seed(45)
    torch.set_num_threads(4)
    rows = [r for r in map(json.loads,Path(PLAN['benchmark']).open())
            if r['suite_index'] % PLAN['shards']==shard]
    assert mode == 'full' and set(r['source'] for r in rows) == set(PLAN['counts'])
    assert not windows and capacity == 2048
    assert all(0 < len(r['input_ids']) < capacity for r in rows)
    target, stops = load_target(PLAN['targets'][size])
    assert target.config._attn_implementation=='sdpa'
    parallel = arm in PLAN['budgets']
    if not parallel and arm not in PLAN['controls']:
        raise ValueError(f'Unknown arm {arm}')
    is_ar = arm.startswith('ar-')
    assert parallel or arm in ('ar-plain','sequential-plain')
    assert parallel_attention=='flash'
    draft_backend = parallel_attention if parallel else None
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    layers = target.model.layers
    audited = {'prefill': 0, 'capture': 0}
    norms = [m for m in target.modules() if type(m) is Qwen3RMSNorm]
    attns = [layer.self_attn for layer in target.model.layers]
    stock_layer_forwards = [layer.forward.__func__ for layer in layers]
    stock_mlp_forwards = [layer.mlp.forward.__func__ for layer in layers]
    verifier_head = target.get_output_embeddings()
    stock_head_forward = verifier_head.forward.__func__
    sequential_modules = []
    def check_verifier(module, args):
        assert all(type(m) is Qwen3Attention and m.forward.__func__ is Qwen3Attention.forward
                   and m.config._attn_implementation == 'sdpa' for m in attns)
        if parallel_attention:
            assert not torch.backends.cuda.flash_sdp_enabled() and not torch.backends.cuda.cudnn_sdp_enabled()
        assert all(m.forward.__func__ is Qwen3RMSNorm.forward for m in norms)
        assert target.model.rotary_emb.forward.__func__ is type(target.model.rotary_emb).forward
        assert all(layer.forward.__func__ is fn for layer,fn in zip(layers,stock_layer_forwards))
        assert all(layer.mlp.forward.__func__ is fn for layer,fn in zip(layers,stock_mlp_forwards))
        assert target.get_output_embeddings() is verifier_head
        assert verifier_head.forward.__func__ is stock_head_forward, 'Stock verifier vocabulary projection was replaced'
        assert all(m.forward.__func__ is type(m).forward for m in sequential_modules)
        audited['capture' if torch.cuda.is_current_stream_capturing() else 'prefill'] += 1
    guard = target.register_forward_pre_hook(check_verifier)
    if is_ar:
        run = AutoregressiveCycle(target,capacity)
        generate, policy = run.generate_prepared, dict(drafter=None)
    elif arm.startswith('sequential-'):
        run,generate,weights = sequential(pair,target,capacity,windows)
        assert Path(weights).resolve()==Path(cfg['native']).resolve()
        body = run.draft.model.layers if hasattr(run, 'draft') else run.model.base.body
        for layer in body:
            assert getattr(layer.self_attn, 'packed_span_qkv', None) is None
            assert not getattr(layer, 'fused_conv', False) and not getattr(layer.self_attn, 'rotary_rows', 0)
            assert hasattr(layer.mlp, 'gate_proj') and hasattr(layer.mlp, 'up_proj')
            sequential_modules.extend((layer.self_attn, layer.input_layernorm, layer.mlp))
        assert not getattr(run, 'route_writes_state', False)
        policy = dict(native=str(weights), extra_drafter_kernels=False, stock_drafter_layers=len(body))
    else:
        run,generate,policy = parallel_runner(pair,cfg,target,capacity,windows,arm)

    output_root = ROOT/'artifacts'
    if draft_backend:
        from headstart.runtime.decoding.flash_drafter import pack_branch_mask, pack_flash_branch_mask
        from headstart.runtime.decoding.context_kv import StaticKVProgram
        from headstart.runtime.decoding.context_kv import StaticGeneralizedProgram
        assert isinstance(run.program.draft, (StaticKVProgram, StaticGeneralizedProgram))
        if draft_backend == 'flashinfer':
            pack = pack_branch_mask
        elif isinstance(run.program.draft, StaticGeneralizedProgram):
            from headstart.runtime.decoding.flash_drafter import generalized_branch_mask
            pack = generalized_branch_mask
        else:
            pack = pack_flash_branch_mask
        run.program.draft.pack_mask = pack
        run.model.inference_mask_factory = pack
    if parallel_attention:
        policy.update(verifier_attention='sdpa', drafter_attention=draft_backend or 'sdpa',
                      flash_sdp_enabled=torch.backends.cuda.flash_sdp_enabled(),
                      cudnn_sdp_enabled=torch.backends.cuda.cudnn_sdp_enabled())
        output_root = output_root/('drafter-only-' + parallel_attention)
    output_root = output_root/'fixed-2048'
    policy.update(graph_mode='fixed', generation_limit='min(max_new, capacity - prompt_length)')
    dest=output_root/mode/pair/f'shard-{shard:02d}'/arm
    dest.mkdir(parents=True, exist_ok=True)
    out=dest/'samples.jsonl'
    if out.exists():raise FileExistsError(out)
    tmp=dest/'samples.partial'
    (dest/'configuration.json').write_text(json.dumps(dict(job=os.environ['SLURM_JOB_ID'], node=os.uname().nodename,
        gpu=str(getattr(torch.cuda.get_device_properties(0),'uuid',os.environ.get('CUDA_VISIBLE_DEVICES','0'))), pair=pair, arm=arm, width=width, capacity=capacity,
        windows=windows, verifier='stock SDPA', strict_stock_verifier=True,
        verifier_head_forward_stock=verifier_head.forward.__func__ is stock_head_forward,
        verifier_priority=False, runtime=policy, target=PLAN['targets'][size],
        checkpoint=cfg['native'] if '+' in arm or arm.startswith('sequential-') else None,
        bonus=cfg['bonus'] if '+' in arm else None),indent=2)+'\n')
    with tmp.open('w',buffering=1) as log:
        for row in rows:
            ids=torch.tensor([row['input_ids']],device=target.device)
            cap=min(PLAN['max_new'],capacity-ids.shape[1])
            assert cap>0
            warm=generate(ids,cap,stops).output_ids.cpu()
            if guard is not None:
                assert audited['capture'] and audited['prefill'], audited
                assert run.runner.flash_offsets is None and run.use_graph
                if getattr(run, 'single_stream_eager_warmup', False):
                    assert run.single_stream_warmup_captures == 1
                    assert run.stream is not None and run.n_graph > 0
                    audited.update(single_stream_warmup_windows=run.single_stream_warmup_captures,
                                   graph_replays=run.n_graph, draft_sms=run.green_split.body_sms)
                guard.remove()
                guard = None
                (dest/'verifier-audit.json').write_text(json.dumps(audited)+'\n')
            for rep in range(PLAN['repeats']):
                torch.cuda.synchronize()
                start=perf_counter()
                result=generate(ids,cap,stops)
                torch.cuda.synchronize()
                elapsed=perf_counter()-start
                full=result.output_ids.cpu()
                tokens=full[0,ids.shape[1]:].contiguous()
                assert torch.equal(full,warm) and 0<len(tokens)<=cap
                cycles=[] if is_ar else [c for c in result.cycles[:-1] if c['verify_size']==width and c['produced']==c['accepted_drafts']+1]
                record=dict(suite_index=row['suite_index'],suite=row['source'],id=row['benchmark_id'],prompt_hash=row['prompt_hash'],repeat=rep,
                    seconds=elapsed,tokens=len(tokens),digest=hashlib.sha256(tokens.numpy().tobytes()).hexdigest(),
                    cycles=len(cycles),produced=sum(c['produced'] for c in cycles),
                    reused=sum(str(c.get('proposal_source','')).startswith(('choice_','bonus_')) for c in cycles),
                    selected=sum(str(c.get('route','')).startswith(('choice_','bonus_')) for c in cycles))
                record.update(full_accepts=sum(c['accepted_drafts']==width-1 for c in cycles),
                    bonus_opportunities=sum(bool(c.get('bonus_eligible')) for c in cycles),
                    bonus_hits=sum(bool(c.get('bonus_eligible')) and str(c.get('route','')).startswith('bonus_') for c in cycles),
                    repair_opportunities=sum(bool(c.get('repair_eligible')) for c in cycles),
                    repair_hits=sum(bool(c.get('repair_eligible')) and str(c.get('route','')).startswith('choice_') for c in cycles))
                if rep==0: record['output_ids']=tokens.tolist()
                if not is_ar:
                    record['total_cycles'] = len(result.cycles)
                    record['cycle_lengths'] = [int(c['produced']) for c in result.cycles]
                log.write(json.dumps(record,separators=(',',':'))+'\n')
    tmp.replace(out)
    print(pair,arm,shard,mode,'complete',len(rows),flush=True)


if __name__=='__main__':
    measure(sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4], *sys.argv[5:])
