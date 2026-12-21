"""Configure and run one H200 measurement with the registered stock-verifier settings."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

from headstart.eval.campaign import REPOSITORY, model_plan

ROOT = REPOSITORY / 'headstart/runtime/preparation'
PLAN = model_plan()


def prefetch_weights(pair, include_draft=True):
    # Cold mmap faults on network storage have delayed the first model load
    # by ten minutes. Read immutable files sequentially before each worker
    # loads its model. A per-job marker cannot establish that a previous arm's
    # file pages remain resident after other jobs have used the host cache.
    # This preparation is outside both prefill and decode measurements.
    job=os.environ.get('SLURM_JOB_ID')
    if not job:return
    target=Path(PLAN['targets'][pair.split('-')[0]])
    draft=PLAN['pairs'][pair]['spec'].get('draft') if include_draft else None
    directories=[target]+([Path(draft)] if draft else [])
    buf=bytearray(8<<20)
    for directory in directories:
        for path in sorted(directory.glob('*.safetensors')):
            with path.open('rb',buffering=0) as stream:
                while stream.readinto(buf):pass


def measure_arm(pair, arm, output):
    """Prepare the model, request set and optional telemetry before recording timings."""
    prefetch_weights(pair, include_draft=arm!='ar-plain')
    import torch
    import torch.utils.deterministic
    from headstart.eval import measurement as measure
    from headstart.runtime.preparation.live_kv import live_mask_factory
    from headstart.runtime.decoding import flash_drafter

    sequential = arm == 'sequential'
    graph_policy=os.environ.get('PAIRED_GRAPH_POLICY','fixed-2048')
    assert graph_policy == 'fixed-2048'
    size = pair.split('-')[0]
    measure.PLAN['capacity'][size] = 2048
    measure.PLAN['windows'][size] = []
    flags=set(arm.split('+'))
    build=measure.parallel_runner
    def build_parallel(*args):
        if 'dspark-markov-readout' in flags:
            runner,generate,policy=build(*args, dspark_selected_vocab=False,
                                         dspark_markov_kernel=True)
        else:
            runner,generate,policy=build(*args)
        if 'warm-eager-paths' in flags:
            runner.single_stream_eager_warmup=True
            runner.single_stream_warmup_captures=0
            policy=dict(policy,pre_capture_warmup='two single-stream eager cycles per CUDA graph window')
        if 'compact-live-kv' in flags:
            live_mask = live_mask_factory(runner, compact_indices=True)
            flash_drafter.generalized_branch_mask=live_mask
            flash_drafter.pack_flash_branch_mask=live_mask
        if 'compact-prepare' in flags:
            from headstart.runtime.preparation.candidates import install_compact as install
            install(runner)
        return runner,generate,dict(policy,active_preparation_variant=arm,context_adapter=None,verifier_reduction='aten-order')
    measure.parallel_runner=build_parallel
    benchmark = Path(os.environ['PAIRED_BENCHMARK'])
    with benchmark.open() as source:
        counts = Counter(json.loads(line)['source'] for line in source)
    measure.PLAN.update(benchmark=str(benchmark), counts=counts,
                        shards=int(os.environ.get('PAIRED_SHARDS','1')),repeats=3)
    if 'PAIRED_MAX_NEW' in os.environ:
        measure.PLAN['max_new']=int(os.environ['PAIRED_MAX_NEW'])
    measure.ROOT=output
    budgets = [flag.removeprefix('budget-').replace('x', '+')
               for flag in flags if flag.startswith('budget-')]
    if len(budgets) > 1 or any(budget not in PLAN['budgets'] for budget in budgets):
        raise ValueError(f'Invalid candidate budget in {arm}')
    budget = budgets[0] if budgets else '4+4' if pair == '4b-dflash-b16' else '8+4'
    arguments = (pair, 'ar-plain' if arm=='ar-plain' else 'sequential-plain' if sequential else budget,
                 int(os.environ.get('PAIRED_SHARD','0')), 'full', 'flash')
    if os.environ.get('PILOT_GPU_TELEMETRY') == '1':
        from headstart.eval.telemetry import capture
        with capture(output/'thermal.csv'):
            measure.measure(*arguments)
    else:
        measure.measure(*arguments)
    assert torch.are_deterministic_algorithms_enabled()
    (output/'numerics.json').write_text(json.dumps(dict(deterministic=True,
        fill_uninitialized_memory=torch.utils.deterministic.fill_uninitialized_memory))+'\n')


FORBIDDEN={'joint-readout','joint-green','joint-live','joint-green-live','serial-live',
           'dspark-joint-readout','dflash-shared-readout','direct-joint-output','fuse-early',
           'suffix-kv-write','verifier-kv-write','verifier-cache-write'}


def permitted(arm):
    return not any(f in FORBIDDEN or f.startswith('fuse-first') for f in arm.split('+'))


def worker(pair,arm,dest):
    assert permitted(arm), 'Incompatible stock verifier configuration'
    from headstart.eval import measurement as measure
    direct_context_flags=set(arm.split('+')) & {'direct-context-v2-commit','direct-context-v2-kv'}
    if direct_context_flags:
        assert len(direct_context_flags)==1
        assert not any(f.startswith(('hybrid-','sham-','dspark-native-tail-')) for f in arm.split('+'))
        build_context=measure.parallel_runner
        private=bool(direct_context_flags & {'direct-context-v2-kv'})
        def with_direct_context(*args,**kwargs):
            runner,generate,policy=build_context(*args,**kwargs)
            from headstart.runtime.preparation.kv_cache import install_direct_context as install
            install(runner,private=private,audit_path=Path(dest)/'direct-context-audit.json')
            return runner,generate,dict(policy,direct_context_commit=True,
                direct_context_private=private,direct_context_norm_order='ATen-128')
        measure.parallel_runner=with_direct_context
    preparation_layers=[int(f.removeprefix('prepare-at-h')) for f in arm.split('+') if f.startswith('prepare-at-h')]
    if preparation_layers:
        assert len(preparation_layers)==1 and 'prepare-after2' not in arm.split('+')
        layer=preparation_layers[0]
        assert 0<layer<PLAN['probe_layers'][pair], 'Preparation must begin before probe scoring'
        build=measure.parallel_runner
        def scheduled(*args,**kwargs):
            runner,generate,policy=build(*args,**kwargs)
            from headstart.runtime.preparation.candidates import schedule_preparation as install
            install(runner,layer=layer)
            return runner,generate,dict(policy,candidate_preparation_layer=layer)
        measure.parallel_runner=scheduled
    native_tails=[int(f.removeprefix('dspark-native-tail-')) for f in arm.split('+') if f.startswith('dspark-native-tail-')]
    if native_tails:
        assert len(native_tails)==1 and pair.endswith('-dspark') and native_tails[0] in (1,2)
        assert not any(f.startswith(('hybrid-','sham-')) for f in arm.split('+'))
        tail=native_tails[0]
        build_tail=measure.parallel_runner
        def with_native_tail(*args,**kwargs):
            runner,generate,policy=build_tail(*args,**kwargs)
            from headstart.runtime.preparation.kv_cache import install
            install(runner,len(runner.model.base.body)-tail,share_commit=True,direct_extension=True,
                audit_path=Path(dest)/'native-tail-kv-audit.json')
            return runner,generate,dict(policy,dspark_native_tail_layers=tail,
                dspark_markov_placement='selected branch after verifier',
                native_context_tap=max(runner.model.base.config.target_layer_ids)+1)
        measure.parallel_runner=with_native_tail
    measure_arm(pair, arm, Path(dest))


def verify_preparation(destination, arm, probe):
    flags=set(arm.split('+'))
    assert not {'split-prefix-graph','gather-tile32'} <= flags
    if 'split-prefix-graph' in flags:
        p=json.loads((Path(destination)/'split-prefix-audit.json').read_text())
        assert p['installed'] and not p['verifier_changed'] and p['captured_graphs']==2
        assert p['boundary']==probe-1 and p['draft_sms']==64
        assert len(p['gpu_checks'])==6 and all(r['passed'] for r in p['gpu_checks'])
        assert p['source_sha256']==hashlib.sha256((ROOT/'candidates.py').read_bytes()).hexdigest()
    if 'gather-tile32' in flags:
        p=json.loads((Path(destination)/'gather-tiling-audit.json').read_text())
        assert p['completed'] and p['capture_calls']>0 and p['live_checks']
        assert p['draft_sms']==64 and not p['verifier_changed'] and not p['attention_changed']
        assert len(p['synthetic_checks'])==3
        assert all(not any(r['differences']) for r in p['live_checks']+p['synthetic_checks'])
        assert p['source_sha256']==hashlib.sha256((ROOT/'live_kv.py').read_bytes()).hexdigest()

def run_prepared(pair, arm, destination, *, split_layer=None, record_policy=True):
    """Install the selected preparation hook during construction and collect its audit."""
    from headstart.eval import measurement as measure

    flags = set(arm.split('+'))
    split = 'split-prefix-graph' in flags
    gather = 'gather-tile32' in flags
    assert not (split and gather)
    if not (split or gather):
        return worker(pair, arm, destination)

    finishers = []
    measure_arm = measure.measure
    def before_measure(*args, **kwargs):
        build = measure.parallel_runner
        def build_prepared(*args, **kwargs):
            runner, generate, policy = build(*args, **kwargs)
            if split:
                from headstart.runtime.preparation.candidates import install
                layer = runner.model.base.config.probe_layer - 1 if split_layer is None else split_layer
                install(runner, layer, destination / 'split-prefix-audit.json')
                if record_policy:
                    policy = dict(policy, split_prefix_graph=True)
            else:
                from headstart.runtime.preparation.live_kv import install_gather_tiling as install
                finishers.append(install(runner, destination / 'gather-tiling-audit.json'))
                if record_policy:
                    policy = dict(policy, gather_tile32=True)
            return runner, generate, policy

        measure.parallel_runner = build_prepared
        try:
            return measure_arm(*args, **kwargs)
        finally:
            measure.parallel_runner = build

    measure.measure = before_measure
    try:
        worker(pair, arm, destination)
        for finish in finishers:
            finish()
    finally:
        measure.measure = measure_arm


def run_pair(pair, arm, destination):
    """Apply the published preparation settings for this pair and verify its output."""
    if pair.startswith('4b-'):
        return worker(pair, arm, destination)

    destination = Path(destination)
    flags = arm.split('+')
    fixed_layer = pair == '8b-dflash'
    if fixed_layer:
        assert not any(flag.startswith('fp8') or 'shared-head' in flag for flag in flags)
        assert not {'suffix-kv-write', 'verifier-kv-write'} & set(flags)
    elif 'gather-tile32' in flags:
        assert pair in ('14b-dflash', '14b-dspark')

    run_prepared(pair, arm, destination, split_layer=28 if fixed_layer else None,
                 record_policy=not fixed_layer)
    verify_preparation(destination, arm, 29 if fixed_layer else PLAN['probe_layers'][pair])
    if fixed_layer:
        config_file, = destination.rglob('configuration.json')
        config = json.loads(config_file.read_text())
        assert config['verifier_head_forward_stock'] and not config['verifier_priority']
        assert config['strict_stock_verifier']


def audit(path,plan,arm,kind):
    assert (path/'numerics.json').exists()
    files=list(path.rglob('samples.jsonl'));assert len(files)==1
    rows=[json.loads(r) for r in files[0].open()]
    requests=[json.loads(r) for r in Path(plan[kind+'_benchmark']).open()]
    expected={(r['source'],r['suite_index'],r['prompt_hash'],i) for r in requests for i in range(3)}
    keys={(r['suite'],r['suite_index'],r['prompt_hash'],r['repeat']) for r in rows}
    assert keys==expected and len(rows)==len(expected)
    config=json.loads(files[0].with_name('configuration.json').read_text())
    assert config['pair']==plan['pair'] and config['target']==PLAN['targets'][plan['pair'].split('-')[0]]
    assert config['strict_stock_verifier'] is True
    assert config['verifier_head_forward_stock'] is True
    assert config['checkpoint']==plan['native_checkpoint']
    assert plan['graph_policy'] == 'fixed-2048' and not config['windows']
    assert config['capacity'] == 2048
    assert config['verifier_priority'] is False
    if arm=='sequential':assert config['runtime']['extra_drafter_kernels'] is False
    else:
        assert config['runtime']['draft_sms']==64
        assert config['runtime']['active_preparation_variant']==arm
        if set(arm.split('+')) & {'direct-context-v2-commit','direct-context-v2-kv'}:
            assert config['runtime']['direct_context_commit'] is True
            assert config['runtime']['direct_context_private']==bool(set(arm.split('+')) & {'direct-context-v2-kv'})
            evidence=json.loads((path/'direct-context-audit.json').read_text())
            assert evidence['passed'] and len(evidence['cases'])==3
            assert all(c['kv_buffers']==10 and len(c['differences'])==10 and not any(c['differences']) for c in evidence['cases'])
        preparation_layers=[int(f.removeprefix('prepare-at-h')) for f in arm.split('+') if f.startswith('prepare-at-h')]
        if preparation_layers:assert config['runtime']['candidate_preparation_layer']==preparation_layers[0]
        tails=[int(f.removeprefix('dspark-native-tail-')) for f in arm.split('+') if f.startswith('dspark-native-tail-')]
        if tails:
            assert config['runtime']['dspark_native_tail_layers']==tails[0]
            assert config['runtime']['dspark_markov_placement']=='selected branch after verifier'
            native_tail_audit=json.loads((path/'native-tail-kv-audit.json').read_text())
            assert native_tail_audit['kv_buffers']==10 and len(native_tail_audit['differences'])==10
            assert not any(native_tail_audit['differences'])
    if kind=='profile':
        assert len((path/'profile-requests.jsonl').read_text().splitlines())==plan['profile_prompts']
    return config


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "worker":
        raise SystemExit("usage: python -m headstart.eval.one_gpu worker PAIR ARM DESTINATION")
    worker(*sys.argv[2:])
