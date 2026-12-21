"""End-to-end speedup grid over the seven datasets.

``grid`` runs one shard with autoregressive
decoding, sequential decoding and all six parallel budgets. ``profile`` runs
sequential decoding and the 8+4 budget with CUDA-event timing on the first 24
GSM8K prompts.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from headstart.eval.campaign import (
    BUDGETS, CAMPAIGN_DIR, MODEL_PRESETS, REPOSITORY, benchmark_rows, probe_directory, read, rows, save, stock_manifest, write_text,
)

def execute(mode, idx):
    """Run every arm of shard ``idx``, validate its outputs and write ``result.json``.

    An arm that already has a validated run is not repeated. The result holds
    the totals of each arm and how many of its outputs are identical to
    sequential decoding.
    """
    pair,suite,start,end = read(CAMPAIGN_DIR/(mode+'.json'))[idx]
    out = CAMPAIGN_DIR/'runs'/mode/pair/suite/f'{start}-{end-1}'
    out.mkdir(parents=True,exist_ok=True)
    preset=read(MODEL_PRESETS)[pair]
    meta=stock_manifest(pair)
    data=sorted((x for x in benchmark_rows() if x['source']==suite),key=lambda x:x['suite_index'])[start:end]
    assert len(data)==end-start
    bench=out/'benchmark.jsonl'
    bench.write_text(''.join(json.dumps(x)+'\n' for x in data))
    env={**os.environ, 'OVERLAP_MODEL_PAIR':pair}
    mixed=probe_directory(pair)
    sha,=read(mixed/'fits.json').values()
    runtime, selector=preset['variant'].split('-mixedprobe-')
    keys={(x['prompt_hash'],i) for x in data for i in range(3)}
    samples={}
    order=['ar-plain','sequential',*BUDGETS] if mode=='grid' else ['sequential','8+4']
    for arm in order:
        folder=out/arm
        folder.mkdir(exist_ok=True)
        success=folder/'validated.json'
        sample = rows(Path(read(success)['file'])) if success.exists() else []
        if len(sample) != len(keys) or {(r['prompt_hash'], r['repeat']) for r in sample} != keys:
            job = os.environ.get('SLURM_JOB_ID', 'local')
            dest = Path(tempfile.mkdtemp(prefix=f'{job}-', dir=folder))
            e=env.copy()
            worker=['-m','headstart.eval.serving_benchmark', 'arm']
            e['H200_TIMING_PROFILE'] = '1' if mode=='profile' else '0'
            if arm=='ar-plain':
                worker=['-m', 'headstart.eval.one_gpu']
                e.update(PAIRED_GRAPH_POLICY=meta['graph_policy'],PAIRED_MAX_NEW='2048',PAIRED_SHARD='0',
                         PAIRED_SHARDS='1',PAIRED_REPEATS='3',PAIRED_BENCHMARK=str(bench),PILOT_GPU_TELEMETRY='1')
                args=['worker',pair,arm,str(dest)]
            else:
                label=arm
                if arm!='sequential':
                    e.update(SWEEP_PRESET_BUDGET="4+4" if "-fourrepair-" in runtime else "8+4",OVERLAP_BRANCH_BUDGET=arm,MIXED_PROBE_CHECKPOINT_DIR=str(mixed))
                    if selector=='selector-bonus':
                        e.update(MIXED_SELECTOR_PATH=str(mixed/'selector.json'),MIXED_BONUS_SHORTLIST=str(mixed/'bonus-shortlist.json'))
                    label=runtime
                    if mode=='profile':
                        e.update(BODY_OVERLAP_EVENTS='1',PAIR_DEADLINE24='1')
                        if '-latecontext' in runtime:
                            e['PROFILE_DRAFT_STAGES']='1'
                args=[label,str(dest),str(bench)]
            with (dest/'process.log').open('w') as log:
                subprocess.run([sys.executable,'-Bu',*worker,*args],cwd=REPOSITORY,env=e,stdout=log,stderr=subprocess.STDOUT,check=True)
            f,=dest.rglob('samples.jsonl')
            cfg=read(f.with_name('configuration.json'))
            assert cfg['arm']==('sequential-plain' if arm=='sequential' else arm) and cfg['strict_stock_verifier'] and cfg['verifier_head_forward_stock']
            sample=rows(f)
            assert len(sample)==len(keys) and {(r['prompt_hash'],r['repeat']) for r in sample}==keys
            if arm in BUDGETS:
                assert read(dest/'mixed-probe.json')['sha256']==sha
                assert cfg['runtime']['fallback']=='plain sequential' and cfg['runtime']['draft_sms']==64
                if selector=='selector-bonus':
                    rank=read(dest/'lm-cpu-audit.json')['mixed_selector']
                    assert rank['matched_reference'] and rank['probe_sha256']==sha
                    assert (rank['budget'],rank['bonus_count'])==tuple(map(int,arm.split('+')))
            save(success,dict(file=str(f),probe=sha if arm in BUDGETS else None))
        samples[arm]={(r['prompt_hash'],r['repeat']):r for r in sample}
    seq=samples['sequential']
    results={}
    for arm,records in samples.items():
        assert records.keys()==seq.keys()
        matches=sum((r['tokens'],r['digest'])==(seq[k]['tokens'],seq[k]['digest']) for k,r in records.items())
        counts={field:sum(r[field] for r in records.values()) for field in ('seconds','tokens','produced','cycles','reused','selected','bonus_hits','bonus_opportunities','repair_hits','repair_opportunities') if all(r.get(field) is not None for r in records.values())}
        results[arm]=dict(matched_to_sequential=matches,repeats=len(seq),totals=counts)
    save(out/'result.json',results)


def candidate_schedule(pair, variant, candidates, budget, template_budget=None):
    """Option string of the parallel decoder for a pair and a 'K+J' budget.

    ``candidates`` maps budgets to registered option strings. With
    ``template_budget``, the options registered for that budget are reused and
    only the budget option is replaced.
    """
    if budget not in BUDGETS:
        raise ValueError(f'Unknown rejection and bonus widths: {budget}')
    schedule = candidates[template_budget or budget].split('+')
    if template_budget:
        tag = 'budget-' + template_budget.replace('+', 'x')
        if schedule.count(tag) != 1:
            raise ValueError(f'Missing unique {tag} in the registered schedule')
        schedule[schedule.index(tag)] = 'budget-' + budget.replace('+', 'x')
    if pair == '8b-dflash' and '-groupedkv' in variant:
        schedule = [flag for flag in schedule if flag != 'gather-tile32']
    if '-fulltail' in variant and any(flag.startswith(('dspark-native-tail-', 'hybrid-')) for flag in schedule):
        replaced = {'share-commit', 'direct-late-kv', 'split-prefix-graph', 'two-tap', 'dspark-markov-readout'}
        schedule = [flag for flag in schedule if flag not in replaced and not flag.startswith(('dspark-native-tail-', 'hybrid-'))]
        schedule.append('direct-context-v2-kv')
    return '+'.join(schedule)


def worker(pair, arm, dest, benchmark):
    """Measure ``arm`` ('sequential' or a parallel option string) on ``benchmark`` and write the outputs to ``dest``."""
    metadata = stock_manifest(pair)
    os.environ.update(PAIRED_BENCHMARK=str(benchmark),
        PAIRED_SHARD='0',PAIRED_SHARDS='1',PAIRED_REPEATS='3',
        PAIRED_GRAPH_POLICY=metadata['graph_policy'],PAIRED_MAX_NEW='2048',PILOT_GPU_TELEMETRY='1')
    from headstart.eval import measurement as measure
    from headstart.runtime.sdpa_overlap.stock_fallback import install
    from headstart.eval.one_gpu import audit, run_pair
    timed = os.environ.get('H200_TIMING_PROFILE') == '1'
    if timed:
        from headstart.eval.profile_verifier_overlap import instrument as profile
    original = measure.measure
    finished = []
    def instrument(*args,**kwargs):
        build = measure.parallel_runner
        def wrapped(pair,cfg,target,capacity,windows,budget,**options):
            run, generate, policy = build(pair,cfg,target,capacity,windows,budget,**options)
            assert not windows
            if os.environ.get('MIXED_PROBE_CHECKPOINT_DIR'):
                write_text(dest/'mixed-probe.json',json.dumps(run.probe_audit))
            from headstart.runtime.context_optimizations import configure_parallel_drafter
            configure_parallel_drafter(run)
            if os.environ.get('MIXED_SELECTOR_PATH'):
                from headstart.models.branch_selector import install_branch_selector as install_selector
                previous_audit=run.pilot_head_audit
                install_selector(run,os.environ['MIXED_SELECTOR_PATH'])
                selector_audit=run.pilot_head_audit
                run.pilot_head_audit=lambda:dict(previous_audit(),mixed_selector=selector_audit())
            evidence, finalize = install(run,pair,cfg,capacity,dest,early_setup=os.environ.get('EARLY')=='1')
            if os.environ.get('BONUS_COVERAGE_TOP12')=='1':
                from headstart.eval.routing_coverage import trace_predictions
                generate=trace_predictions(run,generate,dest,benchmark)
            if hasattr(run,'pilot_head_audit'):
                def proof(run=run):
                    write_text(dest/'lm-cpu-audit.json',json.dumps(run.pilot_head_audit()))
                orig_finalize=finalize
                def finalize():
                    orig_finalize()
                    proof()
            if timed:
                generate = profile(run, generate, dest, benchmark)
            finished.append(finalize)
            return run,generate,dict(policy,fallback='plain sequential',native_fallback=evidence)
        measure.parallel_runner = wrapped
        if timed:
            sequential = measure.sequential
            def profile_sequential(*args, **kwargs):
                run, generate, weights = sequential(*args, **kwargs)
                return run, profile(run, generate, dest, benchmark), weights
            measure.sequential = profile_sequential
        return original(*args,**kwargs)
    measure.measure = instrument
    run_pair(pair, arm, dest)
    assert len(finished)==int(arm!='sequential' and os.environ.get('LM_VARIANT')!='unfused-reference')
    for finalize in finished:
        finalize()
    audit(dest,dict(metadata['source_plan'],timing_benchmark=str(benchmark)),arm,'timing')


def run_arm(label, output, benchmark):
    pair = os.environ.get('OVERLAP_MODEL_PAIR', '4b-dflash')
    preset = read(MODEL_PRESETS)[pair]
    expected, selector = preset['variant'].split('-mixedprobe-')
    if label not in ('sequential', 'precomputed-bonus', expected):
        raise ValueError(f'Unknown preset for {pair}: {label}')
    parallel = label != 'sequential'
    variant = expected if parallel else 'sequential'
    for key in ('MIXED_PROBE_CHECKPOINT_DIR', 'MIXED_SELECTOR_PATH', 'MIXED_BONUS_SHORTLIST'):
        os.environ.pop(key, None)
    os.environ.update(LM_VARIANT=variant, EARLY=str(int(parallel)), PACK_CACHE=str(int(parallel)),
                      FUSE_HIT_KV=str(int(parallel)), PREFIX_WRITE='0', CACHE_ON_MISS='0',
                      LAZY_REFRESH='0', PACK_MISS=str(int('fast' in variant)), CPU_CACHE='0', SELECT_HEAD='0')
    arm = 'sequential'
    if parallel:
        checkpoint = probe_directory(pair)
        os.environ['MIXED_PROBE_CHECKPOINT_DIR'] = str(checkpoint)
        if selector == 'selector-bonus':
            os.environ.update(MIXED_SELECTOR_PATH=str(checkpoint/'selector.json'),
                              MIXED_BONUS_SHORTLIST=str(checkpoint/'bonus-shortlist.json'))
        candidates = stock_manifest(pair)['candidates']
        default = '4+4' if '-fourrepair-' in variant else '8+4'
        arm = candidate_schedule(pair, variant, candidates, os.environ.get('OVERLAP_BRANCH_BUDGET', default),
                                 os.environ.get('SWEEP_PRESET_BUDGET'))
    worker(pair, arm, Path(output), Path(benchmark))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="mode", required=True)
    actions.add_parser("grid")
    actions.add_parser("profile")
    arm = actions.add_parser("arm")
    arm.add_argument("label")
    arm.add_argument("output")
    arm.add_argument("benchmark")
    args = parser.parse_args()
    if args.mode == "arm":
        run_arm(args.label, args.output, args.benchmark)
    else:
        execute(args.mode, int(os.environ['SLURM_ARRAY_TASK_ID']))
