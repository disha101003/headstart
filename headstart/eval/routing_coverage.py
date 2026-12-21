"""Evaluate fitted probes on held-out study prompts or benchmark shards.

The Slurm array index selects the pair and the shard. Rejection guesses are
scored on sequential-decoding trajectories using the configured probe. The command then sums the counts per dataset for each ranking.
"""
import argparse
import json
import os
import subprocess
from collections import Counter
import sys
from headstart.eval.campaign import (
    CAMPAIGN_DIR, BONUS_VOCABULARY, probe_spec, MODEL_PRESETS, REPOSITORY, SUITES, probe_directory,
    benchmark_rows, read, rows, save,
)


def evaluate_shard(sweep, directory, spec, requests, loaded, shard, selector):
    """Score the deployed probe and its selector on the same native draft cycles."""
    import torch

    layer = spec['layer']
    name = f'H{layer}'
    path = directory / (name + '.pt')
    fits = read(directory / 'fits.json')
    if sweep.sha(path) != fits[str(layer)]:
        raise ValueError('Routing checkpoint checksum mismatch')
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    if ckpt['head']['tap'] != layer:
        raise ValueError('Routing checkpoint uses a different verifier tap')
    embedding = loaded[0].get_input_embeddings().weight
    model = sweep.LayerProbe(embedding, ckpt['base'], ckpt['head'], ckpt['head']['margin_count']).to(embedding.device)
    rows = []
    with torch.inference_mode():
        for prompt in requests:
            if prompt['benchmark_index'] % sweep.PLAN['shards'] != shard:
                continue
            batch, digest = sweep.trace(prompt, spec, loaded, sweep.PLAN['evaluation_cap'], parity=not rows)
            counts, ranked = Counter(), Counter()
            if batch:
                for idx in torch.arange(len(batch['h']), device=embedding.device).split(32):
                    part = {k: v[idx] for k, v in batch.items()}
                    counts.update(sweep.counts(*model(part, 0), part))
                    ranked.update(selector(model, part))
            rows.append(dict(prompt_hash=prompt['prompt_hash'], suite=prompt['source'],
                             output_sha256=digest, counts={name: dict(counts), 'mixed-selector': dict(ranked)}))
    save(directory / f'shard-{shard}.json', dict(fits=fits, rows=rows))


def score_benchmark_shard():
    from headstart.training import probe_fit as sweep
    from headstart.models.branch_selector import coverage

    pair_index, shard=divmod(int(os.environ['SLURM_ARRAY_TASK_ID']),16)
    pair=list(read(MODEL_PRESETS))[pair_index]
    spec = probe_spec(pair)
    fits=probe_directory(pair)
    out=CAMPAIGN_DIR/'coverage'/pair/str(shard)
    out.mkdir(parents=True,exist_ok=True)
    for name in ('fits.json',f"H{spec['layer']}.pt"):
        if not (out/name).exists():(out/name).symlink_to(fits/name)
    weights=read(fits/'selector.json')
    assert weights['probe_sha256']==sweep.sha(out/f"H{spec['layer']}.pt")
    sweep.configure_stable_numerics()
    sweep.PLAN.update(shards=16,evaluation_cap=2048)
    assert list(sweep.BUDGETS)==[4,8,12]
    requests = benchmark_rows()
    assert len(requests)==len({(r['source'],r['benchmark_index']) for r in requests})==3230
    expected={r['prompt_hash'] for r in requests if r['benchmark_index']%16==shard}
    dest=out/f'shard-{shard}.json'
    if not dest.exists():
        from headstart.eval.probe_trajectories import trajectory_models
        loaded=trajectory_models(sweep, spec)
        evaluate_shard(sweep,out,spec,requests,loaded,shard,selector=lambda model,batch:coverage(model,batch,weights))
    data=read(dest)
    assert len(data['rows'])==len(expected) and {r['prompt_hash'] for r in data['rows']}==expected
    totals={}
    for suite in SUITES:
        totals[suite]={}
        for arm in (f"H{spec['layer']}",'mixed-selector'):
            counts=Counter()
            for r in data['rows']:
                if r['suite']==suite:counts.update(r['counts'][arm])
            totals[suite][arm]=dict(counts)
    save(out/'counts.json',totals)


def score_heldout(sweep, selector, spec, prompts, loaded, out):
    """Score the fitted head and selector on the same held-out prompts as the deployed fit."""
    import torch

    layer = spec["layer"]
    arm = f"H{layer}"
    weights = out / f"{arm}.pt"
    digest = sweep.sha(weights)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    ranking = sweep.read(out / "selector.json")
    bonus = sweep.read(out / "bonus-shortlist.json")
    if any(x["probe_sha256"] != digest for x in (ranking, bonus)) or sweep.read(out / "fits.json")[str(layer)] != digest:
        raise ValueError("The selector, shortlist and fit must refer to the same weights")
    embedding = loaded[0].get_input_embeddings().weight
    model = sweep.LayerProbe(embedding, state["base"], state["head"], spec["margin_count"]).to(embedding.device)
    prior = BONUS_VOCABULARY
    masks = {}
    for key, ids in (("deployed", sweep.read(prior)), ("selected", bonus["ids"])):
        mask = torch.zeros(embedding.shape[0], dtype=torch.bool, device=embedding.device)
        mask[ids] = True
        masks[key] = mask
    totals = {}
    with torch.inference_mode():
        for i, prompt in enumerate(prompts):
            per = totals.setdefault(prompt["source"], {arm: Counter(), "mixed-selector": Counter()})
            batch, _ = sweep.trace(prompt, spec, loaded, 256, parity=i == 0)
            if batch:
                for idx in torch.arange(len(batch["h"]), device=embedding.device).split(32):
                    part = {k: v[idx] for k, v in batch.items()}
                    per[arm].update(sweep.counts(*model(part, 0), part))
                    per["mixed-selector"].update(selector.coverage(model, part, ranking, masks))
    # Compare counts only when a reference file is provided.
    evidence = REPOSITORY / "data/probe" / "reference-coverage.json"
    reference = read(evidence)[spec["name"]] if evidence.is_file() else None
    result = {}
    for domain, arms in totals.items():
        result[domain] = {}
        for name, counts in arms.items():
            n = counts["rejections"]
            coverage = {k: counts[f"joint{k}"] / n if n else None for k in (4, 8, 12)}
            result[domain][name] = dict(counts=counts, coverage=coverage)
            if reference is not None:
                old = reference[domain][name]["counts"]
                if n != old["rejections"] or counts["in_pool"] != old["in_pool"]:
                    raise ValueError(f"Native held-out population differs for {domain}/{name}")
                result[domain][name]["delta_percentage_points"] = {
                    k: 100 * (counts[f"joint{k}"] - old[f"joint{k}"]) / n if n else None for k in coverage
                }
    sweep.save(out / "heldout-coverage.json", result)
    print(json.dumps(result, indent=2))


def trace_predictions(run, generate, folder, benchmark):
    """Wrap ``generate``. Trace the first measured generation after each prompt warmup.

    One row per prompt is appended to ``bonus-coverage.jsonl`` in ``folder``.
    """
    assert run.bonus_count == 4 and run.bonus_coverage_ids.shape == (1,12)
    requests = rows(benchmark)
    original_step = run.step
    rounds = []
    enabled = False
    calls = 0

    def step():
        value = original_step()
        if enabled:
            rounds.append(run.bonus_coverage_ids[0].tolist())
        return value

    run.step = step

    def measured(*args, **kwargs):
        nonlocal enabled, calls
        index, repeat = divmod(calls, 4)  # One warmup and three measurements per prompt.
        calls += 1
        enabled = repeat == 1
        rounds.clear()
        result = generate(*args, **kwargs)
        if enabled:
            request = requests[index]
            stats = dict(prompt_hash=request['prompt_hash'], suite=request['source'],
                         eligible=0, hits4=0, hits8=0, hits12=0)
            for cycle, predictions in zip(result.cycles, rounds, strict=True):
                if not cycle['bonus_eligible']:
                    continue
                assert len(set(predictions)) == 12
                if 'bonus_candidates' in cycle:
                    assert predictions[:4] == list(cycle['bonus_candidates'])
                label = cycle['correction']
                assert (label in predictions[:4]) == cycle['route'].startswith('bonus_')
                stats['eligible'] += 1
                for k in (4,8,12):
                    stats[f'hits{k}'] += int(label in predictions[:k])
            with (folder/'bonus-coverage.jsonl').open('a') as stream:
                stream.write(json.dumps(stats)+'\n')
        enabled = False
        return result

    return measured


def score_bonus_shard():
    pairs = list(read(MODEL_PRESETS))
    shard, pair_index = divmod(int(os.environ['SLURM_ARRAY_TASK_ID']),len(pairs))
    pair = pairs[pair_index]
    requests = benchmark_rows()
    selected = [r for r in requests if r['suite_index'] % 8 == shard]
    assert len(selected) == len({r['prompt_hash'] for r in selected})
    root = CAMPAIGN_DIR/'bonus'/pair/str(shard)
    out = root/os.environ['SLURM_JOB_ID']
    out.mkdir(parents=True)
    benchmark = out/'benchmark.jsonl'
    benchmark.write_text(''.join(json.dumps(r)+'\n' for r in selected))
    env = dict(os.environ,OVERLAP_MODEL_PAIR=pair,BONUS_COVERAGE_TOP12='1',H200_BONUS_PRESETS=str(MODEL_PRESETS))
    with (out/'process.log').open('w') as log:
        subprocess.run([sys.executable,'-Bu','-m','headstart.eval.serving_benchmark', 'arm','precomputed-bonus',str(out),str(benchmark)],
                       cwd=REPOSITORY,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    sha, = read(probe_directory(pair)/'fits.json').values()
    assert read(out/'mixed-probe.json')['sha256'] == sha
    trace = rows(out/'bonus-coverage.jsonl')
    assert [r['prompt_hash'] for r in trace] == [r['prompt_hash'] for r in selected]
    sample_file, = out.rglob('samples.jsonl')
    cfg = read(sample_file.with_name('configuration.json'))
    assert cfg['strict_stock_verifier'] and cfg['runtime']['fallback']=='plain sequential'
    samples = [record for record in rows(sample_file) if record['repeat'] == 0]
    assert len(samples)==len(trace)
    totals = {suite:Counter() for suite in SUITES}
    for a,b in zip(trace,samples,strict=True):
        assert a['prompt_hash']==b['prompt_hash']
        assert a['eligible']==b['bonus_opportunities'] and a['hits4']==b['bonus_hits']
        assert 0 <= a['hits4'] <= a['hits8'] <= a['hits12'] <= a['eligible']
        totals[a['suite']].update(prompts=1, **{k:a[k] for k in ('eligible','hits4','hits8','hits12')})
    save(root/'counts.json',dict(probe_sha256=sha,source=str(out),suites=totals))


def main():
    parser = argparse.ArgumentParser(description="Measure routing-probe coverage on benchmark shards or held-out study prompts.")
    parser.add_argument("mode", choices=("grid", "heldout", "bonus"))
    parser.add_argument("--pair", choices=tuple(read(MODEL_PRESETS)))
    args = parser.parse_args()
    if args.mode in ("grid", "bonus"):
        if args.pair:
            parser.error("the shard chooses the pair from the Slurm array index")
        if args.mode == "bonus":
            score_bonus_shard()
        else:
            score_benchmark_shard()
    else:
        if not args.pair:
            parser.error("heldout requires --pair")
        from headstart.eval.probe_trajectories import probe_inputs, trajectory_models
        sweep, selector, spec, rows, out = probe_inputs(args.pair, ("heldout",))
        score_heldout(sweep, selector, spec, rows["heldout"], trajectory_models(sweep, spec), out)


if __name__ == "__main__":
    main()
