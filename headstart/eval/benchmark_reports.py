"""Report one- and two-GPU speedups, probe coverage and best budgets."""
import argparse
import csv
import json
import os
from statistics import median
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path

from headstart.eval.campaign import (
    BUDGETS, CAMPAIGN_DIR, MODEL_PRESETS, REPORTS, SUITES,
    read, publish_section, write_text,
)


def accumulate(total, seq, par, ar):
    """Give each prompt one timing per arm and retain every cycle for acceptance statistics."""
    seq_time, par_time = ([r['seconds'] for r in arm] for arm in (seq, par))
    assert len(seq_time) == 3 and len(par_time) == 3 and len(ar) == 3
    total.update(prompts=1, comparisons=len(par), seq=median(seq_time), parallel=median(par_time),
                 ar=median(ar), ar_parallel=median(par_time))
    for s in seq:
        total.update(produced_seq=s['produced'], seq_cycles=s['cycles'])
    for p in par:
        total.update(produced_par=p['produced'],
                     par_cycles=p['cycles'],
                     reused=p['reused'], eligible=p['cycles'])


def single_shard(path):
    arms = {}
    for arm in ('ar-plain', 'sequential', *BUDGETS):
        file = Path(read(path.parent/arm/'validated.json')['file'])
        groups = defaultdict(dict)
        with file.open() as stream:
            for line in stream:
                r = json.loads(line)
                groups[r['prompt_hash']][r['repeat']] = {
                    k:r.get(k) for k in ('seconds','produced','cycles','reused','digest')}
        arms[arm] = groups
    output = defaultdict(Counter)
    for prompt, control in arms['sequential'].items():
        seq = list(control.values())
        ar = [r['seconds'] for r in arms['ar-plain'][prompt].values()]
        for budget in BUDGETS:
            par = list(arms[budget][prompt].values())
            if (all(set(arms[arm][prompt]) == {0, 1, 2} for arm in ('sequential', 'ar-plain', budget))
                    and len({r['digest'] for r in seq + par}) == 1):
                accumulate(output[budget], seq, par, ar)
    return path.relative_to(CAMPAIGN_DIR/'runs/grid').parts[:2], output


def thermal_status(result_file):
    """Check telemetry from each validated arm, including both shared controls."""
    shard = result_file.parent
    missing = False
    devices = set()
    for arm in read(result_file):
        sample = Path(read(shard / arm / 'validated.json')['file'])
        arm_dir = (shard / arm).resolve()
        attempt_dir = arm_dir / sample.resolve().relative_to(arm_dir).parts[0]
        log = attempt_dir / 'thermal.csv'
        if not log.is_file():
            missing = True
            continue
        with log.open() as stream:
            records = csv.DictReader(stream, skipinitialspace=True)
            columns = [key for key in records.fieldnames or () if key.endswith('thermal_slowdown')]
            valid = False
            for row in records:
                flags = [row.get(key) for key in columns]
                if 'Active' in flags:
                    devices.add(row['uuid'])
                    valid = True
                if flags and all(flag == 'Not Active' for flag in flags):
                    valid = True
            missing |= not valid
    if devices:
        return 'throttled', sorted(devices)
    return ('unknown' if missing else 'clear'), []


def screen_serving_grid(grid):
    """Map each available serving shard to its recorded thermal status and GPU IDs."""
    files = [CAMPAIGN_DIR/'runs/grid'/pair/suite/f'{lo}-{hi-1}'/'result.json'
             for pair,suite,lo,hi in grid]
    files = [p for p in files if p.is_file()]
    with ThreadPoolExecutor(max_workers=12) as pool:
        return dict(zip(files, pool.map(thermal_status, files)))


def section(lines, name, header):
    lines.extend(['## '+name, '', header, '|'+'---|'*(header.count('|')-1)])


def pct(numerator, denominator):
    return f'{100*numerator/denominator:.2f}%' if denominator else '—'


def serving_report():
    """Aggregate thermally screened whole-request timings, reuse and verifier profiles."""
    grid=read(CAMPAIGN_DIR/'grid.json')
    status = screen_serving_grid(grid)
    totals = defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for key, budgets in pool.map(single_shard, (p for p,(state,_) in status.items() if state=='clear')):
            for budget, counts in budgets.items():
                totals[(*key,budget)].update(counts)
    publish_one_gpu(totals)


def publish_one_gpu(totals):
    """Write the one-H200 table from summed per-prompt median timings."""
    target = REPORTS/'one_gpu.md'
    lines = ['## Serving grid', '', 'Matched whole requests on thermally screened shards. Each arm uses the median of all three repeat times for each prompt. Speedup divides summed baseline medians by summed parallel medians. τ and reuse use all matched repeats.', '',
             '| Pair | Suite | Budget | Prompts | Parallel × seq | Parallel × AR | Sequential τ | Parallel τ | Reuse |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for (pair,suite,budget),t in sorted(totals.items()):
        lines.append(f"| {pair} | {suite} | {budget} | {t['prompts']} | {t['seq']/t['parallel']:.4f} | {t['ar']/t['ar_parallel']:.4f} | {t['produced_seq']/t['seq_cycles']:.3f} | {t['produced_par']/t['par_cycles']:.3f} | {t['reused']/t['eligible']:.2%} |")
    publish_section(target, 'One GPU with stock verifier and stock fallback', 'serving', '\n'.join(lines))


def coverage_report():
    """Score rejection and bonus candidates on their respective eligible opportunities."""
    dest=REPORTS/'new_probe_and_bonus.md'
    pairs=read(MODEL_PRESETS)
    lines=['## Deployed checkpoint coverage', '',
           'Rejection coverage requires both the correct position and replacement token. Bonus coverage measures the next token following a fully accepted block.', '']
    section(lines, 'Rejection coverage on sequential-decoding trajectories','| Pair | Dataset | Ranking | Eligible rejections | Position + token K4 | K8 | K12 |')
    ncov=0
    for pair in pairs:
        counts=defaultdict(lambda:defaultdict(Counter))
        for p in (CAMPAIGN_DIR/'coverage'/pair).glob('*/counts.json'):
            ncov+=1
            for suite,arms in read(p).items():
                for a,c in arms.items():
                    if a == 'mixed-selector' or (a.startswith('H') and a[1:].isdigit()):
                        counts[suite][a].update(c)
        for suite,arms in counts.items():
            for arm,c in arms.items():
                vals=' | '.join(pct(c[f'joint{k}'],c['rejections']) for k in (4,8,12))
                lines.append(f"| {pair} | {suite} | {arm} | {c['rejections']} | {vals} |")
    lines.extend(['',f'{ncov}/112 probe shards complete. The 8B DSpark ranking uses the new probe alone. The other six presets use the new probe and mixed selector.',''])
    lines.extend(['## Bonus prediction coverage','',
           'The four-bonus trajectory produces one ranking per eligible full accept. Every width uses the same opportunities.', '',
           '| Pair | Dataset | Prompts | Eligible full accepts | Top 4 hits | Top 8 hits | Top 12 hits |','|---|---|---:|---:|---:|---:|---:|'])
    total=0
    for pair in read(MODEL_PRESETS):
        accum={s:Counter() for s in SUITES}
        for p in (CAMPAIGN_DIR/'bonus'/pair).glob('*/counts.json'):
            total+=1
            for suite,data in read(p)['suites'].items():accum[suite].update(data)
        for s,c in accum.items():
            if not c['prompts']:continue
            n=c['eligible']
            rates=[f"{c[f'hits{k}']:,} ({c[f'hits{k}']/n:.2%})" if n else '—' for k in (4,8,12)]
            lines.append(f"| {pair} | {s} | {c['prompts']:,} | {n:,} | "+' | '.join(rates)+' |')
    lines.extend(['',f'{total}/56 validated shards.',''])
    publish_section(dest, 'New probe and bonus results', 'coverage', '\n'.join(lines))


def request_thermal_status(row):
    """Combine the AR and drafter readings used to screen this prompt's CUDA runs."""
    readings = list(row.get('ar_thermal', []))
    readings.extend(x.get('thermal') for arm in row['arms'].values() for x in arm)
    statuses = {m.get('status', 'unknown') if m else 'unknown' for m in readings}
    if 'throttled' in statuses:
        return 'throttled'
    return 'clear' if statuses == {'clear'} else 'unknown'


def request_total(rows, arm, field='request_seconds'):
    """Sum each prompt's median retained request time for one decoding arm."""
    return sum(median(x[field] for x in row['arms'][arm]) for row in rows)


def decode_statistics(requests, arm):
    """Pool median-per-prompt token counts and decode times; compute τ over all repeats."""
    batches = [request['arms'][arm] for request in requests]
    tokens = sum(median(run['tokens'] for run in repeats) for repeats in batches)
    seconds = sum(median(run['decode_seconds'] for run in repeats) for repeats in batches)
    runs = [run for repeats in batches for run in repeats]
    # Prefill emits the first token before any speculative verifier cycle.
    tau = sum(run['tokens'] - 1 for run in runs) / sum(run['cycles'] for run in runs)
    return tokens / seconds, tau, runs


def full_timing_record(request, budget):
    """Require aligned, measured AR and candidate timings after selecting the reporting panel."""
    ar = request.get('ar_request_seconds', [])
    seq = request['arms'].get('sequential', [])
    parallel = request['arms'].get(budget, [])
    return (len(ar) == len(request.get('ar_seconds', [])) == 3 and len(request.get('ar_thermal', [])) == len(ar)
            and len(seq) == len(parallel) == 3
            and all('request_seconds' in run and 'thermal' in run for run in seq + parallel))


def two_gpu_report(preliminary=False):
    """Publish the two-GPU timing table for the selected prompt panel."""
    root=Path(os.environ.get('FULL_GRID_DIR',CAMPAIGN_DIR))
    default_out=CAMPAIGN_DIR/'two-gpu-output'
    out=Path(os.environ.get('FULL_GRID_OUT',default_out))
    schedule = root/'whole.json'
    if not schedule.exists():
        schedule = root/'tasks.json'
    tasks=json.loads(schedule.read_text())
    suites=['gsm8k','humaneval','math500','mbpp','lcb','mtbench','aime25']
    pairs=list(dict.fromkeys(t['opts']['STOCK_PAIR'] for t in tasks))
    lines=[('## First 24 prompts per suite' if preliminary else '## Full grid'),'',
           'The seven frozen inference suites contain 3,230 prompts. Every prompt has six parallel budgets and one sequential control. Plain stock Qwen AR is captured and timed fresh once per target and prompt, shared across pairs. Each arm contributes one time per prompt. Each timing is the median of three measured requests after warmup.','',
           'GPU 0 runs the verifier and fallback drafter. GPU 1 runs packed drafting. MBPP and LiveCodeBench use the HumanEval configuration for each pair, AIME 2025 uses MATH-500, and MT-Bench uses GSM8K. All suites use a 2,048-token context limit. Timings include late packets.','',
           'End-to-end (E2E) speedups are summed per-prompt median baseline request seconds divided by summed per-prompt median parallel request seconds for the same prompts, irrespective of token agreement. Timers start with tokenized inputs on the GPU before prefill and include decode, fallback, packet waits and final synchronization. Model loading, tokenization, graph warmup/capture and telemetry setup are outside the interval. Decode throughput excludes measured prefill and uses the median decode time per prompt.','',
           'Both GPUs are monitored on each timed AR, sequential and parallel repeat. A hardware or software thermal flag on any measured arm removes its prompt shard across all budgets. Results with incomplete thermal evidence are counted separately. Counts can change as other budgets finish.','',
           '| Pair | Suite | Budget | Screened prompts | Sequential ms/request | AR ms/request | Parallel ms/request | E2E × seq | E2E × AR | Decode × seq (tok/s ratio) | Decode × AR (tok/s ratio) | Sequential → parallel τ | Δτ | Reuse | Late / arrivals | Stock match |',
           '|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    flagged=set()
    unknown=set()

    for pair in pairs:
        for suite in suites:
            size=sum(int(t['opts']['STOCK_PROMPTS']) for t in tasks if (t['opts']['STOCK_PAIR'],t['opts']['STOCK_SUITE'])==(pair,suite))
            rows=[json.loads(p.read_text()) for p in sorted((out/pair/suite).glob('*.json')) if not preliminary or int(p.stem)<24]
            if preliminary:size=24
            def shard_key(row):
                return (pair,suite,tuple(row['timing_shard']))
            for row in rows:
                if 'timing_shard' not in row:
                    continue
                status=request_thermal_status(row)
                if status == 'throttled':
                    flagged.add(shard_key(row))
                elif status == 'unknown':
                    unknown.add(shard_key(row))
            for budget in BUDGETS:
                measured=[r for r in rows if budget in r['arms']]
                group=[r for r in measured if 'timing_shard' in r and shard_key(r) not in flagged|unknown
                       and full_timing_record(r, budget)]

                prefix=f'| {pair} | {suite} | {budget} | {len(group)}/{size} |'
                if not group:
                    lines.append(prefix+' — |'*12)
                    continue
                seq_rate, seq_tau, seq_runs = decode_statistics(group, 'sequential')
                parallel_rate, parallel_tau, runs = decode_statistics(group, budget)
                ar_rate=sum(r['ar_tokens'] for r in group)/sum(median(r['ar_seconds']) for r in group)
                eligible=sum(x['eligible'] for x in runs)
                coverage=sum(x['reused'] for x in runs)/eligible if eligible else 0
                parallel_time=request_total(group, budget)
                seq_e2e=request_total(group, 'sequential')/parallel_time
                ar_seconds=sum(median(r['ar_request_seconds']) for r in group)
                ar_e2e=ar_seconds/request_total(group, budget)
                parallel_ms=1000*parallel_time/len(group)
                lines.append(prefix+f" {parallel_ms*seq_e2e:.2f} | {1000*ar_seconds/len(group):.2f} | {parallel_ms:.2f} | {seq_e2e:.3f} | {ar_e2e:.3f} | {parallel_rate/seq_rate:.3f} | {parallel_rate/ar_rate:.3f} | {seq_tau:.3f} → {parallel_tau:.3f} | {100*(parallel_tau/seq_tau-1):+.2f}% | {100*coverage:.2f}% | {sum(x['late'] for x in runs)}/{sum(x['arrivals'] for x in runs)} | {sum(x['stock_match'] for x in runs)}/{len(runs)} |")
    lines.extend(['',f'Thermally flagged shards: {len(flagged)}. Additional shards with inconclusive telemetry: {len(unknown-flagged)}.'])
    for pair,suite,(start,end) in sorted(flagged|unknown):
        reason='throttled' if (pair,suite,(start,end)) in flagged else 'unknown'
        lines.append(f'- {pair}, {suite}, prompts {start}–{end-1}: {reason}')
    reports = REPORTS
    reports.mkdir(parents=True,exist_ok=True)
    publish_section(reports/'two_gpu.md', 'Two-GPU results', 'first-24' if preliminary else 'full-grid', '\n'.join(lines))


SUITE_NAMES = dict(gsm8k="GSM8K", humaneval="HumanEval", math500="MATH-500", aime25="AIME25",
                  mbpp="MBPP", lcb="LiveCodeBench", mtbench="MT-Bench")


def one_gpu(pairs):
    """Pool clean serving shards, using the same prompts and repeats for all six budgets."""
    totals = {pair: defaultdict(Counter) for pair in pairs}
    grid = read(CAMPAIGN_DIR/'grid.json')
    def matched_shards():
        for path, (status, _) in screen_serving_grid(grid).items():
            if status == 'clear':
                arms = read(path)
                if all(arms[b]['matched_to_sequential'] == arms[b]['repeats'] for b in BUDGETS):
                    yield path

    with ThreadPoolExecutor(max_workers=8) as pool:
        for (pair, suite), measured in pool.map(single_shard, matched_shards()):
            for budget, record in measured.items():
                totals[pair][suite].update({budget: record['parallel'],
                                            'seq:' + budget: record['seq']})
    return totals


def two_gpu(pairs):
    """Rank per-suite budgets on the screened first-24 grid and pool on common prompts."""
    root = Path(os.environ.get('FULL_GRID_OUT', CAMPAIGN_DIR/'two-gpu-output'))
    panel = {}
    by_suite = {pair: defaultdict(Counter) for pair in pairs}
    for pair in pairs:
        panel[pair] = {}
        for suite in SUITES:
            rows = {int(f.stem): read(f) for f in (root/pair/suite).glob('*.json') if int(f.stem) < 24}
            excluded = {tuple(r['timing_shard']) for r in rows.values()
                        if 'timing_shard' in r and request_thermal_status(r) != 'clear'}
            rows = {i: r for i, r in rows.items() if 'timing_shard' in r and tuple(r['timing_shard']) not in excluded}
            for index, row in rows.items():
                seconds = {}
                for budget in BUDGETS:
                    if not full_timing_record(row, budget):
                        continue
                    seconds[budget] = median(r['request_seconds'] for r in row['arms'][budget])
                    seconds['seq:' + budget] = median(r['request_seconds'] for r in row['arms']['sequential'])
                by_suite[pair][suite].update(seconds)
                if all(b in seconds for b in BUDGETS):
                    panel[pair][suite,index] = seconds
    common = set.intersection(*(set(rows) for rows in panel.values()))
    totals = {pair: Counter() for pair in pairs}
    for pair in pairs:
        for key in sorted(common):
            totals[pair].update(panel[pair][key])
    return totals, sorted(common), by_suite


def winner(seconds):
    if not seconds:
        return ["—", "—"]
    ratios = {b: seconds.get('seq:' + b, seconds.get('sequential')) / seconds[b] for b in BUDGETS if seconds[b] > 0}
    if not ratios:
        return ["—", "—"]
    budget = max(ratios, key=ratios.get)
    return [budget, f"{ratios[budget]:.3f}×"]


def suite_tables(pairs, single, dual):
    """Render the winning speedup and budget for each pair, suite and GPU count."""
    lines = ["", "### Best budget by model and suite", "",
             "Each cell shows **speedup (rejection + bonus budget)** over the stock sequential baseline. "
             "Two-H200 cells use the thermally screened first 24 prompts per suite with three timed measurements per arm."]
    for title, measurements in (("1 H200", single), ("2 H200s", dual)):
        lines.extend(["", f"#### {title}", "",
                      "| Model pair | " + " | ".join(SUITE_NAMES[s] for s in SUITES) + " |",
                      "|---|" + "---:|" * len(SUITES)])
        for pair in pairs:
            cells = [pair]
            for suite in SUITES:
                budget, speedup = winner(measurements[pair].get(suite))
                cells.append(f"{speedup} ({budget})" if budget != "—" else "—")
            lines.append("| " + " | ".join(cells) + " |")
    return lines


def refresh(table_only=False):
    """Render the conference table and its budget-selection note."""
    pairs = list(read(MODEL_PRESETS))
    single = one_gpu(pairs)
    dual, common, by_suite = two_gpu(pairs)
    shared_suites = ", ".join(SUITE_NAMES[s] for s in SUITES if any(k[0] == s for k in common))
    single_scope = ("all seven benchmarks" if all(set(single[pair]) == set(SUITES) for pair in pairs)
                    else "the benchmarks with a measured result for that pair")
    lines = [
        "The pooled budget maximizes measured speedup. Comparisons take the median of three timed readings for each prompt and arm. Speedup divides summed sequential "
        "seconds by summed parallel seconds on the same requests.",
        "",
        f"Each 1-H200 row pools {single_scope}. "
        f"The 2-H200 summary uses {len(common)} matched prompts shared by every model pair. Contributing suites: {shared_suites or 'none'}.",
        "",
        "| Model pair | 1 H200 budget | Speedup | 2 H200 budget | Speedup |",
        "|---|---:|---:|---:|---:|",
    ]
    for pair in pairs:
        combined = sum(single[pair].values(), Counter())
        cells = [pair, *winner(combined), *winner(dual[pair])]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(suite_tables(pairs, single, by_suite))
    if table_only:
        print('\n'.join(lines))
        return
    write_text(REPORTS/'best_budgets.md', '\n'.join(lines)+'\n')
    note = ['## Budget selection', '',
            'The conference two-H200 suite winners use the screened first-24 table. Its pooled winners use prompts retained for all six budgets and all seven pairs. The grid tables in this report use each arm’s per-prompt median over three timed repeats. Compare budgets within a model pair and suite on the same prompt indices.']
    publish_section(REPORTS/'two_gpu.md', 'Two-GPU results', 'budget-method', '\n'.join(note))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="report", required=True)
    actions.add_parser("serving")
    actions.add_parser("coverage")
    dual = actions.add_parser("two-gpu")
    dual.add_argument("--pre24", action="store_true")
    best = actions.add_parser("best-budgets")
    best.add_argument("--table-only", action="store_true")
    args = parser.parse_args()
    if args.report == "serving":
        serving_report()
    elif args.report == "coverage":
        coverage_report()
    elif args.report == "two-gpu":
        two_gpu_report(args.pre24)
    else:
        refresh(table_only=args.table_only)
