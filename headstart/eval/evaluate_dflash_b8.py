"""Compare the initial and fine-tuned DFlash weights at block size eight."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from headstart.checkpoint_io import file_sha256, write as write_json
from headstart.training.common import configure_stable_numerics, load_target
from headstart.training.finetune_dflash_b8 import native, prompts
from headstart.training.profiled_generation import dflash_generate_profiled


def tau_counts(cycles):
    retained = [c for c in cycles if c['verify_size'] == 8 and c['produced'] == c['accepted_drafts'] + 1]
    return dict(produced=sum(c['produced'] for c in retained), cycles=len(retained))


def summarize(records):
    totals = defaultdict(lambda: dict(produced=0, cycles=0, prompts=0))
    for record in records:
        for method in ('baseline', 'block8 dflash'):
            group = totals[(record['source'], method)]
            group['prompts'] += 1
            for key in ('produced', 'cycles'):
                group[key] += record[method][key]
    return {f'{source}/{method}': dict(values, tau=values['produced'] / values['cycles'] if values['cycles'] else None)
            for (source, method), values in totals.items()}


@torch.inference_mode()
def evaluate(run, config, limit=0):
    checkpoint = run / f"checkpoint-{config['steps']:07d}"
    if not (run / 'TRAINING_DONE.json').exists():
        raise ValueError('Exactly 100 training steps must finish before evaluation')
    target, stops = load_target(config['model'])
    baseline, candidate = native(config['dflash']).eval(), native(checkpoint).eval()
    baseline.requires_grad_(False)
    candidate.requires_grad_(False)
    rows = list(prompts(config['benchmark']))
    if limit:
        rows = rows[:limit]
    journal = run / ('smoke-evaluation.jsonl' if limit else 'evaluation.jsonl')
    records = [json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    done = {row['prompt_hash'] for row in records}
    for row in rows:
        if row['prompt_hash'] in done:
            continue
        ids = torch.tensor([row['input_ids']], device='cuda')
        record = dict(prompt_hash=row['prompt_hash'], source=row['source'])
        outputs = []
        for name, model in (('baseline', baseline), ('block8 dflash', candidate)):
            result = dflash_generate_profiled(model, target, ids, config['eval_max_new'] if not limit else 128,
                                             stops, block_size=8, full_terminal_blocks=True)
            record[name] = dict(tau_counts(result.cycles), output_tokens=result.num_output_tokens,
                                output_ids=result.output_ids[0, ids.shape[1]:].tolist())
            outputs.append(record[name]['output_ids'])
        record['exact_match'] = outputs[0] == outputs[1]
        with journal.open('a') as stream:
            stream.write(json.dumps(record) + '\n')
            stream.flush()
        records.append(record)
        if len(records) % 10 == 0:
            print(json.dumps(dict(evaluated=len(records), total=len(rows), summary=summarize(records))), flush=True)
    summary = summarize(records)
    base_tau = summary.get('gsm8k/baseline', {}).get('tau')
    new_tau = summary.get('gsm8k/block8 dflash', {}).get('tau')
    report = dict(name=config['name'], steps=config['steps'], block_size=8,
                  checkpoint=str(checkpoint), summary=summary, prompts=len(records),
                  exact_output_mismatches=sum(not r['exact_match'] for r in records),
                  tau_filter='verify_size == 8 and produced == accepted_drafts + 1',
                  gsm8k_tau_delta=new_tau - base_tau if None not in (new_tau, base_tau) else None,
                  evaluation_complete=True, smoke=bool(limit))
    write_json(run / ('smoke-result.json' if limit else 'result.json'), report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true', help='Evaluate two prompts with a 128-token cap')
    args = parser.parse_args()
    run = args.run.resolve()
    config = json.loads((run / 'config.json').read_text())
    if file_sha256(config['benchmark']) != config['benchmark_sha256']:
        parser.error('Evaluation prompts changed after training')
    if not torch.cuda.is_available():
        parser.error('Evaluation requires a CUDA GPU')
    configure_stable_numerics()
    evaluate(run, config, limit=2 if args.smoke else 0)


if __name__ == '__main__':
    main()
