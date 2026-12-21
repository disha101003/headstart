"""Fine-tune the Qwen3-4B DFlash drafter with seven masked positions per anchor."""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import random
import tempfile
import time

import torch
import torch.nn.functional as F

from headstart.checkpoint_io import file_sha256, write as write_json
from headstart.eval.campaign import REPOSITORY, SUITES
from headstart.training.common import bucket_kl, compress_distribution, configure_stable_numerics, load_target
from headstart.training.profiled_generation import dflash_generate_profiled
from headstart.vendor.dflash.model import DFlashDraftModel, extract_context_feature, _raw_input_embeddings


TRAINING_SOURCES = {'codealpaca', 'nemotron-chat', 'nemotron-code', 'nemotron-math', 'nemotron-stem'}


def weighted(values, mask):
    positions = torch.arange(values.shape[-1], device=values.device)
    weights = torch.exp(-positions / 4.0) * mask
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def prompts(path):
    with Path(path).open() as stream:
        for line in stream:
            row = json.loads(line)
            if not row['input_ids'] or not row['prompt_hash'] or not row['source']:
                raise ValueError(f"Invalid prompt in {path}")
            yield row


def training_rows(config, consumed):
    """Exclude benchmark IDs and token sequences, then shuffle once per epoch."""
    benchmarks = {REPOSITORY / 'data/suites' / f'{suite}.jsonl' for suite in SUITES}
    benchmarks.add(Path(config['benchmark']).resolve())
    seen_ids, seen_tokens = set(), set()
    for path in benchmarks:
        for row in prompts(path):
            seen_ids.add(row['prompt_hash'])
            seen_tokens.add(tuple(row['input_ids']))
    rows = []
    for row in prompts(config['data']):
        if row.get('split', 'train') != 'train' or row['source'] not in TRAINING_SOURCES:
            continue
        if len(row['input_ids']) > 1024:
            continue
        tokens = tuple(row['input_ids'])
        if row['prompt_hash'] in seen_ids or tokens in seen_tokens:
            continue
        rows.append(row)
        seen_ids.add(row['prompt_hash'])
        seen_tokens.add(tokens)
    if not rows:
        raise ValueError('No eligible training prompts after filtering')
    epoch, offset = divmod(consumed, len(rows))
    while True:
        order = list(range(len(rows)))
        random.Random(config['seed'] + epoch).shuffle(order)
        for index in order[offset:]:
            yield rows[index]
        epoch += 1
        offset = 0


def native(path):
    model = DFlashDraftModel.from_pretrained(path, attn_implementation='sdpa',
                                             dtype=torch.bfloat16).cuda()
    model.block_size = model.config.block_size = 8
    model.config.dflash_config['block_size'] = 8
    return model


def block_inputs(model, target, example, anchors):
    """Each row sees only its confirmed prefix and anchor + seven MASK tokens."""
    device = next(model.parameters()).device
    anchors = torch.tensor(anchors, device=device)
    ids, features = example['ids'].to(device), example['features'].to(device)
    width = int(anchors.max())
    context_positions = torch.arange(width, device=device)[None].expand(len(anchors), -1)
    valid = context_positions < anchors[:, None]
    context = features[:, :width].expand(len(anchors), -1, -1)
    context = context.masked_fill(~valid[..., None], 0)
    tokens = torch.full((len(anchors), 8), model.mask_token_id, device=device, dtype=torch.long)
    tokens[:, 0] = ids[0, anchors]
    positions = torch.cat([context_positions, anchors[:, None] + torch.arange(8, device=device)], 1)
    attention = torch.cat([valid, torch.ones_like(tokens, dtype=torch.bool)], 1)[:, None, None, :]
    with torch.no_grad():
        noise = _raw_input_embeddings(target, tokens, 1.0)
    label_positions = anchors[:, None] + torch.arange(1, 8, device=device)
    labels = ids[0, label_positions.clamp_max(ids.shape[1] - 1)]
    labels = labels.masked_fill(label_positions >= ids.shape[1], -100)
    return dict(target_hidden=context, noise_embedding=noise, position_ids=positions,
                attention_mask=attention, use_cache=False), labels, label_positions


@torch.no_grad()
def collect(model, target, stops, row, max_new):
    model.eval()
    ids = torch.tensor([row['input_ids']], device='cuda')
    result = dflash_generate_profiled(model, target, ids, max_new, stops, block_size=8,
                                     full_terminal_blocks=True)
    # Clone outside inference mode: these tensors will feed autograd later.
    output_ids = result.output_ids.clone()
    anchors = [c['start'] for c in result.cycles if c['start'] + 1 < output_ids.shape[1]]
    if not anchors:
        return None
    output = target.model(output_ids, use_cache=False, output_hidden_states=True)
    return dict(ids=output_ids.cpu(),
                features=extract_context_feature(output.hidden_states, model.target_layer_ids).cpu(),
                final=output.last_hidden_state.cpu(), anchors=anchors, teacher_cache={},
                prompt_hash=row['prompt_hash'], source=row['source'])


def teacher_batch(target, example, anchors, label_positions):
    cache = example['teacher_cache']
    missing = sorted(set(anchors) - cache.keys())
    if missing:
        with torch.no_grad():
            positions = torch.tensor(missing)[:, None] + torch.arange(7)[None]
            positions.clamp_max_(example['final'].shape[1] - 1)
            hidden = example['final'][0, positions].to(target.device)
            compressed = compress_distribution(target.lm_head(hidden))
            for index, anchor in enumerate(missing):
                cache[anchor] = {k: v[index].cpu() for k, v in compressed.items()}
    return {k: torch.stack([cache[a][k] for a in anchors]).to(label_positions.device)
            for k in cache[anchors[0]]}


def save_training(run, model, optimizer, masters, replay, step, consumed):
    checkpoint = run / f'checkpoint-{step:07d}'
    partial = Path(tempfile.mkdtemp(dir=run, prefix='.saving-'))
    model.save_pretrained(partial)
    torch.save(dict(step=step, consumed=consumed, optimizer=optimizer.state_dict(),
                    masters=[p.detach().cpu() for p in masters], replay=list(replay),
                    random=random.getstate(), torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state_all()), partial / 'training_state.pt')
    partial.rename(checkpoint)
    return checkpoint


def train(run, config, max_seconds):
    started = time.monotonic()
    saved = sorted(run.glob('checkpoint-' + '[0-9]' * 7))
    latest = None
    if saved:
        latest = dict(step=int(saved[-1].name.split('-')[1]), checkpoint=str(saved[-1]))
    if latest and latest['step'] == config['steps']:
        write_json(run / 'TRAINING_DONE.json', latest)
        return True
    random.seed(config['seed'])
    torch.manual_seed(config['seed'])
    target, stops = load_target(config['model'])
    model = native(latest['checkpoint'] if latest else config['dflash'])
    model.requires_grad_(True)
    parameters = list(model.parameters())
    # FP32 master weights and Adam moments preserve updates smaller than a BF16 ULP.
    masters = [torch.nn.Parameter(p.detach().float()) for p in parameters]
    optimizer = torch.optim.AdamW(masters, lr=config['lr'], weight_decay=0.01)
    replay = deque(maxlen=16)
    step = consumed = 0
    if latest:
        state = torch.load(Path(latest['checkpoint']) / 'training_state.pt', weights_only=True, map_location='cpu')
        with torch.no_grad():
            for master, value in zip(masters, state['masters']):
                master.copy_(value)
        optimizer.load_state_dict(state['optimizer'])
        replay.extend(state['replay'])
        step, consumed = state['step'], state['consumed']
        random.setstate(state['random'])
        torch.set_rng_state(state['torch'])
        torch.cuda.set_rng_state_all(state['cuda'])
        del state
    reader = training_rows(config, consumed)
    skipped = 0
    while step < config['steps']:
        row = next(reader)
        consumed += 1
        example = collect(model, target, stops, row, config['train_max_new'])
        if example is None:
            skipped += 1
            if skipped >= 100:
                raise RuntimeError('100 consecutive prompts yielded no training anchors')
            continue
        skipped = 0
        replay.append(example)
        model.train()
        model.zero_grad(set_to_none=True)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        # Half newest on-policy response, half bounded replay; all blocks are native.
        batches = config['blocks'] // config['microbatch']
        for batch in range(batches):
            example = replay[-1] if batch % 2 == 0 else random.choice(replay)
            anchors = random.choices(example['anchors'], k=config['microbatch'])
            inputs, labels, positions = block_inputs(model, target, example, anchors)
            teacher = teacher_batch(target, example, anchors, positions)
            logits = model.compute_logits(model(**inputs)[:, 1:], target.lm_head)
            ce = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(),
                                 reduction='none', ignore_index=-100).reshape_as(labels)
            valid = labels != -100
            loss = weighted(ce, valid) + weighted(bucket_kl(logits, teacher), valid)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite native training loss')
            (loss / batches).backward()
            losses.append(loss.detach())
        for parameter, master in zip(parameters, masters):
            master.grad = parameter.grad.float() if parameter.grad is not None else None
        norm = torch.nn.utils.clip_grad_norm_(masters, 1.0, error_if_nonfinite=True)
        step += 1
        lr = config['lr'] * min(step / 5, 1.0) * (0.1 + 0.9 * (1 + math.cos(math.pi * step / config['steps'])) / 2)
        for group in optimizer.param_groups:
            group['lr'] = lr
        optimizer.step()
        with torch.no_grad():
            for parameter, master in zip(parameters, masters):
                parameter.copy_(master)
        event = dict(step=step, loss=torch.stack(losses).mean().item(), grad_norm=float(norm),
                     lr=lr, consumed=consumed, prompt_hash=row['prompt_hash'],
                     elapsed_seconds=time.monotonic() - started)
        with (run / 'training.jsonl').open('a') as stream:
            stream.write(json.dumps(event) + '\n')
        print(json.dumps(event), flush=True)
        pause = time.monotonic() - started > max_seconds
        if step % 25 == 0 or step == config['steps'] or pause:
            save_training(run, model, optimizer, masters, replay, step, consumed)
        if pause and step < config['steps']:
            return False
    write_json(run / 'TRAINING_DONE.json', dict(name=config['name'], steps=step,
               checkpoint=str(run / f'checkpoint-{step:07d}')))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--checkpoint-dir', type=Path, default=REPOSITORY / 'checkpoints')
    parser.add_argument('--train-data', type=Path, default=REPOSITORY / 'data/probe/train.jsonl')
    parser.add_argument('--benchmark', type=Path, default=REPOSITORY / 'data/suites/gsm8k.jsonl')
    parser.add_argument('--max-seconds', type=int, default=None, help='Pause after an update and save progress')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('Training requires a CUDA GPU')
    root = args.checkpoint_dir.resolve() / 'upstream'
    config = dict(name='DFlash B8', steps=100, blocks=512, microbatch=8, lr=2e-5,
                  seed=45, train_max_new=512, eval_max_new=2048,
                  model=str(root / 'Qwen--Qwen3-4B'), dflash=str(root / 'z-lab--Qwen3-4B-DFlash-b16'),
                  data=str(args.train_data.resolve()), benchmark=str(args.benchmark.resolve()),
                  data_sha256=file_sha256(args.train_data), benchmark_sha256=file_sha256(args.benchmark))
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    path = run / 'config.json'
    if path.exists() and json.loads(path.read_text()) != config:
        parser.error('The saved configuration differs. Use a new run directory.')
    write_json(path, config)
    configure_stable_numerics()
    if not train(run, config, args.max_seconds if args.max_seconds is not None else math.inf):
        print('Checkpoint saved. Repeat the training command to resume.')


if __name__ == '__main__':
    main()
