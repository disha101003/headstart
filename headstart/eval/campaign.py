"""Repository inputs and output locations shared by experiment workers."""
import json
import os
from pathlib import Path

from headstart.checkpoint_io import checkpoint_hashes, write_text_atomic as write_text

REPOSITORY = Path(__file__).resolve().parents[2]
CONFIGS = REPOSITORY / 'configs'
MODEL_PRESETS = CONFIGS / 'model_pairs.json'
BONUS_VOCABULARY = CONFIGS / 'bonus_vocabulary.json'
CHECKPOINTS = Path(os.environ.get('HEADSTART_CHECKPOINTS', REPOSITORY / 'checkpoints'))
CAMPAIGN_DIR = Path(os.environ.get('H200_SWEEP_ROOT', REPOSITORY / 'runs'))
ENGINE_DIR = Path(os.environ.get('H200_OVERLAP_STUDY', CHECKPOINTS / 'context'))
REPORTS = Path(os.environ.get('HEADSTART_REPORTS', REPOSITORY / 'results'))
SUITES = ('gsm8k', 'humaneval', 'math500', 'aime25', 'mbpp', 'lcb', 'mtbench')
# Input order is part of the combined benchmark digest.
BENCHMARK_ORDER = ('gsm8k', 'humaneval', 'math500', 'aime25', 'mbpp', 'mtbench', 'lcb')
# 'K+J' means K rejection branches and J bonus branches.
BUDGETS = ('4+4', '4+8', '8+4', '8+8', '12+4', '12+8')


def probe_directory(pair):
    bundle = CHECKPOINTS / 'probes' / pair
    if 'HEADSTART_CHECKPOINTS' in os.environ and bundle.is_dir():
        return bundle
    return CAMPAIGN_DIR / 'probes' / pair


def context_fit(fit_id):
    return read(CONFIGS / 'context_fits.json')[fit_id]


def calibration_id(pair, tap):
    """Select the unique calibration for a verifier size and prediction layer."""
    size = pair.split('-')[0]
    matches = []
    for fit_id, fit in read(CONFIGS / 'context_fits.json').items():
        if 'estimates' in fit:
            if fit['model_pair'].split('-')[0] == size and str(tap) in fit['estimates']:
                matches.append(fit_id)
        elif fit['verifier'] == size and fit['prediction_tap'] == tap:
            matches.append(fit_id)
    if len(matches) != 1:
        raise ValueError(f'Expected one calibration for {size} H{tap}, found {matches}')
    return matches[0]


def model_plan():
    """Resolve the published pair settings against the mounted checkpoint layout."""
    hashes = checkpoint_hashes(CHECKPOINTS)
    targets, layers, pairs = {}, {}, {}
    for pair, preset in read(MODEL_PRESETS).items():
        size = pair.split('-')[0]
        target = str(CHECKPOINTS / preset['target'])
        targets[size] = target
        layers[pair] = preset['layer']
        native = str(CHECKPOINTS / preset['native'])
        bonus = f'pairs/{pair}/bonus.pt'
        spec = dict(name=pair, layout=preset['layout'], block_size=preset['block_size'],
                    layer=layers[pair], target=target, draft=native)
        pairs[pair] = dict(spec=spec, native=native,
                           variant=preset['variant'], context_tap=preset['context_tap'],
                           native_hashes={name: hashes[preset['native'] + '/' + name]
                                          for name in ('config.json', 'model.safetensors')
                                          if preset['native'] + '/' + name in hashes},
                           bonus=dict(path=str(CHECKPOINTS / bonus), sha256=hashes.get(bonus),
                                      rank=64, step=preset['bonus_step']))
    return dict(pairs=pairs, targets=targets, probe_layers=layers, budgets=list(BUDGETS),
                capacity={size: 2048 for size in targets}, windows={size: [] for size in targets},
                controls=['ar-plain', 'sequential-plain'], max_new=2048, repeats=3, shards=1)


def probe_spec(pair):
    """Use the same native drafter for trajectory capture and evaluation."""
    spec = model_plan()['pairs'][pair]['spec']
    probe = read(MODEL_PRESETS)[pair]['probe']
    spec.update(layers=[spec['layer']], lr=probe['lr'], margin_count=probe['margin_count'],
                head={'selected': probe['calibration']})
    return spec


def stock_manifest(pair):
    cfg = model_plan()['pairs'][pair]
    return dict(graph_policy='fixed-2048', candidates=read(MODEL_PRESETS)[pair]['candidates'],
                source_plan=dict(pair=pair, graph_policy='fixed-2048',
                                 native_checkpoint=cfg['native']))


def benchmark_rows():
    """Load suite records in the order used by the single-GPU evaluation."""
    return [row for suite in BENCHMARK_ORDER
            for row in rows(REPOSITORY / 'data/suites' / f'{suite}.jsonl')]


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def save(path, value):
    write_text(path, json.dumps(value, indent=2))


def publish_section(path, title, key, markdown):
    """Atomically refresh one generated section, preserving the report's other evidence."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        start, end = f'<!-- {key} -->', f'<!-- /{key} -->'
        document = path.read_text() if path.exists() else f'# {title}\n'
        block = f'{start}\n\n{markdown.strip()}\n\n{end}'
        if start in document:
            before, rest = document.split(start, 1)
            _, after = rest.split(end, 1)
            document = before + block + after
        else:
            document = document.rstrip() + '\n\n' + block + '\n'
        write_text(path, document)
    finally:
        os.close(fd)
