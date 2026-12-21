"""Fit a linear correction from available verifier states to a later context tap."""

import argparse
import hashlib
import json
from pathlib import Path


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prompt", "generated", "verified"))
    parser.add_argument("--model", required=True, help="Verifier checkpoint directory or model ID")
    parser.add_argument("--source-layer", type=int, required=True)
    parser.add_argument("--target-layer", type=int, required=True)
    parser.add_argument("--history-layers", type=int, nargs="+", default=[],
                        help="Earlier hidden-state indices, newest first")
    parser.add_argument("--pre-mlp", action="store_true", help="Read the source immediately before its MLP")
    parser.add_argument("--prompts", type=Path, help="Training prompt JSONL for prompt/generated modes")
    parser.add_argument("--exclude", type=Path, nargs="+", required=True,
                        help="Evaluation prompt JSONLs to exclude by hash or token sequence")
    parser.add_argument("--calibration-dir", type=Path, help="Verified requests and collector samples")
    parser.add_argument("--native-taps", type=int, nargs="+", help="Verifier taps in the deployed drafter configuration")
    parser.add_argument("--model-pair", help="Pair identifier recorded with verified fits")
    parser.add_argument("--probe-layer", type=int, help="Routing layer recorded with verified fits")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.mode == "verified" and args.calibration_dir is None:
        parser.error("verified mode requires --calibration-dir")
    if args.mode != "verified" and args.prompts is None:
        parser.error("prompt and generated modes require --prompts")
    layers = [args.target_layer, args.source_layer, *args.history_layers]
    if layers[-1] < 0 or any(a <= b for a, b in zip(layers, layers[1:])):
        parser.error("target, source and history layers must be distinct and strictly descending")
    if args.pre_mlp and args.source_layer == 0:
        parser.error("the embedding output has no MLP")
    if args.mode == "verified":
        if not args.native_taps or not args.model_pair or args.probe_layer is None:
            parser.error("verified mode requires --native-taps, --model-pair and --probe-layer")
        if args.native_taps[-1] != args.target_layer or args.history_layers != list(reversed(args.native_taps[:-1]))[:len(args.history_layers)]:
            parser.error("verified layers must match the final tap and preceding history of the drafter")
    if args.output.exists():
        parser.error("--output must be a new directory")
    return args


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def selected_prompts(args):
    """Retain the original hash split, deduplication and prompt limits."""
    hashes, tokens = set(), set()
    for path in args.exclude:
        for row in records(path):
            if "prompt_hash" not in row and "input_ids" not in row:
                raise ValueError(f"{path} needs prompt_hash or input_ids for exclusion")
            if "prompt_hash" in row:
                hashes.add(row["prompt_hash"])
            if "input_ids" in row:
                tokens.add(tuple(row["input_ids"]))
    groups = {"train": [], "validation": []}
    if args.mode == "verified":
        sample_file, = (args.calibration_dir / "collector").rglob("samples.jsonl")
        samples = {r["prompt_hash"]: r["output_ids"] for r in records(sample_file)}
        requests = list(records(args.calibration_dir / "requests.jsonl"))
        if len(requests) != 240 or len(samples) != 240 or {r["prompt_hash"] for r in requests} != samples.keys():
            raise ValueError("Expected 240 unique requests with matching verified completions")
        for row in requests:
            ids, key = row["input_ids"], row["prompt_hash"]
            if key in hashes or tuple(ids) in tokens:
                raise ValueError(f"Verified calibration overlaps evaluation at {key}")
            groups[row["benchmark_split"]].append((ids, samples[key]))
        return groups
    limit, validation, max_length = (1024, 128, 1024) if args.mode == "prompt" else (768, 96, 768)
    for row in records(args.prompts):
        ids, key = row["input_ids"], row["prompt_hash"]
        if row["split"] != "train" or key in hashes or tuple(ids) in tokens or not 24 <= len(ids) <= max_length:
            continue
        hashes.add(key)
        split = "validation" if int(key[:4], 16) % 9 == 0 else "train"
        if len(groups[split]) < (validation if split == "validation" else limit):
            groups[split].append(ids)
        if len(groups["train"]) == limit and len(groups["validation"]) == validation:
            return groups
    raise ValueError("Insufficient disjoint training or validation prompts")


def batches(torch, model, prompts, mode):
    """Yield input IDs, attention mask, optional positions and the rows to fit."""
    batch_size = {"prompt": 8, "generated": 16, "verified": 1}[mode]
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start:start + batch_size]
        if mode == "verified":
            prefix, completion = batch[0]
            ids = torch.tensor([prefix + completion], device=model.device)
            yield ids, None, None, (slice(None), slice(len(prefix), None))
            continue
        width = max(map(len, batch))
        ids = torch.zeros(len(batch), width, dtype=torch.long, device=model.device)
        mask = torch.zeros_like(ids)
        for index, seq in enumerate(batch):
            span = slice(-len(seq), None) if mode == "generated" else slice(len(seq))
            ids[index, span] = torch.tensor(seq, device=model.device)
            mask[index, span] = 1
        if mode == "prompt":
            yield ids, mask, None, mask.bool() & (torch.arange(width, device=model.device) >= 6)
            continue
        new = model.generate(ids, attention_mask=mask, max_new_tokens=64, do_sample=False,
                             pad_token_id=0, use_cache=True)[:, width:]
        eos = torch.as_tensor(model.generation_config.eos_token_id, device=model.device).reshape(-1)
        valid = new.ne(0) & torch.isin(new, eos).cumsum(1).eq(0)
        keep = torch.cat((mask, valid.long()), dim=1)
        selected = torch.cat((torch.zeros_like(mask, dtype=torch.bool), valid), dim=1)
        yield torch.cat((ids, new), dim=1), keep, (keep.cumsum(1) - 1).clamp_min(0), selected


def statistics(torch, model, args, prompts):
    width = model.config.hidden_size
    features = (1 + len(args.history_layers)) * width
    gram = torch.zeros(features, features, dtype=torch.float64, device=model.device)
    cross = gram.new_zeros(features, width)
    energy = gram.new_zeros(())
    rows = 0
    captured = {}

    def capture(module, inputs):
        captured["source"] = inputs[0]

    for ids, mask, positions, selected in batches(torch, model, prompts, args.mode):
        hook = None
        if args.pre_mlp:
            layer = model.model.layers[args.source_layer - 1]
            hook = layer.post_attention_layernorm.register_forward_pre_hook(capture)
        try:
            states = model.model(ids, attention_mask=mask, position_ids=positions,
                                 output_hidden_states=True, use_cache=False).hidden_states
        finally:
            if hook is not None:
                hook.remove()
        dtype = torch.float64 if args.mode == "prompt" else torch.float32
        now = captured.pop("source", states[args.source_layer])[selected].to(dtype)
        previous = now
        parts = [now]
        for layer in args.history_layers:
            earlier = states[layer][selected].to(dtype)
            parts.append(previous - earlier)
            previous = earlier
        scale = 1 if args.mode == "prompt" else now.square().mean(-1, keepdim=True).clamp_min(1e-6).rsqrt()
        x = (torch.cat(parts, dim=-1) * scale).reshape(-1, features).double()
        y = ((states[args.target_layer][selected].to(dtype) - now) * scale).reshape(-1, width).double()
        gram.addmm_(x.T, x)
        cross.addmm_(x.T, y)
        energy += y.square().sum()
        rows += len(y)
        del states
    return gram, cross, energy, rows


def solve(torch, train, validation, penalties):
    gram, cross, _, _ = train
    valid, expected, energy, _ = validation
    width = cross.shape[1]
    diagonal = gram.diagonal().reshape(-1, width).mean(1).repeat_interleave(width)
    best, weights, losses = 1., None, {}
    for penalty in penalties:
        regularized = gram.clone()
        regularized.diagonal().add_(diagonal * penalty)
        fit = torch.cholesky_solve(cross, torch.linalg.cholesky(regularized))
        loss = float((energy + (fit * (valid @ fit - 2 * expected)).sum()) / energy)
        losses[penalty] = loss
        if loss < best:
            best, weights = loss, fit.float().cpu()
    if weights is None:
        raise ValueError(f"No fit improved on the source state: {losses}")
    return weights, losses


def main():
    args = arguments()
    import torch
    from transformers import AutoModelForCausalLM

    groups = selected_prompts(args)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").eval().cuda()
    if args.target_layer > len(model.model.layers):
        raise ValueError("Target layer exceeds verifier depth")
    with torch.inference_mode():
        train, validation = (statistics(torch, model, args, groups[k]) for k in ("train", "validation"))
        minimum = {"prompt": (1, 1), "generated": (12000, 1200), "verified": (8000, 1500)}[args.mode]
        if train[-1] < minimum[0] or validation[-1] < minimum[1]:
            raise ValueError("Insufficient calibration token rows")
        penalties = {"prompt": (.01, .1, 1.), "generated": (.01, .1, .5, 1.),
                     "verified": (.025, .1, .4, 1.)}[args.mode]
        weights, losses = solve(torch, train, validation, penalties)
    args.output.mkdir(parents=True)
    filename = f"tap-{args.source_layer}.pt" if args.mode == "verified" else "shift.pt"
    checkpoint = args.output / filename
    torch.save(weights, checkpoint)
    metrics = dict(mode=args.mode, model=args.model, source_layer=args.source_layer, target_layer=args.target_layer,
                   taps=[args.source_layer, *args.history_layers], pre_mlp=args.pre_mlp,
                   train_prompts=len(groups["train"]), validation_prompts=len(groups["validation"]),
                   train_rows=train[-1], validation_rows=validation[-1], relative_residual_mse=losses,
                   sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    layers = metrics["taps"]
    metrics["basis"] = [f"h{layers[0]}"] + [f"h{a}-h{b}" for a, b in zip(layers, layers[1:])]
    metrics["prediction_tap"] = args.source_layer
    if args.mode == "verified":
        metrics.update(model_pair=args.model_pair, probe=args.probe_layer, native_taps=args.native_taps,
                       context_point="pre_mlp" if args.pre_mlp else "layer_output", feature_count=len(layers),
                       source=args.calibration_dir.name, calibration_rows="verified generated tokens",
                       rows=dict(train=train[-1], validation=validation[-1]),
                       estimates={args.source_layer: dict(relative_residual_mse=min(losses.values()),
                                                          by_ridge=losses, sha256=metrics["sha256"])})
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
