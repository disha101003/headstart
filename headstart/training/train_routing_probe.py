"""Fit a routing probe on native trajectories and select it by development coverage."""
import argparse
from functools import partial
import math
from headstart.eval.campaign import BONUS_VOCABULARY
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from headstart.checkpoint_io import file_sha256


def initialize_probe(width, positions, calibration, seed):
    """Initialize both rank-256 projections and all routing and calibration parameters."""
    rank = 256
    rng = torch.Generator(device="cpu").manual_seed(seed)
    base = {
        "probe_down.weight": torch.empty(rank, width).uniform_(-1 / math.sqrt(width), 1 / math.sqrt(width), generator=rng),
        "probe_up.weight": torch.empty(width, rank).uniform_(-1 / math.sqrt(rank), 1 / math.sqrt(rank), generator=rng),
        "probe_bias": torch.zeros(()),
        "fuse_w1": torch.ones(()),
        "fuse_w2": torch.zeros(3),
        "fuse_b": torch.zeros(()),
    }
    head = {"w": torch.zeros(width), "alpha": torch.ones(())}
    if calibration == "confidence":
        head["gap_weight"] = torch.zeros(())
    elif calibration == "position":
        head["position_weight"] = torch.zeros(positions)
    elif calibration != "combined":
        raise ValueError(f"Unknown calibration architecture {calibration}")
    return base, head


def fit_study(args):
    """Train a study pair on training prompts and select its best development checkpoint."""
    from headstart.eval.probe_trajectories import probe_inputs, trajectory_models
    sweep, selector, spec, rows, out = probe_inputs(args.pair, ("train", "development"))
    if out.exists():
        raise FileExistsError(f"Use a fresh study workspace for fitting: {out}")
    sweep.PLAN.update(train_cap=128, steps=args.steps, shards=1)
    loaded = trajectory_models(sweep, spec)
    width = loaded[0].get_input_embeddings().weight.shape[1]
    positions = spec["block_size"] - 1
    calibration = spec["head"]["selected"]
    base, head = initialize_probe(width, positions, calibration, sweep.PLAN["seed"])
    details = dict(initialization="from-scratch", steps=args.steps, seed=sweep.PLAN["seed"])
    if args.init_probe:
        state = torch.load(args.init_probe, map_location="cpu", weights_only=True)
        loaded_base, loaded_head = state["base"], state["head"]
        if (loaded_head["tap"], loaded_head["positions"], loaded_head["selected"], loaded_head["margin_count"]) != (
                spec["layer"], positions, calibration, spec["margin_count"]):
            raise ValueError("Initial probe architecture differs from this pair")
        if loaded_head["probe_fingerprint"] != sweep.probe_fingerprint(loaded_base):
            raise ValueError("Initial probe fingerprint mismatch")
        for expected, saved in ((base, loaded_base), (head, loaded_head)):
            if any(key not in saved or saved[key].shape != value.shape for key, value in expected.items()):
                raise ValueError("Initial probe has incompatible tensor shapes")
        base, head = loaded_base, loaded_head
        details.update(initialization="checkpoint", initial_sha256=file_sha256(args.init_probe))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temporary:
        stage = Path(temporary) / args.pair
        stage.mkdir()
        prior = BONUS_VOCABULARY
        sweep.fit(stage, spec, rows, loaded, base, head, selector_fit=partial(selector.fit, prior_path=prior))
        sweep.save(stage / "training.json", details)
        stage.rename(out)


# ============================================================================
# Command line
# ============================================================================


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('fit', help='fit a routing probe on native study trajectories')
    p.add_argument('pair')
    p.add_argument('--steps', type=int, default=1000)
    init = p.add_mutually_exclusive_group()
    init.add_argument('--from-scratch', action='store_true', help='initialize fresh routing and calibration weights (default)')
    init.add_argument('--init-probe', type=Path, help='initialize from a compatible fitted study bundle')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    fit_study(args)


if __name__ == '__main__':
    main()
