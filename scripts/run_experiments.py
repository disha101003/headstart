"""Prepare a workspace from the repository and run its workers under Linux Bubblewrap."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from headstart.checkpoint_io import checkpoint_hashes, file_sha256

from headstart.eval.campaign import CONFIGS as INPUTS, MODEL_PRESETS, SUITES, probe_spec, read

PAIRS = tuple(read(MODEL_PRESETS))


def prepare(work):
    """Validate repository inputs and publish only schedules and output directories."""
    work.parent.mkdir(parents=True, exist_ok=True)
    if work.exists():
        raise FileExistsError(f"Choose a fresh workspace: {work}")
    for relative, expected in read(INPUTS / "prompt_hashes.json").items():
        path = REPO / relative
        if relative == "data/probe/heldout.jsonl" and not path.exists():
            continue  # The held-out split is private.
        if file_sha256(path) != expected:
            raise ValueError(f"Prompt data differs from its recorded digest: {relative}")
    presets = read(INPUTS / "two_gpu_suites.json")
    whole, grid = [], []
    if set(presets["suites"]) != set(SUITES):
        raise ValueError("Suite schedules and benchmark inputs disagree")
    for suite, profile in presets["suites"].items():
        with (REPO / "data/suites" / f"{suite}.jsonl").open() as stream:
            count = sum(1 for _ in stream)
        pairs = presets["profiles"][profile]
        if pairs.keys() != set(PAIRS):
            raise ValueError(f"Incomplete pair schedule for {suite}")
        for pair, task in pairs.items():
            opts = dict(presets["defaults"], **task["opts"], STOCK_PAIR=pair,
                        STOCK_SUITE=suite, STOCK_PROMPTS=str(count))
            whole.append({"opts": opts, "packet": task["packet"]})
            grid.append([pair, suite, 0, count])
    with tempfile.TemporaryDirectory(dir=work.parent) as temporary:
        stage = Path(temporary) / "study"
        stage.mkdir()
        for name in ("reports", "probes", "two-gpu-output", "cache", "weights"):
            (stage / name).mkdir()
        profile = [[pair, "gsm8k", 0, 24] for pair in PAIRS]
        for name, schedule in (("grid", grid), ("profile", profile), ("whole", whole)):
            (stage / f"{name}.json").write_text(json.dumps(schedule, indent=2) + "\n")
        stage.rename(work)


def command_for(args):
    """Use the original fit, timing, and aggregation entry points."""
    if args.action == "fit":
        worker = ["-m", "headstart.training.train_routing_probe", "fit", args.pair,
                  "--steps", str(args.steps or 1000)]
        if args.init_probe:
            return [*worker, "--init-probe", str(args.init_probe.resolve(strict=True))]
        return [*worker, "--from-scratch"]
    if args.action == "heldout":
        return ["-m", "headstart.eval.routing_coverage", "heldout", "--pair", args.pair]
    if args.action == "coverage":
        return ["-m", "headstart.eval.routing_coverage", "grid"]
    if args.action == "two-gpu":
        return ["-m", "headstart.eval.two_gpu.measure_requests"]
    if args.action == "best-budgets":
        return ["-m", "headstart.eval.benchmark_reports", "best-budgets", "--table-only"]
    if args.action == "two-report":
        return ["-m", "headstart.eval.benchmark_reports", "two-gpu"]
    if args.action == "one-report":
        return ["-m", "headstart.eval.benchmark_reports", "serving"]
    if args.action == "bonus":
        return ["-m", "headstart.eval.routing_coverage", "bonus"]
    return ["-m", "headstart.eval.serving_benchmark", args.action]


def verify_probes(directory, pairs):
    """Verify the deployed tensor bundle, selector and bonus shortlist for each pair."""
    pins = checkpoint_hashes(directory.parent)
    if not pins:
        raise SystemExit(f"Missing HEADSTART_SHA256SUMS or SHA256SUMS in {directory.parent}")
    for pair in pairs:
        fit = read(directory / pair / "fits.json")
        layer, = fit
        if layer != str(read(MODEL_PRESETS)[pair]["layer"]):
            raise ValueError(f"Unexpected probe layer for {pair}: {layer}")
        weights = f"H{layer}.pt"
        for name in ("fits.json", weights, "selector.json", "bonus-shortlist.json"):
            path = directory / pair / name
            if file_sha256(path) != pins[f"probes/{pair}/{name}"]:
                raise ValueError(f"{path} differs from the published {pair} fit")
        if fit[layer] != pins[f"probes/{pair}/{weights}"]:
            raise ValueError(f"{pair} has an inconsistent fit manifest")


MODEL_ACTIONS = {"fit", "heldout", "grid", "profile", "two-gpu", "coverage", "bonus"}
PROBE_ACTIONS = {"grid", "profile", "two-gpu", "coverage", "bonus"}


def probe_source(args, work, pair):
    if args.trained_probes:
        return args.trained_probes.expanduser().resolve()
    if (work / "probes" / pair / "fits.json").is_file():
        return work / "probes"
    return args.checkpoint_dir / "probes"


def checkpoint_layout():
    """Identify the published weights by paths relative to --checkpoint-dir."""
    paths = set()
    for pair, preset in read(MODEL_PRESETS).items():
        paths.update((preset["native"], preset["target"], f"pairs/{pair}/bonus.pt"))
        if preset["layout"] in ("fusion", "collected"):
            paths.add(preset["native"] + "/model.safetensors")
    for fit, spec in read(INPUTS / "context_fits.json").items():
        if "estimates" in spec:
            paths.update(f"context/pair-context-fit/{fit}/tap-{tap}.pt" for tap in spec["estimates"])
        else:
            paths.add(f"context/context-fit/{fit}/shift.pt")
    return paths


def checkpoint_sources(args):
    """Resolve checkpoint-relative paths and optional manifest aliases."""
    paths = checkpoint_layout()
    if args.checkpoints:
        local = args.checkpoint_dir / "manifest.json"
        aliases = read(local) if local.is_file() else {}
        sources = {aliases.get(k, {}).get("path", k): Path(v).expanduser()
                   for k, v in read(args.checkpoints).items()}
        unknown = sources.keys() - paths
        if unknown and not paths <= sources.keys():
            raise ValueError(f"Unknown checkpoint keys: {sorted(unknown)}")
        sources = {k: v for k, v in sources.items() if k in paths}
    else:
        sources = {key: args.checkpoint_dir / key for key in sorted(paths)}
    if args.action in ("fit", "heldout"):
        spec = probe_spec(args.pair)
        needed = {str(Path(spec[key]).relative_to(REPO / "checkpoints")) for key in ("draft", "target")}
        missing = needed - sources.keys()
        if missing:
            raise SystemExit("Missing drafter or verifier inputs: " + ", ".join(sorted(missing)))
        sources = {key: sources[key] for key in needed}
    for key, source in sources.items():
        if not source.exists():
            raise SystemExit(f"Missing checkpoint for {key}: {source}")
        yield key, source.resolve(strict=True)


def drafter_metadata():
    """Supply the native DFlash configurations used by both GPU modes."""
    configs = read(INPUTS / "drafter_configs.json")
    for preset in read(MODEL_PRESETS).values():
        if preset["layout"] in ("fusion", "collected"):
            width = preset["block_size"]
            yield preset["native"] + "/config.json", configs[f"native-b{width}"]


def mount_inputs(cmd, args, work, temporary):
    """Mount model files without copying weights or writing into the checkout."""
    def bind(source, target):
        cmd.extend(["--ro-bind", str(source), str(target)])

    weights = work / "weights"
    cmd.extend(["--tmpfs", str(weights)])
    hashes = checkpoint_hashes(args.checkpoint_dir)
    for name, source in checkpoint_sources(args):
        if source.is_dir():
            # Resolve snapshot symlinks even when their blobs live outside the bundle.
            for f in sorted(source.rglob("*")):
                if f.is_file() and ".cache" not in f.relative_to(source).parts:
                    bind(f.resolve(), weights / name / f.relative_to(source))
        else:
            bind(source, weights / name)
    # A local release can supply additional hashes for upstream weights.
    local = args.checkpoint_dir / "manifest.json"
    if local.is_file():
        for item in read(local).values():
            if item.get("sha256"):
                hashes.setdefault(item["path"], item["sha256"])
    if args.action in PROBE_ACTIONS:
        for pair in PAIRS:
            key = f"pairs/{pair}/bonus.pt"
            if key not in hashes:
                raise SystemExit(f"Missing checksum for {key}. See checkpoints/README.md.")
    for name, data in drafter_metadata():
        path = temporary / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n")
        bind(path, weights / name)
        if name.endswith("/config.json"):
            hashes.setdefault(name, file_sha256(path))
    checks = temporary / "SHA256SUMS"
    checks.write_text("".join(f"{digest}  {name}\n" for name, digest in hashes.items()))
    bind(checks, weights / checks.name)
    if args.action in PROBE_ACTIONS:
        for pair in PAIRS:
            bundle = probe_source(args, work, pair)
            target = weights / "probes" / pair
            if bundle != work / "probes":
                verify_probes(bundle, (pair,))
                bind((bundle / pair).resolve(strict=True), target)


def run(args, work):
    if not (work / "grid.json").is_file():
        raise SystemExit("Run prepare in a fresh workspace first.")
    python = Path(args.python).expanduser().absolute()
    if not python.is_file():
        raise FileNotFoundError(python)
    if args.trained_probes and args.action not in PROBE_ACTIONS:
        raise SystemExit("--trained-probes applies to inference and coverage only.")
    if args.action == "two-gpu" and not (work / f"{args.phase}.json").is_file():
        raise SystemExit(f"Missing schedule {args.phase}.json in {work}")
    paths = [REPO, REPO / "headstart/vendor"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONNOUSERSITE="1",
               HF_HOME=str(work / "cache/hf"), HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               FULL_GRID_DIR=str(work), FULL_GRID_OUT=str(work / "two-gpu-output"),
               HEADSTART_REPORTS=str(work / "reports"), HEADSTART_CHECKPOINTS=str(work / "weights"),
               GRID_PHASE=args.phase, SLURM_ARRAY_TASK_ID=str(args.index),
               H200_SWEEP_ROOT=str(work), H200_OVERLAP_STUDY=str(work / "weights/context"),
               CUDA_MODULE_LOADING="EAGER", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
               CUBLAS_WORKSPACE_CONFIG=":4096:8")
    env.setdefault("SLURM_JOB_ID", f"local-{os.getpid()}")
    worker = [str(python), "-Bu", *command_for(args)]
    if args.action not in MODEL_ACTIONS:
        subprocess.run(worker, cwd=REPO, env=env, check=True)
        return
    with tempfile.TemporaryDirectory(dir=work / "cache") as temporary:
        env.update(TMPDIR=temporary, HOME=temporary, XDG_CACHE_HOME=str(work / "cache"))
        cmd = ["bwrap", "--die-with-parent", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev",
               "--proc", "/proc", "--bind", str(work), str(work)]
        mount_inputs(cmd, args, work, Path(temporary))
        subprocess.run([*cmd, "--chdir", str(REPO), "--", *worker], env=env, check=True)


def evaluate(args, work):
    """Run each requested model/dataset as one measurement using the published controls."""
    path = work / "whole.json"
    if not path.is_file():
        raise SystemExit("Use a fresh workspace prepared with prepare.")
    for index, task in enumerate(read(path)):
        options = task["opts"]
        pair, suite = options["STOCK_PAIR"], options["STOCK_SUITE"]
        if (args.pair and pair != args.pair) or (args.suite and suite != args.suite):
            continue
        print(f"Running {pair} on {suite} ({options['STOCK_PROMPTS']} prompts)", flush=True)
        selection = argparse.Namespace(**vars(args))
        selection.action = "grid" if args.gpus == 1 else "two-gpu"
        selection.phase = "whole"
        selection.index = index
        run(selection, work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("action", choices=("prepare", "fit", "heldout", "grid-manifest", "grid", "profile",
                                            "evaluate", "two-gpu", "one-report", "two-report", "best-budgets", "coverage", "bonus", "verify-probes"))
    parser.add_argument("--pair", choices=PAIRS)
    parser.add_argument("--suite", choices=SUITES)
    parser.add_argument("--gpus", type=int, choices=(1, 2))
    parser.add_argument("--whole-suites", action="store_true", help="Prepare unsharded evaluation for each pair and dataset.")
    parser.add_argument("--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    parser.add_argument("--phase", choices=("whole", "pre24", "remainder"), default="whole")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--checkpoint-dir", type=Path, default=REPO / "checkpoints",
                        help="Directory containing the released checkpoint layout (default: checkout/checkpoints)")
    parser.add_argument("--checkpoints", type=Path, help="JSON object mapping logical keys to local model files or directories")
    parser.add_argument("--trained-probes", type=Path, help="Existing trained probe directory for read-only use")
    parser.add_argument("--steps", type=int, help="Optimizer updates for fit (default 1000)")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--from-scratch", action="store_true", help="Fit with fresh probe parameters (default)")
    init.add_argument("--init-probe", type=Path, help="Fit starting from a compatible saved H<tap>.pt")
    args = parser.parse_args()
    if (args.from_scratch or args.init_probe) and args.action != "fit":
        parser.error("Probe initialization flags apply only to fit")
    if args.steps is not None and (args.action != "fit" or args.steps < 1):
        parser.error("--steps requires the fit action and a positive update count")
    if args.whole_suites and args.action != "prepare":
        parser.error("--whole-suites applies to prepare")
    if (args.suite or args.gpus) and args.action != "evaluate":
        parser.error("--suite and --gpus apply to evaluate")
    if args.action == "evaluate" and args.gpus is None:
        parser.error("evaluate requires --gpus 1 or 2")
    if args.action != "evaluate" and not args.pair:
        args.pair = PAIRS[0]
    work = args.workspace.resolve()
    args.checkpoint_dir = args.checkpoint_dir.expanduser().resolve()
    if args.action == "verify-probes":
        for pair in PAIRS:
            source = probe_source(args, work, pair)
            verify_probes(source, (pair,))
        print("Verified all seven deployed probe bundles.")
    elif args.action == "prepare":
        prepare(work)
    elif args.action == "evaluate":
        evaluate(args, work)
    elif args.action == "grid-manifest":
        print(len(read(work / "grid.json")), "measurement groups")
    else:
        run(args, work)


if __name__ == "__main__":
    main()
