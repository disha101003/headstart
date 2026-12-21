# HeadStart

HeadStart overlaps drafting the next block with Qwen3 verification of the current block. While the verifier runs, DFlash or DSpark prepares several possible continuations in one batch. If one matches the verifier’s decision and has valid context, decoding skips a sequential drafting step.

## Architecture

The design follows *HeadStart: Verifier-Guided Parallel Drafting for Speculative Decoding* (§3, Figure 3 and Appendix C). The verifier and drafter stay frozen. Lightweight learned components predict likely outcomes and estimate verifier features that are still being computed.

### Predict, prepare, match

A block of size **B** starts with a verified token (the *anchor*) followed by **B − 1** proposed tokens. Each possible outcome **(r, v)** tells the drafter how many proposals to keep (**r**) and which token starts the next block (**v**).

1. **Predict outcomes.** At an intermediate verifier layer (the *tap*), the [outcome probe](headstart/models/routing_probe.py) combines verifier states with drafter confidence to rank first-rejection positions and replacement tokens jointly. The [bonus selector](headstart/models/bonus_adapter.py) predicts possible next tokens if all proposals are accepted. A budget of **8+4** reserves eight branches for corrections and four for bonus tokens.
2. **Prepare branches.** The drafter processes all branches in one packed pass. Each branch starts at its predicted anchor **v**. Its attention mask exposes the shared committed history and the first **r** proposals, while excluding later proposals and other branches.
3. **Match the verdict.** The verifier determines the actual **(r, v)**. The runtime reuses a branch only if both values match and its context is valid. Otherwise, the stock drafter generates a fresh block. The runtime commits only actual verifier features to history, and the verifier checks the next proposal as usual.

For example, with **B = 8**, the verifier checks seven proposals. If it accepts the first three and replaces the fourth with token `x`, only branch `(3, x)` can be reused. If it accepts all seven, the runtime looks for `(7, bonus_token)`.

### Starting before the late verifier features arrive

The drafter normally combines features from several verifier layers. To start early, HeadStart estimates the missing verifier state from earlier layers and folds the fitted prediction into the native drafter’s context projection. Depending on the [context schedule](headstart/runtime/context_optimizations.py), the last two drafter layers can switch to the actual late features when they arrive.

For Qwen3-4B with DFlash, **B = 8** and one H200, the paper gives this schedule (Appendix C, Table 8). **Hn** denotes the state after **n** verifier layers.

| Verifier progress | Work on the draft stream |
|---|---|
| H27 | Prepare candidate tokens, embeddings and confidence features from the current proposal. |
| H28 | Rank correction and bonus outcomes using the tap state. |
| H30 | Launch the packed draft with estimated context. |
| H34 | Switch the final two drafter layers to the observed late features. |

Both H200 configurations use CUDA graphs. The [one-GPU runtime](headstart/runtime/decoding/parallel_cycle.py) uses separate CUDA streams for verification and drafting. The [two-GPU runtime](headstart/runtime/two_gpu/decode_fixed_early_inputs.py) runs packed drafting on GPU 1 and keeps verification and fallback on GPU 0.

## Best budget by model and suite

Each cell shows **end-to-end speedup (rejection candidates + bonus candidates)** relative to the same model pair’s stock sequential decoder. For example, **1.10× (12+4)** uses 12 rejection candidates and four bonus candidates.

Speedup is the ratio of total sequential time to total parallel time on matched prompts.

### 1 H200

| Model pair | GSM8K | HumanEval | MATH-500 | AIME25 | MBPP | LiveCodeBench | MT-Bench |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4b-dflash | 1.10× (12+4) | 1.10× (8+4) | 1.11× (8+8) | 1.11× (12+8) | 1.10× (12+4) | 1.09× (12+4) | 1.08× (12+4) |
| 4b-dflash-b16 | 1.10× (12+4) | 1.10× (12+4) | 1.10× (12+4) | 1.10× (12+4) | 1.10× (12+4) | 1.09× (12+4) | 1.08× (12+4) |
| 4b-dspark | 1.10× (8+8) | 1.10× (8+4) | 1.10× (8+4) | 1.09× (4+4) | 1.10× (12+4) | 1.08× (4+4) | 1.08× (8+4) |
| 8b-dflash | 1.11× (12+8) | 1.11× (12+4) | 1.11× (12+8) | 1.11× (12+4) | 1.10× (12+4) | 1.10× (12+8) | 1.09× (12+8) |
| 8b-dspark | 1.09× (12+8) | 1.09× (12+4) | 1.10× (12+8) | 1.10× (8+4) | 1.09× (12+8) | 1.09× (12+4) | 1.07× (12+4) |
| 14b-dflash | 1.08× (8+8) | 1.07× (4+4) | 1.08× (4+4) | 1.07× (4+4) | 1.07× (12+4) | 1.05× (4+4) | 1.05× (8+4) |
| 14b-dspark | 1.08× (8+8) | 1.07× (4+4) | 1.08× (4+4) | 1.08× (4+4) | 1.08× (12+4) | 1.06× (4+4) | 1.06× (12+4) |

### 2 H200s

| Model pair | GSM8K | HumanEval | MATH-500 | AIME25 | MBPP | LiveCodeBench | MT-Bench |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4b-dflash | 1.12× (12+8) | 1.11× (12+8) | 1.14× (12+8) | 1.14× (12+8) | 1.12× (12+8) | 1.10× (12+8) | 1.10× (12+4) |
| 4b-dflash-b16 | 1.11× (12+4) | 1.11× (12+4) | 1.12× (12+4) | 1.11× (12+4) | 1.11× (8+4) | 1.09× (12+4) | 1.08× (12+4) |
| 4b-dspark | 1.13× (12+8) | 1.13× (12+8) | 1.15× (12+8) | 1.14× (12+8) | 1.12× (12+8) | 1.11× (12+8) | 1.09× (12+8) |
| 8b-dflash | 1.13× (12+8) | 1.12× (12+8) | 1.13× (12+8) | 1.12× (12+8) | 1.12× (12+8) | 1.10× (12+8) | 1.11× (12+4) |
| 8b-dspark | 1.13× (12+8) | 1.14× (12+4) | 1.15× (12+8) | 1.13× (12+8) | 1.12× (12+8) | 1.10× (8+8) | 1.09× (12+4) |
| 14b-dflash | 1.12× (12+8) | 1.12× (12+4) | 1.13× (12+8) | 1.12× (8+8) | 1.10× (12+4) | 1.09× (12+4) | 1.09× (12+4) |
| 14b-dspark | 1.13× (12+8) | 1.11× (12+8) | 1.13× (8+8) | 1.13× (12+8) | 1.11× (12+8) | 1.09× (12+8) | 1.08× (12+4) |

## Repository layout

| Path | Purpose |
|---|---|
| [headstart/models/](headstart/models/) | DFlash and DSpark drafters, routing probes, and bonus heads |
| [headstart/runtime/](headstart/runtime/) | CUDA graphs, verification, branch selection, and sequential fallback |
| [headstart/eval/](headstart/eval/) | Benchmark execution, coverage, and timing comparisons |
| [headstart/training/](headstart/training/) | Routing probes and verifier context calibration |
| [headstart/vendor/dflash/](headstart/vendor/dflash/) | Licensed upstream DFlash implementation |
| [configs/](configs/) | Model pairs, [suite schedules](configs/two_gpu_suites.json), and [context fits](configs/context_fits.json) |
| [data/](data/) | [Evaluation prompts](data/suites/) and [probe training and development splits](data/probe/) |
| [checkpoints/](checkpoints/README.md) | [Public probes, selectors, bonus heads, and context calibration weights](https://huggingface.co/dsm03/HeadStart), upstream model downloads, and verification |
| [scripts/](scripts/) | [Experiment launcher](scripts/run_experiments.py) |

## Evaluation prompts

Both H200 configurations use the same tokenized prompts in suite order. Each record includes a benchmark ID, suite index, prompt hash, and input token IDs. Preparation verifies the [prompt checksums](configs/prompt_hashes.json).

| GSM8K | HumanEval | MATH-500 | AIME25 | MBPP | LiveCodeBench | MT-Bench | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,319 | 164 | 500 | 30 | 257 | 880 | 80 | 3,230 |

## Reproduce the H200 benchmarks

Run the following commands from the repository root. Preparation reads the configuration and prompt files directly from this checkout. It writes schedules and output directories to a new workspace. The GPU workers import the current code from `headstart/`, so keep the same checkout accessible on all nodes. Create a fresh workspace when switching code or inputs.

Model runs require Linux with Bubblewrap, a CUDA toolkit, and a C/C++ compiler. Preparation and reporting run without a GPU.

```bash
python -m pip install -r requirements.txt
workspace="$PWD/../headstart-workspace"
python3 scripts/run_experiments.py "$workspace" prepare
python3 scripts/run_experiments.py "$workspace" grid-manifest
```

The grid contains 49 model-and-suite combinations. Results go to `$workspace/runs/` for one GPU and `$workspace/two-gpu-output/` for two GPUs. The `one-report` and `two-report` actions write Markdown under `$workspace/reports/`.

### Download and verify the checkpoints

Follow the [checkpoint guide](checkpoints/README.md) to download the [HeadStart probes, selectors, bonus heads, and context calibration weights](https://huggingface.co/dsm03/HeadStart) and the exact upstream model revisions. For Qwen3-4B DFlash at block size eight, follow the [B16-to-B8 fine-tuning and evaluation instructions](checkpoints/README.md#fine-tuning-dflash-b16-to-b8). Both GPU modes use the same native drafters, routing probes, and context calibration files. Pass `--checkpoint-dir` to use a different weight directory.

```bash
(cd checkpoints && sha256sum -c HEADSTART_SHA256SUMS)
python3 scripts/run_experiments.py "$workspace" verify-probes
```

### Evaluate whole datasets

Run each command in an allocation with the indicated number of H200s. Use a fresh workspace for both runs to avoid reusing cached measurements from earlier model configurations.

```bash
# One H200
python3 scripts/run_experiments.py "$workspace" evaluate --gpus 1 --pair 4b-dflash --suite gsm8k --python "$(command -v python)"

# Two H200s on one node
python3 scripts/run_experiments.py "$workspace" evaluate --gpus 2 --pair 4b-dflash --suite gsm8k --python "$(command -v python)"
```

These examples run all 1,319 GSM8K prompts with the autoregressive control, sequential control, and six parallel budgets. Omit `--pair` and `--suite` to evaluate every model pair and suite.

The benchmark launcher uses the median of three timed runs per prompt for each configuration. After both benchmarks finish, print the best budgets.

```bash
python3 scripts/run_experiments.py "$workspace" best-budgets
```

## License

HeadStart is licensed under the [Apache License, Version 2.0](LICENSE).
The vendored DFlash implementation retains its [MIT license](headstart/vendor/dflash/LICENSE).
