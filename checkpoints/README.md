# HeadStart checkpoints

Run the commands below from the root of the GitHub checkout, using a fresh `checkpoints/` directory for downloads. If the directory already contains links to a shared model cache, use a separate download directory and pass its path to the launcher with `--checkpoint-dir`.

## HeadStart weights and metadata

The [HeadStart release](https://huggingface.co/dsm03/HeadStart) contains 35 files for seven model pairs, nine shared context calibration weights, and a checksum list. Download all 44 files and verify their checksums before adding the verifier and drafter models.

```bash
python -m pip install huggingface_hub
hf download dsm03/HeadStart \
  --revision 4b22cd34cfadc31c6ae07fad3342302d3d7ee726 \
  --include 'probes/*' --include 'pairs/*/bonus.pt' --include 'context/*' --include HEADSTART_SHA256SUMS \
  --local-dir checkpoints
(cd checkpoints && sha256sum -c HEADSTART_SHA256SUMS)
python3 scripts/run_experiments.py ../headstart-workspace verify-probes
```

| Verifier | Pair directories | Probe |
|---|---|---|
| Qwen3-4B | `4b-dflash`, `4b-dflash-b16`, `4b-dspark` | `H28.pt` |
| Qwen3-8B | `8b-dflash`, `8b-dspark` | `H29.pt` |
| Qwen3-14B | `14b-dflash`, `14b-dspark` | `H33.pt` |

Each `probes/<pair>/` directory contains the probe tensor, `fits.json`, `selector.json`, and `bonus-shortlist.json`. The corresponding rank-64 bonus head lives in `pairs/<pair>/bonus.pt`. The 8B DSpark schedule uses the probe directly for correction ranking.

## Context calibration

The download includes the `context/` directory. Both GPU modes share one calibration per verifier and prediction layer across DFlash and DSpark. The decoders verify these weights against the [calibration checksums](../configs/context_fits.json).

| Verifier | Context calibration layers |
|---|---|
| Qwen3-4B | H28, H29, H30, H32 |
| Qwen3-8B | H29, H30, H31 |
| Qwen3-14B | H33, H34 |

## Verifiers and upstream drafters

These commands download the revisions used in the experiments. Run the verifier and drafter commands for the models you need. The full benchmark grid uses all nine repositories.

```bash
# Qwen3 verifiers
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c --local-dir checkpoints/upstream/Qwen--Qwen3-4B
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --local-dir checkpoints/upstream/Qwen--Qwen3-8B
hf download Qwen/Qwen3-14B --revision 40c069824f4251a91eefaf281ebe4c544efd3e18 --local-dir checkpoints/upstream/Qwen--Qwen3-14B

# DFlash
hf download z-lab/Qwen3-4B-DFlash-b16 --revision b74e3a329c4d963783143b1e970d95b002be72bd --local-dir checkpoints/upstream/z-lab--Qwen3-4B-DFlash-b16
hf download deepseek-ai/dflash_qwen3_8b_block7 --revision 9e44dbbb6cb68b0c943abf9c5fc3c17c00897cdf --local-dir checkpoints/upstream/deepseek-ai--dflash_qwen3_8b_block7
hf download deepseek-ai/dflash_qwen3_14b_block7 --revision ab0a8b28236654620bb41d64b336d00a14cb467f --local-dir checkpoints/upstream/deepseek-ai--dflash_qwen3_14b_block7

# DSpark
hf download deepseek-ai/dspark_qwen3_4b_block7 --revision 3457dff1417cb84927f6098a5fcb7cee85c934b7 --local-dir checkpoints/upstream/dspark-qwen3-4b
hf download deepseek-ai/dspark_qwen3_8b_block7 --revision 03326e5043815da1f81b109078b2889737c26017 --local-dir checkpoints/upstream/deepseek-ai--dspark_qwen3_8b_block7
hf download deepseek-ai/dspark_qwen3_14b_block7 --revision 83207b416acf99f41c2184648923632fccea6dd0 --local-dir checkpoints/upstream/deepseek-ai--dspark_qwen3_14b_block7
```

## Fine-tuning DFlash B16 to B8

For the Qwen3-4B B8 configuration, initialize the drafter from `z-lab/Qwen3-4B-DFlash-b16` and freeze `Qwen/Qwen3-4B`. Download those two checkpoints using the commands above. Run the [training script](../headstart/training/finetune_dflash_b8.py) and [evaluation script](../headstart/eval/evaluate_dflash_b8.py) from the repository root on one CUDA GPU.

```bash
python -m pip install -r requirements.txt
run_dir=runs/dflash-4b-b8
python -m headstart.training.finetune_dflash_b8 --run "$run_dir" --checkpoint-dir checkpoints
python -m headstart.eval.evaluate_dflash_b8 --run "$run_dir"
```

We fine-tune on **Nemotron and CodeAlpaca**. The default training file, `data/probe/train.jsonl`, contains 256 prompts each from Nemotron Math, Nemotron Chat, and CodeAlpaca. The trainer excludes benchmark prompts and accepts the source labels `nemotron-math`, `nemotron-chat`, `nemotron-code`, `nemotron-stem`, and `codealpaca` on the training split.

Evaluation uses `data/suites/gsm8k.jsonl`. To select other tokenized JSONL files, pass `--train-data` and `--benchmark` when starting training. Each record contains `input_ids`, `prompt_hash`, and `source`. The evaluation script reads the saved run configuration.

Each block contains one anchor and seven masked positions. The loss combines prefix-weighted cross-entropy with KL distillation over the verifier’s 64 most probable tokens and a single bucket for the remaining probability mass.

| Setting | Value |
|---|---|
| Optimizer | AdamW, base learning rate 0.00002, weight decay 0.01 |
| Schedule | Five-step warmup with cosine decay |
| Batch | 512 blocks per update, eight blocks per microbatch |
| Precision | BF16 forward and backward passes, FP32 master weights and optimizer moments |
| Seed | 45 |
| Checkpoint selection | Fixed at update 100 |

The trainer saves progress every 25 updates. Repeat the training command to resume. Copy the final drafter weights and configuration into the checkpoint directory.

```bash
mkdir -p checkpoints/pairs/4b-dflash/native
cp "$run_dir/checkpoint-0000100/"{config.json,model.safetensors} checkpoints/pairs/4b-dflash/native/
```

Evaluation runs both the initial and fine-tuned weights at block size eight. It reports mean tokens per eligible verification cycle (τ) and exact sequence agreement. See `result.json` for the summary and `evaluation.jsonl` for per-prompt outputs. Append `--smoke` to the evaluation command for a two-prompt check.
