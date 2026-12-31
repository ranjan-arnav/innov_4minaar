# Innov 4minaar

**Primary model: Qwen3-1.7B reasoning checkpoint - 756/1,000 (75.6%) official dev accuracy**

The primary checkpoint follows a three-stage Qwen3-1.7B fine-tuning recipe. The results below come from a local run on the official development set using an RTX 4050 Laptop GPU. [Checkpoint source and recipe](https://github.com/varshinii15/iit-hack-ml/tree/a8d52cf56b99939fa8120454f95690a5fae398d6)

## Official development benchmark

| Metric | Local run |
| --- | ---: |
| Correct | **756/1,000** |
| Blank predictions | 5 |
| Mean generated tokens per question | 202.86 |
| Merged inference parameters | 1,720,574,976 |
| Elapsed time | 58 min 1 sec |
| Official format validator | VALID |

The benchmark used one greedy generation per question, a 1,024-token cap, and an initial CUDA batch size of 10. The batch size fell to 5 after an allocation failure. The official scorer saw the gold labels only after generation. [Family scores](evaluation/primary/official-score.txt) | [Validation](evaluation/primary/validation.txt) | [Run metadata](evaluation/primary/run_info.json)

## Model and training

The model is a merged Qwen3-1.7B checkpoint. Its published recipe uses three LoRA training stages on worked solutions, with additional puzzle families and targeted examples for letter coding and calendar reasoning. The primary solver runs the non-thinking chat template and extracts the final answer line. It executes locally without remote inference calls.

## Setup

### 1. Install the runtime

Use a CUDA-enabled PyTorch build. The benchmark ran with Python 3.13.5, PyTorch 2.8.0+cu128, and Transformers 5.5.0. Install the remaining dependencies from the repository root.

```sh
python -m pip install -r requirements.txt
```

### 2. Download and verify the weights

Open the checkpoint source's **Submitted weights** section and download its version-1 archive. Place its full `base/` folder, including tokenizer files and chat template, under `weights/`. Use the original published merged checkpoint to reproduce this evaluation.

```sh
python verify_weights.py --weights-dir weights
```

Expected SHA-256 for `weights/base/model.safetensors`: `91dedd6a2d14d48f5787fcc0481fd83cac4458210289657eb95ba98e54591c6f`. [Version-1 weight source](https://github.com/varshinii15/iit-hack-ml/tree/a8d52cf56b99939fa8120454f95690a5fae398d6#submitted-weights) | [Checksum manifest](weight-sha256.txt)

### 3. Run inference

Supply a JSONL file with `id` and `question` fields. The default command uses the primary checkpoint and the benchmark's initial settings.

```sh
python solve.py --input test_inputs.jsonl --output-dir out --weights-dir weights
```

Outputs are `predictions.csv`, `generations.jsonl`, and `run_info.json`. Validate and score them using the starter kit's official labels.

```sh
python evaluation/validate.py out/predictions.csv test_inputs.jsonl out/generations.jsonl
python evaluation/evaluate.py out/predictions.csv dev.jsonl --details
```

## Earlier releases

- [Rank-8 continuation](releases/qwen17b-r8/README.md) scored **72.1%** on the same 1,000 questions with a 1,000-token cap. The release includes its adapter, inference entry point, and setup.
- [Rank-16 residual release](https://github.com/ranjan-arnav/innov_4minaar/tree/07fe82ca8642e94f0ddab0626c9753c0ec14eb4f) scored **71.8%** and has its own pinned weights and technical report.
