# Innov 4minaar

Arnav Ranjan · IIT Hyderabad Innov-AI-tion · Small Brain, Big Reasoning

This submission uses a rank-16 residual fine-tune of Qwen3-1.7B. The first eight adapter channels come from a prior rank-8 checkpoint and stay frozen. The additional eight channels learn from a balanced sample of the official training set, with additional examples at difficulty 3. At inference the adapter is merged into Qwen in memory and a single model generates each answer offline.

## Setup

Use Python 3.11 or newer and a CUDA-capable GPU. The recorded run used Python 3.13, PyTorch 2.8.0 with CUDA 12.8, and an RTX 4050 Laptop GPU. On a machine with a driver compatible with CUDA 12.8:

```bash
python -m venv .venv
# Linux or macOS shell: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

Download the fixed-version model bundle identified in the submission form and extract it into `weights/`. The weight files are distributed separately. Match the paths and SHA-256 values in [weight-sha256.txt](weight-sha256.txt).

```text
weights/
  base/       Qwen config, tokenizer and both safetensors shards
  adapter/    adapter_config.json and adapter_model.safetensors
```

```bash
# From the repository root, with the files extracted
python verify_weights.py --weights-dir weights
python solve.py --input test_inputs.jsonl --output-dir out --weights-dir weights
python evaluation/validate.py out/predictions.csv test_inputs.jsonl out/generations.jsonl
```

Each input line must contain an `id` and a `question`. `solve.py` reads the question, prompts the model, and extracts the last `ANSWER:` line. It writes `predictions.csv`, `generations.jsonl`, and `run_info.json`. The default is one greedy generation with an initial batch of 14, a 1,000-token cap, and batch reduction on CUDA allocation failure. The merged inference model has **1,720,574,976 parameters**, including tied embeddings counted once. The base and unmerged adapter total **1,738,007,552** parameters.

## Evaluate on official dev

Use the labeled `dev.jsonl` from the organizer kit. Strip answers and metadata before inference, retaining the original IDs for scoring.

```bash
python evaluation/prepare_inputs.py /path/to/dev.jsonl dev-inputs.jsonl
python solve.py --input dev-inputs.jsonl --output-dir out/dev --weights-dir weights
python evaluation/validate.py out/dev/predictions.csv dev-inputs.jsonl out/dev/generations.jsonl
python evaluation/evaluate.py out/dev/predictions.csv /path/to/dev.jsonl --details
```

The submitted checkpoint scored **718/1,000 (71.8%)** on official labeled dev with **zero blank answers**. The RTX 4050 run took **36 min 3 sec**. The batch fell to 7 for the final 20 questions. The model averaged **166.11 generated tokens per question**. This is a development result. The rank-16 checkpoint has no measured hidden-set score. [Scorer output](evaluation/official-score.txt) · [Validation output](evaluation/validation.txt) · [Run metadata](evaluation/run_info.json)

## Reproduce the training

1. Obtain the organizer’s `train.jsonl`. The official dataset is provided through the competition starter kit.
2. Download the Qwen3-1.7B snapshot at the commit below. Obtain the starting rank-8 PEFT adapter from version 1 of the upstream weight dataset and place its `adapter_config.json` and `adapter_model.safetensors` under `starting-adapter/`. Its weight SHA-256 is `da0dad5bb08b3fcd110265bfa00e84e472d6988907f7e01ff5bebc30e8641be5`. The source repository provides the prior training recipe and logs.
3. Build the balanced training mix, expand the adapter and replay the recorded optimizer-step learning rates. The original training selected **12,000** official rows, of which **11,683** fit the 768-token training limit. It completed **1,336 updates** in **57 minutes** on an RTX 4050.

```bash
python training/fetch_model.py Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --out base
python training/prepare_train.py --train /path/to/train.jsonl --out reproduction/balanced.jsonl --balanced-hard --seed 27611
python training/expand_lora_rank.py --base base --adapter starting-adapter --out reproduction/expanded --rank 16
python training/train.py --base base --data reproduction/balanced.jsonl --out reproduction/rank16 --warm-start reproduction/expanded --rank 16 --preserve-rank 8 --unquantized --cuda-memory-fraction 0.90 --max-length 768 --accumulation 4 --learning-rate 0.00004 --seed 27611 --system-prompt "You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, concisely. Finish with a final line of the form 'ANSWER: <answer>'." --replay-learning-curve logs/learning_curve.jsonl
```

The replay command uses the recorded learning rate at each update because the original schedule was wall-clock based. Different GPUs or numerical libraries can produce different weight bytes. The published weight bundle and its hashes identify the exact evaluated checkpoint. [Training configuration](logs/training_config.json) · [Learning curve](logs/learning_curve.jsonl) · [Training result](logs/training_result.json)

## Data and provenance

- The organizer’s starter kit supplies the official training and development data and the base inference, evaluation, and validation templates. The balanced training preparation builds on the Experiment 4 code. [Experiment 4 recipe](https://github.com/laasyapriya-code/small-brain-big-reasoning/tree/ecbcb492aa44ca4298ea2f729f0e8d6df6f5b172/experiments/experiment_4)
- Qwen3-1.7B is distributed under Apache 2.0. [Pinned Qwen snapshot](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) · [License](QWEN_LICENSE.txt)
- The residual checkpoint incorporates a prior rank-8 adapter. [Upstream model dataset, version 1](https://www.kaggle.com/datasets/nivedithaaaaaaaac/small-brain-big-reasoning/versions/1) · [Upstream training recipe and logs](https://github.com/cniveditha650/small-brain-big-reasoning)
- The official dev set was used for evaluation. The submitted rank-16 training run used only the official train rows obtained by the logged sampling procedure. Codex assisted with implementation, local evaluation, and documentation. Inference uses no external model or tools.
