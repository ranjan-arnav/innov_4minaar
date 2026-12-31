<div align="center">

# Innov 4minaar

### Qwen3-1.7B for Offline Logic and Aptitude Reasoning

**Innov-AI-tion 2027 · Elan & nVision · IIT Hyderabad**

![Base model Qwen3-1.7B](https://img.shields.io/badge/Base-Qwen3--1.7B-111827?style=flat-square)
![Inference parameters 1.721B](https://img.shields.io/badge/Inference%20parameters-1.721B-0284c7?style=flat-square)
![Official dev 75.6%](https://img.shields.io/badge/Official%20dev-75.6%25-13596b?style=flat-square)
![Official validator VALID](https://img.shields.io/badge/Validator-VALID-059669?style=flat-square)

[Summary](#executive-summary) · [Architecture](#system-architecture) · [Results](#empirical-results) · [Setup](#execution-commands) · [Training](#training-and-continuation) · [Weights](#weight-manifest)

</div>

## Executive summary

Innov 4minaar packages a fine-tuned Qwen3-1.7B checkpoint for eight families of logic and aptitude puzzles. The default solver generates one answer per puzzle on a single local GPU. The release includes pinned weights, a SHA-256 verifier, and the exact local evaluation settings.

| Verified metric | Result |
| --- | ---: |
| Official labeled development accuracy | **756/1,000 (75.6%)** |
| Official output validation | **VALID**, 5 blank answers |
| Unique inference parameters | **1,720,574,976** |
| Mean generated tokens per question | 202.86 |
| Full development run on RTX 4050 Laptop GPU | 58 min 1 sec |
| Decoding budget | 1 greedy pass, 1,024 new tokens per puzzle |

The primary checkpoint led the other tested releases by **35 correct answers** over the rank-8 continuation and **38** over the rank-16 residual model. All three were evaluated on the same labeled development puzzles. The hidden-test score has yet to be measured.

**Release files** · [Pinned model release](https://huggingface.co/ranjan-arnav/innov-4minaar-qwen17b/tree/1ab8eaa78aa18f106e3e19de8a71677749b147d6) · [Weights folder](https://huggingface.co/ranjan-arnav/innov-4minaar-qwen17b/tree/1ab8eaa78aa18f106e3e19de8a71677749b147d6/weights/base) · [Technical report](Technical_Report.pdf) · [Two-minute demo](https://youtu.be/O00jNoWUc_o)

**Evaluation evidence** · [Official score](evaluation/primary/official-score.txt) · [Validator output](evaluation/primary/validation.txt) · [Run metadata](evaluation/primary/run_info.json)

## System architecture

```mermaid
flowchart LR
    A["Qwen3-1.7B"] --> B["Three stages of LoRA fine-tuning"]
    B --> C["Merged checkpoint"]
    D["Question-only JSONL"] --> E["Qwen non-thinking chat template"]
    C --> F["Offline greedy decoding"]
    E --> F
    F --> G["Extract the final ANSWER line"]
    G --> H["Predictions, generations, and run metadata"]
```

1. **Load the merged checkpoint.** The default solver verifies the model weight hash and loads the checkpoint locally in FP16.
2. **Batch by prompt length.** The solver uses the Qwen non-thinking chat template and groups questions of similar lengths to limit padding.
3. **Generate and extract.** One greedy pass produces a worked solution and a final `ANSWER:` line. CUDA allocation failures reduce the batch size.
4. **Restore input order.** Predictions and generation logs retain the original question IDs. Validation and scoring run after inference.

## Empirical results

### Full labeled development set

Each family has 125 questions. Because the families are equally represented, their mean accuracy equals the total correct divided by 1,000 on this set.

| Family | Primary | Rank-8 continuation | Rank-16 residual | Primary difficulty 1 | Primary difficulty 2 | Primary difficulty 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Arithmetic | 107/125 | 108/125 | 108/125 | 39/43 | 35/41 | 33/41 |
| Blood relations | 93/125 | 108/125 | 113/125 | 27/28 | 36/45 | 30/52 |
| Calendar | 94/125 | 75/125 | 70/125 | 34/40 | 31/42 | 29/43 |
| Coding | 95/125 | 69/125 | 58/125 | 42/42 | 29/42 | 24/41 |
| Direction | 99/125 | 121/125 | 124/125 | 17/17 | 41/54 | 41/54 |
| Scheduling | 82/125 | 75/125 | 74/125 | 33/42 | 28/42 | 21/41 |
| Seating | 95/125 | 60/125 | 66/125 | 34/42 | 33/42 | 28/41 |
| Series | 91/125 | 105/125 | 105/125 | 32/32 | 28/32 | 31/61 |
| **Overall** | **756/1,000** | **721/1,000** | **718/1,000** | **258/286** | **261/340** | **237/374** |

Calendar, coding, and seating account for the largest gains over the rank-8 continuation. Direction, blood relations, and series favor the earlier variants. Relative strengths vary by family and by difficulty.

<details>
<summary>Full development runs and benchmark settings</summary>

| Configuration | Correct | Blank | Mean generated tokens | RTX 4050 runtime |
| --- | ---: | ---: | ---: | ---: |
| **Primary checkpoint, 1,024-token cap** | **756/1,000** | 5 | 202.86 | 58 min 1 sec |
| Rank-8 continuation, 1,000-token cap | 721/1,000 | 2 | 163.63 | 32 min 42 sec |
| Rank-16 residual, 1,000-token cap | 718/1,000 | 0 | 166.11 | 36 min 3 sec |

All three rows use one greedy pass. The primary run started at batch 10 and reduced to 5 after a CUDA allocation failure. The runs use different model weights, batch settings, and token caps, so the results compare the full inference configurations.

</details>

## Execution commands

### 1. Set up Python and CUDA

The recorded environment used Python 3.13.5, CUDA 12.8, PyTorch 2.8.0, and Transformers 5.5.0. Use a CUDA-compatible NVIDIA driver.

```bash
git clone https://github.com/ranjan-arnav/innov_4minaar.git
cd innov_4minaar
python -m venv .venv
# Linux
source .venv/bin/activate
# Windows PowerShell activation instead: .\.venv\Scripts\Activate.ps1
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### 2. Place and verify the primary weights

The public model release includes the merged checkpoint and tokenizer under `weights/base/`. Run the download command from the repository root to reproduce that layout, then verify the model file before inference.

```bash
hf download ranjan-arnav/innov-4minaar-qwen17b --revision 1ab8eaa78aa18f106e3e19de8a71677749b147d6 --include "weights/base/*" --local-dir .
python verify_weights.py --weights-dir weights
```

```text
weights/
  base/
    config.json
    generation_config.json
    model.safetensors
    tokenizer.json
    tokenizer_config.json
    chat_template.jinja
```

### 3. Run inference offline

Each input JSONL row contains an `id` and a `question`. The default command starts at batch 10 with a 1,024-token cap. Use `--batch` to choose a different initial batch size.

```bash
python solve.py --input test_inputs.jsonl --output-dir out --weights-dir weights
python evaluation/validate.py out/predictions.csv test_inputs.jsonl out/generations.jsonl
```

| Output | Contents |
| --- | --- |
| `predictions.csv` | One `id,answer` row per question, with answers up to 64 characters |
| `generations.jsonl` | Question ID, sample index, token count, and generated text |
| `run_info.json` | Parameter count, weight hash, batch sizes, token usage, and elapsed time |

### 4. Re-run the official development evaluation

Prepare question-only inputs from the organizer's labeled development set. Run the scorer on the saved predictions.

```bash
python evaluation/prepare_inputs.py /path/to/dev.jsonl dev-inputs.jsonl
python solve.py --input dev-inputs.jsonl --output-dir out/dev --weights-dir weights
python evaluation/validate.py out/dev/predictions.csv dev-inputs.jsonl out/dev/generations.jsonl
python evaluation/evaluate.py out/dev/predictions.csv /path/to/dev.jsonl --details
```

## Training and continuation

### Primary checkpoint

The primary checkpoint starts from pretrained Qwen3-1.7B. The documented recipe uses rank-32 supervised LoRA for one epoch per stage and merges the learned weights after each stage.

| Stage | Training examples | Focus |
| --- | ---: | --- |
| 1 | 59,794 | Reasoning coverage across a broader mix of puzzle types |
| 2 | 37,678 | More explicit worked solutions for placement, weekday, and coding puzzles |
| 3 | 26,257 | Additional word-to-number, letter, date, and logic examples based on measured errors |

[Training and data-generation code](training/primary/README.md) · [Training configuration, loss, learning rate, compute, and final hash](logs/README.md)

### Local rank-8 experiment

We continued training the merged checkpoint with rank-8 LoRA on 25,469 official training examples in 6,368 optimizer steps on an RTX 4050 Laptop GPU. The continuation targeted direction, blood relations, and series. It improved in all three families and scored 72.1% overall, so the primary checkpoint remains the default. [Training settings and results](releases/qwen17b-r8/README.md)

## Repository structure

```text
.
├── README.md
├── solve.py                  # Primary offline inference
├── verify_weights.py        # Primary SHA-256 verification
├── weight-sha256.txt
├── requirements.txt
├── evaluation/              # Input preparation, scorer, validator, and run records
│   └── primary/              # Evidence for the 75.6% benchmark
├── logs/primary/             # Recorded configuration and logs for all three stages
├── releases/qwen17b-r8/     # Rank-8 continuation
└── training/primary/         # Primary training and puzzle-generation scripts
```

## Weight manifest

| Field | Value |
| --- | --- |
| Checkpoint | Merged Qwen3-1.7B, version 1 |
| Hosted revision | `1ab8eaa78aa18f106e3e19de8a71677749b147d6` |
| Weights path | `weights/base/model.safetensors` |
| Parameters | `1,720,574,976`, with tied parameters counted once |
| SHA-256 | `91dedd6a2d14d48f5787fcc0481fd83cac4458210289657eb95ba98e54591c6f` |

## Earlier releases

- [Rank-8 continuation](releases/qwen17b-r8/README.md) · **72.1%** official development accuracy.
- [Rank-16 residual release](https://github.com/ranjan-arnav/innov_4minaar/tree/07fe82ca8642e94f0ddab0626c9753c0ec14eb4f) · **71.8%** official development accuracy.
