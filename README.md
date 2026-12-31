<div align="center">

# Innov 4minaar

### Small Brain, Big Reasoning with Rank-16 Residual LoRA

**Arnav Ranjan · Innov-AI-tion 2027 · Elan & nVision · IIT Hyderabad**

![Base model: Qwen3-1.7B](https://img.shields.io/badge/Base-Qwen3--1.7B-111827?style=flat-square)
![Inference parameters: 1.721B](https://img.shields.io/badge/Inference%20parameters-1.721B-0284c7?style=flat-square)
![Official dev: 71.8%](https://img.shields.io/badge/Official%20dev-71.8%25-13596b?style=flat-square)
![Official validator: VALID](https://img.shields.io/badge/Validator-VALID-059669?style=flat-square)

[Summary](#executive-summary) · [Architecture](#system-architecture) · [Results](#empirical-results) · [Setup](#execution-commands) · [Reproduction](#training-reproduction) · [Weights](#submission-manifest)

</div>

**Additional release:** [Innov 4minaar Qwen 1.7B Rank 8](releases/qwen17b-r8/README.md), evaluated at 72.1% on official dev.

## Executive summary

Innov 4minaar adapts Qwen3-1.7B to solve aptitude puzzles across eight families. Training adds eight LoRA channels to a prior rank-8 adapter. The inherited channels stay frozen while the new channels learn from difficulty-balanced samples of the official training data. Inference merges the resulting rank-16 adapter into one model and generates one answer per puzzle offline.

| Verified metric | Result |
|---|---:|
| Official labeled development accuracy | **718/1,000 (71.8%)** |
| Official output validation | **VALID**, 0 blank answers |
| Unique parameters at inference | **1,720,574,976** |
| Mean generated tokens per question | 166.11 |
| Full dev runtime on RTX 4050 Laptop GPU | 36 min 3 sec |
| Continuation training | 1,336 updates, 0.9504 GPU hours |
| Peak CUDA memory allocated during training | 4.61 GiB |
| Peak CUDA memory reserved during evaluation | 5.27 GiB |

The rank-16 run tied the prior adapter with targeted retries on labeled dev. It answered all 1,000 questions in one pass and used about 5% fewer generated tokens per question. The hidden-test score has yet to be measured.

**Artifacts** · [Pinned model weights](https://huggingface.co/ranjan-arnav/innov-4minaar-rank16/tree/ce4decdcfeaf47602a961a06138064905b655357) · [Two-page technical report](Technical_Report.pdf) · [Weight SHA-256 manifest](weight-sha256.txt)

## System architecture

```mermaid
flowchart LR
    A["Official training data<br/>12,000 balanced rows"] --> C["Supervised continuation<br/>1,336 updates"]
    B["Qwen3-1.7B + prior rank-8 adapter<br/>Expand to rank 16, freeze first 8 channels"] --> C
    C --> D["Final rank-16 adapter"]
    D --> E["Merge adapter into Qwen<br/>1,720,574,976 parameters"]
    E --> F["Offline greedy decoding<br/>1,000-token cap"]
    F --> G["predictions.csv<br/>generations.jsonl<br/>run_info.json"]
```

1. **Expand LoRA without changing its initial contribution.** Keep the original factors and scaling ratio. Initialize the new A rows and set the corresponding B columns to zero. During fine-tuning, mask gradients on the original channels and disable weight decay. The original tensors were verified bit-for-bit after training.
2. **Balance puzzle families.** Sample 1,500 questions per family, with 300 at difficulty 1, 500 at difficulty 2, and 700 at difficulty 3. Coding explanations use the letter-position annotations from the documented preparation procedure. Of the 12,000 selected rows, 11,683 fit the 768-token sequence limit.
3. **Train on worked solutions.** Loss is applied to the assistant completion, including the rationale and final answer. The base model is frozen and loaded in BF16 for training. No development questions were included in the training mix.
4. **Run a single offline generation.** The question goes into the Qwen non-thinking chat template. The solver sorts by question length for batching, then restores input order in the output. It extracts the final `ANSWER:` line from the generated response. No external tools or retrieval are used during inference.

## Empirical results

### Full labeled development set

Each family has 125 questions. The starter-kit scorer averages the eight family accuracies, which equals total correct divided by 1,000 on this set. Difficulty columns show correct counts for the submitted checkpoint.

| Family | Prior adapter + retries | Final rank 16 | Difficulty 1 | Difficulty 2 | Difficulty 3 |
|---|---:|---:|---:|---:|---:|
| Arithmetic | 109/125 | 108/125 | 39/43 | 37/41 | 32/41 |
| Blood relations | 110/125 | 113/125 | 28/28 | 43/45 | 42/52 |
| Calendar | 71/125 | 70/125 | 34/40 | 20/42 | 16/43 |
| Coding | 66/125 | 58/125 | 31/42 | 18/42 | 9/41 |
| Direction | 123/125 | 124/125 | 17/17 | 54/54 | 53/54 |
| Scheduling | 67/125 | 74/125 | 33/42 | 23/42 | 18/41 |
| Seating | 70/125 | 66/125 | 29/42 | 21/42 | 16/41 |
| Series | 102/125 | 105/125 | 32/32 | 30/32 | 43/61 |
| **Overall** | **718/1,000** | **718/1,000** | **243/286** | **246/340** | **229/374** |

Scheduling gained seven correct answers. Coding lost eight and remained the weakest family at 46.4%. The two configurations agreed on 679 correct answers. Each got 39 right that the other missed.

<details>
<summary>Full-dev comparison runs and limitations</summary>

| Configuration | Correct | Blank | Mean generated tokens |
|---|---:|---:|---:|
| Prior rank-8 adapter, 512-token first pass | 713/1,000 | 17 | 163.86 |
| Prior rank-8 adapter, blanks retried at 1,024 tokens | 718/1,000 | 3 | 174.9 |
| Continued rank-8 fine-tune, 512 tokens | 693/1,000 | 8 | 158.21 |
| **Submitted rank-16 adapter, 1,000 tokens** | **718/1,000** | **0** | **166.11** |

The runs differ in adapter training, decoding budget, and retry policy. These results compare complete configurations and do not isolate the effect of adapter rank. The only timed full-set result reported for the submitted checkpoint was measured on the RTX 4050. The batch started at 14 and fell to 7 for the final 20 questions after a CUDA allocation failure.

</details>

[Official score](evaluation/official-score.txt) · [Validator output](evaluation/validation.txt) · [Evaluation metadata](evaluation/run_info.json)

## Execution commands

### 1. Set up Python and CUDA

Clone the source repo and use Python **3.11 or newer** on a CUDA-capable machine. The recorded run used Python 3.13.5, CUDA 12.8, PyTorch 2.8.0, Transformers 4.57.3, and PEFT 0.18.0. These commands install the tested CUDA wheel on a compatible NVIDIA driver.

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

### 2. Download and verify the pinned weights

Use an account with download access to the private model repository. Hugging Face authentication is needed for the download. The solver uses the files locally once downloaded.

```bash
hf auth login
hf download ranjan-arnav/innov-4minaar-rank16 --revision ce4decdcfeaf47602a961a06138064905b655357 --local-dir weights
python verify_weights.py --weights-dir weights
```

```text
weights/
  base/
    config.json
    generation_config.json
    model.safetensors.index.json
    model-00001-of-00002.safetensors
    model-00002-of-00002.safetensors
    tokenizer.json
    tokenizer_config.json
    ... other tokenizer files and license
  adapter/
    adapter_config.json
    adapter_model.safetensors
  weight-sha256.txt
```

### 3. Run the organizer interface offline

Each JSONL row contains an `id` and a `question`. Use the same three arguments for a local run or the organizer evaluator.

```bash
python solve.py --input test_inputs.jsonl --output-dir out --weights-dir weights
python evaluation/validate.py out/predictions.csv test_inputs.jsonl out/generations.jsonl
```

| Output | Contents |
|---|---|
| `predictions.csv` | One `id,answer` row per input, with answers up to 64 characters |
| `generations.jsonl` | Generation records with `id`, `sample`, `n_tokens`, and `text` |
| `run_info.json` | Merged parameter count, weight hashes, settings, token usage, and timing |

### 4. Re-run the official dev evaluation

Use the labeled `dev.jsonl` supplied by the organizer. The preparation script retains only the IDs and questions for inference. The scorer reads gold answers afterward.

```bash
python evaluation/prepare_inputs.py /path/to/dev.jsonl dev-inputs.jsonl
python solve.py --input dev-inputs.jsonl --output-dir out/dev --weights-dir weights
python evaluation/validate.py out/dev/predictions.csv dev-inputs.jsonl out/dev/generations.jsonl
python evaluation/evaluate.py out/dev/predictions.csv /path/to/dev.jsonl --details
```

## Training reproduction

Obtain the official `train.jsonl`, the pinned Qwen3-1.7B base, and the prior rank-8 adapter. Copy the upstream `adapter_config.json` and `adapter_model.safetensors` into `starting-adapter/`. The starting adapter weight SHA-256 is `da0dad5bb08b3fcd110265bfa00e84e472d6988907f7e01ff5bebc30e8641be5`. [Upstream weight dataset, version 1](https://www.kaggle.com/datasets/nivedithaaaaaaaac/small-brain-big-reasoning/versions/1) · [Upstream recipe and logs](https://github.com/cniveditha650/small-brain-big-reasoning)

| Training setting | Value |
|---|---|
| Base revision | `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e` |
| LoRA rank / alpha after expansion | 16 / 32 |
| Frozen LoRA channels | First 8 |
| Training precision | BF16 with an unquantized base |
| Microbatch / gradient accumulation | 1 / 4 |
| Max training sequence length | 768 |
| Optimizer / peak learning rate | AdamW / `4e-5` |
| Seed / completed optimizer updates | 27611 / 1,336 |

```bash
python -m pip install bitsandbytes==0.48.2
python training/fetch_model.py Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --out base
python training/prepare_train.py --train /path/to/train.jsonl --out reproduction/balanced.jsonl --balanced-hard --seed 27611
python training/expand_lora_rank.py --base base --adapter starting-adapter --out reproduction/expanded --rank 16
python training/train.py \
  --base base --data reproduction/balanced.jsonl --out reproduction/rank16 \
  --warm-start reproduction/expanded --rank 16 --preserve-rank 8 --unquantized \
  --cuda-memory-fraction 0.90 --max-length 768 --accumulation 4 \
  --learning-rate 0.00004 --seed 27611 \
  --system-prompt "You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, concisely. Finish with a final line of the form 'ANSWER: <answer>'." \
  --replay-learning-curve logs/learning_curve.jsonl
```

The original learning-rate schedule was time-based. The replay command uses the recorded rate for every update. Different GPU hardware or library versions may yield different weight bytes. The pinned upload and manifest identify the exact evaluated checkpoint. [Training configuration](logs/training_config.json) · [Per-update loss and learning rate](logs/learning_curve.jsonl) · [Training result](logs/training_result.json)

## Repository structure

```text
.
├── README.md
├── Technical_Report.pdf
├── solve.py                 # Offline inference
├── verify_weights.py        # SHA-256 checks
├── weight-sha256.txt
├── requirements.txt
├── training/                # Base fetch, sampling, rank expansion, and training
├── logs/                    # Training configuration, learning curve, and result
└── evaluation/              # Starter-kit scorer, validator, and recorded results
```

## Submission manifest

- **Merged inference parameters:** `1,720,574,976`, with tied embeddings counted once. Before merging, the base and adapter total `1,738,007,552`.
- **Weights revision:** `ce4decdcfeaf47602a961a06138064905b655357`. A private Hugging Face link requires authorized download access. [Pinned files](https://huggingface.co/ranjan-arnav/innov-4minaar-rank16/tree/ce4decdcfeaf47602a961a06138064905b655357)
- **Protocol:** One greedy generation per puzzle, a 1,000-token cap, and automatic batch reduction on CUDA allocation failure.

| Weight file | SHA-256 |
|---|---|
| `base/model-00001-of-00002.safetensors` | `169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5` |
| `base/model-00002-of-00002.safetensors` | `912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9` |
| `adapter/adapter_model.safetensors` | `eccdd278ff4f20444828b3020f395603fe3721f7548b81790250196a77f584ac` |

## Data and provenance

- The organizer’s starter kit provides the official training and dev data and the inference, scorer, and validator templates. Training preparation builds on the [documented Experiment 4 procedure](https://github.com/laasyapriya-code/small-brain-big-reasoning/tree/ecbcb492aa44ca4298ea2f729f0e8d6df6f5b172/experiments/experiment_4).
- The base model is Qwen3-1.7B under Apache 2.0. The residual checkpoint incorporates the prior rank-8 adapter identified under Training reproduction. [Pinned base snapshot](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) · [Base model license](QWEN_LICENSE.txt)
- The selected training mix was checked for exact prompt overlap with the evaluation sets. Codex assisted with implementation, local evaluation, and documentation.
