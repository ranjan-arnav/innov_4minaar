# Primary checkpoint training

This directory contains the three-stage checkpoint's training, merge, and puzzle generation scripts. The notebooks contain the recorded code cells for dataset preparation and orchestration. Notebook outputs and environment account identifiers were removed. [Training run records](../../logs/README.md)

## Inputs

- Pretrained `Qwen3-1.7B` model and tokenizer available locally.
- Organizer starter kit and the stage-specific training files `train_big.jsonl`, `train_polish.jsonl`, and `train_stage3.jsonl`.
- Two CUDA GPUs for the recorded FP16 training configuration. Data-generation notebooks that self-solve examples also use vLLM.

The recorded training environment used Python 3.13.16, PyTorch 2.11.0+cu130, Transformers 5.20.2, and PEFT 0.21.2. The inference package at the repository root has a separate requirements file for the tested laptop runtime.

Verify the prepared stage 1 and 2 data hashes against the corresponding `train_config.json` files. The [stage 3 dataset checksum](../../logs/primary/stage-3/training-data-sha256.txt) identifies the archived stage 3 training file.

## Dataset preparation

The code-only [notebooks](notebooks/) run the dataset preparation in order. `make_data.py`, `mix.py`, `grow.py`, and the modules in `puzzles/` assemble the broader puzzle sets. `self_solve.py` generates model-written solutions. `polish.py` and `explain.py` prepare more explicit walkthroughs, and `stage3_data.py` prepares the targeted third pass.

Use the paths and accelerator settings for your own training environment. The recorded notebook input paths are retained where relevant for reproducibility.

## Train and merge

Run from this directory with the three prepared JSONL files under `data/`. Set `QWEN_BASE` to the path of the local pretrained model. The recorded settings used rank 32 and seed 7.

```bash
torchrun --nproc_per_node 2 train.py --model "$QWEN_BASE" --train data/train_big.jsonl --out stage1-run --epochs 1 --lr 0.00015 --rank 32 --bs 2 --accum 8 --max-len 1792 --seed 7
python merge.py --model "$QWEN_BASE" --adapter stage1-run/adapter --strength 1.0 --out stage1

torchrun --nproc_per_node 2 train.py --model stage1/base --train data/train_polish.jsonl --out stage2-run --epochs 1 --lr 0.0001 --rank 32 --bs 1 --accum 16 --max-len 1792 --seed 7
python merge.py --model stage1/base --adapter stage2-run/adapter --strength 1.0 --out stage2

torchrun --nproc_per_node 2 train.py --model stage2/base --train data/train_stage3.jsonl --out stage3-run --epochs 1 --lr 0.0001 --rank 32 --bs 1 --accum 16 --max-len 1792 --seed 7
python merge.py --model stage2/base --adapter stage3-run/adapter --strength 1.0 --out weights
```

The published checkpoint is the reference for exact weight bytes. Evaluate the resulting merged files with the [primary repository workflow](../../README.md#execution-commands).
