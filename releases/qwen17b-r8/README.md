# Innov 4minaar Qwen 1.7B Rank 8

Arnav Ranjan fine-tuned a rank-8 LoRA adapter for short, worked solutions to logic and aptitude puzzles. The frozen starting point was the published, merged Qwen3-1.7B checkpoint documented by Mythili D, Srivarshini G, and Subhasree LK. [Starting checkpoint and training documentation](https://github.com/varshinii15/iit-hack-ml/tree/a8d52cf56b99939fa8120454f95690a5fae398d6)

## Official development results

| Run | Correct | Blank | Mean generated tokens |
| --- | ---: | ---: | ---: |
| Starting checkpoint, one pass, 1,024-token cap | 756/1,000 (75.6%) | 5 | 202.86 |
| Rank-8 continuation, one pass, 1,000-token cap | 721/1,000 (72.1%) | 2 | 163.63 |

The rank-8 run passed the official validator and took 32 minutes 42 seconds to generate on an RTX 4050 Laptop GPU. The batch size was 7 throughout. The starting checkpoint remains the stronger option by aggregate accuracy. The continuation improved direction, blood relations, and series. [Family scores](evaluation.txt)

## Training

The full pass used 25,469 official training examples and no official dev examples. Selection favored direction, blood relations, and series. The adapter used rank 8, alpha 16, BF16 training, a 768-token limit, and four examples per optimizer update. The objective applies loss to the solution, with twice the weight on final-answer tokens. The learning rate peaked at 0.000025 and decayed to 0.00000375 for the continuation that finished the pass. Total training was 6,368 optimizer steps and 3.539 GPU hours.

## Setup and run

1. Install a CUDA-enabled PyTorch build. The benchmark used Python 3.13.5, PyTorch 2.8.0+cu128, Transformers 5.5.0, PEFT 0.18.0, and Accelerate 1.16.0. Install the Python dependencies with `python -m pip install -r requirements.txt` from this folder.
2. Follow the starting checkpoint’s **Submitted weights** instructions to obtain its version-1 weights. Place its model and tokenizer files in `weights/base/`. Get `adapter_config.json` and `adapter_model.safetensors` from the [pinned Hugging Face release](https://huggingface.co/ranjan-arnav/innov-4minaar-qwen17b-r8/tree/9015068ee8beadce2d586a11597b6ceb39086b56) and place them in `weights/adapter/`. This release requires an account with download access.
3. Supply a JSONL file with `id` and `question` fields. Run the solver from this folder.

```sh
python solve.py --input test_inputs.jsonl --output-dir out --weights-dir weights
```

The solver verifies the base and adapter SHA-256 digests, runs greedy decoding with the Qwen non-thinking chat template, and writes `predictions.csv`, `generations.jsonl`, and `run_info.json`. The merged model contains 1,720,574,976 parameters. Defaults are batch 7 and 1,000 generated tokens. Allocation failures reduce the batch size.

See [weight-sha256.txt](weight-sha256.txt) for the expected digests.
