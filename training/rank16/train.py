"""Reproducible QLoRA fine-tuning with loss on the assistant completion."""
import argparse
import importlib.metadata
import json
import math
from pathlib import Path
from random import Random
import time

from common import SYSTEM, answer_line, dump_json, messages, puzzle_text, read_jsonl, sha256, weight_hashes
from long_run import atomic_json, prevent_idle_sleep, record_validation, save_checkpoint, validate


def encoded_examples(tokenizer, rows, mode, max_length, thinking=False, system=SYSTEM):
    eos = tokenizer.eos_token_id
    examples = []
    for row in rows:
        answer = str(row["answer"]).strip()
        if not answer or "\n" in answer:
            raise ValueError(f"Invalid answer in {row.get('id', row.get('puzzle', 'unknown row'))}")
        trace = str(row.get("solution", row.get("reasoning", ""))).strip()
        if answer_line(trace):
            trace = trace.rpartition("ANSWER:")[0].rstrip()
        answer_only = f"ANSWER: {answer}"
        prompt_text = tokenizer.apply_chat_template(
            messages(puzzle_text(row), system), tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
        )
        if thinking:
            think_start = "" if prompt_text.rstrip().endswith("<think>") else "<think>\n"
            full_completion = f"{think_start}{trace}\n</think>\n\n{answer_only}"
            short_completion = f"{think_start}\n</think>\n\n{answer_only}"
        else:
            full_completion = f"{trace}\n{answer_only}" if trace else answer_only
            short_completion = answer_only
        prompt = tokenizer.encode(prompt_text, add_special_tokens=False)
        full_target = tokenizer.encode(full_completion, add_special_tokens=False) + [eos]
        if len(prompt) + len(full_target) > max_length:
            continue
        text = short_completion if mode == "answer" else full_completion
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        answer_offset = text.rindex("ANSWER: ") + len("ANSWER: ")
        first_answer_token = next(index for index, (_, stop) in enumerate(encoded.offset_mapping) if stop > answer_offset)
        examples.append((prompt + encoded.input_ids + [eos], len(prompt), first_answer_token))
    return examples


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("answer", "trace"), default="trace")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=640)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1.5e-4)
    parser.add_argument("--answer-weight", type=float, default=1.0)
    parser.add_argument("--system-prompt", help="Keep the prompt used by a warm-start adapter")
    parser.add_argument("--unquantized", action="store_true", help="Fine-tune LoRA against the full bf16 or fp16 base")
    parser.add_argument("--preserve-rank", type=int, help="Train only the extra channels of an expanded LoRA adapter")
    parser.add_argument("--cuda-memory-fraction", type=float)
    parser.add_argument("--seed", type=int, default=27331)
    parser.add_argument("--hours", type=float)
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--checkpoint-seconds", type=float, default=900)
    parser.add_argument("--eval-seconds", type=float, default=2700)
    parser.add_argument("--target-modules", nargs="+")
    parser.add_argument("--replay-learning-curve", type=Path, help="Use the recorded learning rate for each optimizer step")
    return parser.parse_args()


def main():
    args = arguments()
    recorded_rates = None
    if args.replay_learning_curve is not None:
        if args.hours or args.resume:
            raise ValueError("Learning-rate replay requires a fresh, fixed-step run")
        curve = list(read_jsonl(args.replay_learning_curve))
        if not curve or any(row["step"] != i for i, row in enumerate(curve, 1)):
            raise ValueError("The recorded curve must contain sequential steps starting at one")
        recorded_rates = [float(row["lr"]) for row in curve]
        if any(not math.isfinite(rate) or rate < 0 for rate in recorded_rates):
            raise ValueError("The recorded learning rates must be finite and nonnegative")
        args.steps = len(recorded_rates)
    if min(args.steps, args.accumulation, args.rank, args.max_length) < 1 or min(args.learning_rate, args.answer_weight) <= 0:
        raise ValueError("Training hyperparameters must be positive")
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, get_cosine_schedule_with_warmup, set_seed

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for QLoRA")
    if args.cuda_memory_fraction is not None:
        if not 0 < args.cuda_memory_fraction <= 1:
            raise ValueError("CUDA memory fraction must be above zero and at most one")
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction, 0)
    if args.preserve_rank is not None and (args.preserve_rank < 1 or not args.warm_start):
        raise ValueError("Preserving rank requires a positive rank and an expanded warm-start adapter")
    set_seed(args.seed)
    randomizer = Random(args.seed)
    if args.resume and not args.hours:
        raise ValueError("Resume requires a time-budgeted run")
    if args.hours is not None and min(args.hours, args.checkpoint_seconds, args.eval_seconds) <= 0:
        raise ValueError("Training hours and checkpoint intervals must be positive")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    logs = args.out / "logs"
    logs.mkdir(exist_ok=args.resume)
    latest_path = logs / "latest.json"
    latest = json.loads(latest_path.read_text(encoding="utf-8")) if args.resume else None
    resume_dir = Path(latest["checkpoint"]) if latest else None
    if resume_dir is not None:
        completed = sorted(
            path.parent for path in (args.out / "checkpoints").glob("step-*/optimizer.pt")
            if path.parent.name.removeprefix("step-").isdigit()
        )
        if completed and completed[-1].name > resume_dir.name:
            resume_dir = completed[-1]
    if args.hours:
        (args.out / "checkpoints").mkdir(exist_ok=True)
        prevent_idle_sleep(True)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    rows = [row for path in args.data for row in read_jsonl(path)]
    system = args.system_prompt or SYSTEM
    examples = encoded_examples(tokenizer, rows, args.mode, args.max_length, args.thinking, system)
    if not examples:
        raise ValueError("No examples fit the token limit")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    config = {
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
            if key not in ("data", "resume")
            and (key not in ("target_modules", "system_prompt", "preserve_rank", "cuda_memory_fraction") or value is not None)
            and (key != "unquantized" or value)
        } | {"data": [str(path) for path in args.data]},
        "base_hashes": weight_hashes(args.base),
        "data_sha256": {str(path): sha256(path) for path in args.data},
        "examples": len(examples), "skipped_examples": len(rows) - len(examples),
        "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda, "dtype": str(dtype),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate")
        },
    }
    if args.warm_start:
        config["warm_start_hashes"] = weight_hashes(args.warm_start)
    if args.replay_learning_curve:
        config["replay_learning_curve_sha256"] = sha256(args.replay_learning_curve)
    validation_rows = list(read_jsonl(args.validation)) if args.validation else []
    if args.validation:
        config["validation_sha256"] = sha256(args.validation)
    config_path = logs / "training_config.json"
    if args.resume:
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Training configuration changed since the saved checkpoint")
    else:
        dump_json(config_path, config)
    print(f"Training on {config['gpu']} with {len(examples)} examples and {dtype}", flush=True)
    started = time.perf_counter()
    model_options = {}
    if not args.unquantized:
        model_options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype,
        )
    base = AutoModelForCausalLM.from_pretrained(
        args.base, local_files_only=True, dtype=dtype, device_map={"": 0},
        attn_implementation="sdpa", **model_options,
    )
    base.config.use_cache = False
    if args.unquantized:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        base = prepare_model_for_kbit_training(
            base, gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        # The tied embedding and output head are frozen. Keep them in compute dtype.
        base.get_input_embeddings().weight.data = base.get_input_embeddings().weight.data.to(dtype)
        base.get_output_embeddings().weight.data = base.get_output_embeddings().weight.data.to(dtype)
    source = resume_dir or args.warm_start
    if source:
        model = PeftModel.from_pretrained(base, source, is_trainable=True, local_files_only=True).train()
    else:
        model = get_peft_model(base, LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0,
            target_modules=args.target_modules or ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
            task_type="CAUSAL_LM",
        )).train()
    model.print_trainable_parameters()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if args.preserve_rank is not None:
        old_rank = args.preserve_rank

        def zero_prefix(gradient, axis):
            masked = gradient.clone()
            masked.narrow(axis, 0, old_rank).zero_()
            return masked

        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.endswith(".lora_A.default.weight") and parameter.shape[0] > old_rank:
                parameter.register_hook(lambda gradient: zero_prefix(gradient, 0))
            elif name.endswith(".lora_B.default.weight") and parameter.shape[1] > old_rank:
                parameter.register_hook(lambda gradient: zero_prefix(gradient, 1))
            else:
                raise ValueError(f"Unexpected trainable tensor in expanded adapter: {name}")
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate,
                                  weight_decay=0 if args.preserve_rank is not None else .01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, args.steps // 20), args.steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    indices = list(range(len(examples)))
    cursor = len(indices)
    target_tokens = 0
    processed_tokens = 0
    training_seconds = 0.0
    step = 0
    budget = args.hours * 3600 if args.hours else None
    curve_path = logs / "learning_curve.jsonl"
    if resume_dir:
        state = torch.load(resume_dir / "optimizer.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        randomizer.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        indices, cursor = state["indices"], state["cursor"]
        step, training_seconds = state["step"], state["training_seconds"]
        processed_tokens, target_tokens = state["processed_tokens"], state["target_tokens"]
        prior = (row for row in read_jsonl(curve_path) if row["step"] <= step) if curve_path.exists() else ()
        recovered = curve_path.with_suffix(".tmp")
        with recovered.open("w", encoding="utf-8") as stream:
            for row in prior:
                stream.write(json.dumps(row) + "\n")
        recovered.replace(curve_path)
        print(f"Resuming step {step} after {training_seconds/3600:.2f} training hours.", flush=True)

    def checkpoint():
        return save_checkpoint(args.out, step, model, {
            "step": step, "training_seconds": training_seconds,
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "indices": indices, "cursor": cursor,
            "processed_tokens": processed_tokens, "target_tokens": target_tokens,
            "python_rng": randomizer.getstate(), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(),
        })

    last_checkpoint = training_seconds
    last_eval = 0.0
    if budget and not resume_dir:
        checkpoint()
        if validation_rows:
            record_validation(args.out, 0, validate(model, tokenizer, validation_rows, args.seed, system))
    if resume_dir and validation_rows and (logs / "validation.jsonl").exists():
        last_eval = max(row.get("training_seconds", 0.0) for row in read_jsonl(logs / "validation.jsonl"))
    if budget and validation_rows and not (logs / "best.json").exists():
        record_validation(args.out, step, validate(model, tokenizer, validation_rows, args.seed, system) | {
            "training_seconds": training_seconds,
        })

    optimizer.zero_grad(set_to_none=True)
    with curve_path.open("a" if resume_dir else "w", encoding="utf-8") as stream:
        while (training_seconds < budget) if budget else (step < args.steps):
            step += 1
            step_started = time.perf_counter()
            if recorded_rates is not None:
                optimizer.param_groups[0]["lr"] = recorded_rates[step - 1]
            elif budget:
                progress = min(1.0, training_seconds / budget)
                scale = min(1.0, step / 80.0) * (0.15 + 0.85 * (1 + math.cos(math.pi * progress)) / 2)
                optimizer.param_groups[0]["lr"] = scale * args.learning_rate
            total = torch.zeros((), device="cuda")
            for _ in range(args.accumulation):
                if cursor == len(indices):
                    randomizer.shuffle(indices)
                    cursor = 0
                tokens, prefix, first_answer_token = examples[indices[cursor]]
                cursor += 1
                ids = torch.tensor(tokens, dtype=torch.long, device="cuda")[None, :]
                positions = torch.arange(prefix - 1, len(tokens) - 1, device="cuda")
                with torch.autocast(device_type="cuda", dtype=dtype):
                    logits = model(input_ids=ids, logits_to_keep=positions).logits
                    if args.answer_weight == 1:
                        loss = F.cross_entropy(logits[0].float(), ids[0, prefix:])
                    else:
                        losses = F.cross_entropy(logits[0].float(), ids[0, prefix:], reduction="none")
                        weights = torch.ones_like(losses)
                        weights[first_answer_token:-1] = args.answer_weight
                        loss = (losses * weights).sum() / weights.sum()
                scaler.scale(loss / args.accumulation).backward()
                total += loss.detach()
                target_tokens += len(tokens) - prefix
                processed_tokens += len(tokens)
            lr = optimizer.param_groups[0]["lr"]
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            original_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if not budget and recorded_rates is None and scaler.get_scale() >= original_scale:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            if budget:
                torch.cuda.synchronize()
            elapsed_step = time.perf_counter() - step_started
            training_seconds += elapsed_step
            step_loss = float(total / args.accumulation)
            if not math.isfinite(step_loss):
                raise RuntimeError(f"Non-finite training loss at step {step}")
            metrics = {
                "step": step, "loss": step_loss, "lr": lr,
                "gradient_norm": float(grad_norm), "seconds": round(time.perf_counter() - started, 2),
                "target_tokens": target_tokens, "processed_tokens": processed_tokens,
                "training_seconds": training_seconds,
            }
            stream.write(json.dumps(metrics) + "\n")
            stream.flush()
            if step == 1 or step % 10 == 0 or step == args.steps:
                print(metrics, flush=True)
            if budget:
                final_step = training_seconds >= budget
                eval_due = validation_rows and (final_step or training_seconds - last_eval >= args.eval_seconds)
                if final_step or eval_due or training_seconds - last_checkpoint >= args.checkpoint_seconds:
                    checkpoint()
                    last_checkpoint = training_seconds
                if eval_due:
                    record_validation(args.out, step, validate(model, tokenizer, validation_rows, args.seed, system) | {
                        "training_seconds": training_seconds,
                    })
                    last_eval = training_seconds
    adapter_dir = args.out / "adapter"
    model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    atomic_json(logs / "training_result.json", {
        "gpu_hours": (training_seconds if budget else time.perf_counter() - started) / 3600,
        "gpu": config["gpu"], "step": step,
        "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
        "adapter_hashes": weight_hashes(adapter_dir),
    })
    if budget:
        prevent_idle_sleep(False)


if __name__ == "__main__":
    main()
