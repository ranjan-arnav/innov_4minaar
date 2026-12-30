"""Validation and checkpoint tools for extended local training runs."""
from collections import defaultdict
import json
import os

from common import SYSTEM, answer_line, dump_json, messages
from score_proxy import normalize


def make_prompt(tokenizer, puzzle, thinking, system):
    return tokenizer.apply_chat_template(
        messages(puzzle, system), tokenize=False, add_generation_prompt=True, enable_thinking=thinking,
    )


def atomic_json(path, payload):
    partial = path.with_suffix(".tmp")
    dump_json(partial, payload)
    partial.replace(path)


def save_checkpoint(root, step, model, state):
    import torch

    directory = root / "checkpoints" / f"step-{step:06d}"
    temporary = directory.with_name(directory.name + ".pending")
    temporary.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(temporary, safe_serialization=True)
    torch.save(state, temporary / "optimizer.pt")
    temporary.replace(directory)
    atomic_json(root / "logs" / "latest.json", {
        "checkpoint": str(directory), "step": step, "training_seconds": state["training_seconds"],
    })
    return directory


def prevent_idle_sleep(enabled):
    if os.name == "nt":
        from ctypes import windll

        windll.kernel32.SetThreadExecutionState(0x80000001 if enabled else 0x80000000)


def validate(model, tokenizer, rows, seed, system=SYSTEM):
    import torch

    totals = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    batches = 4
    valid = 0
    previous_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    model.eval()
    try:
        dtype = model.get_input_embeddings().weight.dtype
        with torch.random.fork_rng(devices=[0]), torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            torch.manual_seed(seed)
            for start in range(0, len(rows), batches):
                group = rows[start:start + batches]
                encoded = tokenizer(
                    [make_prompt(tokenizer, row["puzzle"], True, system) for row in group],
                    return_tensors="pt", padding=True, add_special_tokens=False, return_token_type_ids=False,
                ).to("cuda")
                generated = model.generate(
                    **encoded, max_new_tokens=256, use_cache=True,
                    do_sample=True, temperature=0.2, top_p=0.95, top_k=20,
                    pad_token_id=tokenizer.pad_token_id,
                )
                answers = tokenizer.batch_decode(
                    generated[:, encoded.input_ids.shape[1]:], skip_special_tokens=True,
                )
                for row, text in zip(group, answers, strict=True):
                    prediction = answer_line(text)
                    valid += bool(prediction)
                    hits = totals[row["split"]][row["family"]]
                    hits[0] += bool(prediction) and normalize(row["answer"]) == normalize(prediction)
                    hits[1] += 1
    finally:
        model.train()
        tokenizer.padding_side = previous_padding
    macro = {
        split: sum(correct / count for correct, count in families.values()) / len(families)
        for split, families in totals.items()
    }
    return {
        "objective": macro["seen"] ** .3 * macro["harder"] ** .3 * macro["unseen"] ** .4,
        "macro_accuracy": macro, "valid_answers": valid, "examples": len(rows),
        "family_counts": {split: dict(totals[split]) for split in totals},
    }


def record_validation(root, step, metric):
    metric["step"] = step
    validation = root / "logs" / "validation.jsonl"
    with validation.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(metric) + "\n")
    best_path = root / "logs" / "best.json"
    best = json.loads(best_path.read_text(encoding="utf-8")) if best_path.exists() else None
    rank = (metric["objective"], metric["macro_accuracy"]["state"])
    if best is None or rank > (best["objective"], best["macro_accuracy"]["state"]):
        atomic_json(best_path, metric)
    print(f"Validation at step {step}: {json.dumps(metric['macro_accuracy'])} objective={metric['objective']:.4f}", flush=True)
