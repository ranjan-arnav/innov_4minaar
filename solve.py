"""Run the primary Innov 4minaar checkpoint on local weights."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList


SYSTEM = ("You solve reasoning puzzles. Work through the puzzle in short, clear steps and check each step against the "
          "given facts. End with one line 'ANSWER: <answer>' that holds only the answer.")
ANSWER = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract(text):
    matches = ANSWER.findall(text)
    answer = matches[-1].strip() if matches else ""
    while nested := NESTED.match(answer):
        answer = nested.group(1).strip()
    return re.sub(r"^[*_`\"'\s]+|[*_`\"'\s.]+$", "", answer)[:64]


class RepetitionStop(StoppingCriteria):
    def __init__(self, tokenizer, prompt_length):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length

    def __call__(self, ids, _scores, **_kwargs):
        from collections import Counter
        size = ids.shape[1] - self.prompt_length
        finished = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
        if size >= 128 and size % 32 == 0:
            traces = self.tokenizer.batch_decode(ids[:, self.prompt_length:], skip_special_tokens=True)
            for index, text in enumerate(traces):
                counts = Counter(line for line in text.splitlines()[:-1] if len(line) > 20)
                finished[index] = bool(counts) and max(counts.values()) >= 4
        return finished


def verify_weights(base, adapter=None):
    expected = {
        base / "model.safetensors": "91dedd6a2d14d48f5787fcc0481fd83cac4458210289657eb95ba98e54591c6f",
    }
    if adapter is not None:
        expected[adapter / "adapter_model.safetensors"] = "2190517160d8ff5157b9b0d574c937819703389c1a116e993270a417693a4d75"
    for path, digest in expected.items():
        with path.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected weight SHA-256: {path}")
    return {f"base/{path.name}" if path == base / "model.safetensors" else f"adapter/{path.name}": digest
            for path, digest in expected.items()}


def solve(args, with_adapter=False):
    started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required.")
    torch.cuda.set_per_process_memory_fraction(0.84)
    base = args.weights_dir / "base"
    adapter = (args.adapter_dir or args.weights_dir / "adapter") if with_adapter else None
    hashes = verify_weights(base, adapter)
    tokenizer = AutoTokenizer.from_pretrained(base, padding_side="left", local_files_only=True)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16, local_files_only=True).to("cuda")
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True).merge_and_unload()
    model.eval()
    with args.input.open(encoding="utf-8-sig") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    prompts = []
    for row in rows:
        messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["question"]}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompts.append(tokenizer.encode(text, add_special_tokens=False))
    order = sorted(range(len(prompts)), key=lambda index: len(prompts[index]))
    generations = [None] * len(rows)
    batch = args.batch
    done = 0
    while done < len(order):
        indices = order[done:done + batch]
        encoded = tokenizer.pad({"input_ids": [prompts[index] for index in indices]}, return_tensors="pt").to("cuda")
        prefix = encoded.input_ids.shape[1]
        try:
            with torch.no_grad():
                result = model.generate(
                    **encoded, do_sample=False, max_new_tokens=args.max_new, pad_token_id=tokenizer.pad_token_id,
                    stopping_criteria=StoppingCriteriaList([RepetitionStop(tokenizer, prefix)]),
                )
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
        else:
            for index, tokens in zip(indices, result[:, prefix:], strict=True):
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                size = int((tokens != tokenizer.pad_token_id).sum())
                generations[index] = {"id": rows[index]["id"], "sample": 0, "n_tokens": size, "text": text}
            done += len(indices)
            if done == len(order) or done // 35 > (done - len(indices)) // 35:
                print(f"{done}/{len(order)} questions", flush=True)
            continue
        del encoded
        batch = max(1, batch // 2)
        torch.cuda.empty_cache()
        print(f"Reducing CUDA batch size to {batch}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "answer"])
        writer.writerows((row["id"], extract(row["text"])) for row in generations)
    with (args.output_dir / "generations.jsonl").open("w", encoding="utf-8") as handle:
        for row in generations:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    info = {
        "n_puzzles": len(rows), "initial_batch_size": args.batch, "final_batch_size": batch,
        "max_new_tokens": args.max_new, "wall_seconds": round(time.monotonic() - started, 1),
        "mean_generated_tokens": sum(row["n_tokens"] for row in generations) / max(1, len(rows)),
        "n_params": sum(parameter.numel() for parameter in model.parameters()),
        "weight_sha256": hashes,
    }
    (args.output_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def main(with_adapter=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    if with_adapter:
        parser.add_argument("--adapter-dir", type=Path, help="Use an adapter downloaded to a separate folder")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=7 if with_adapter else 10)
    parser.add_argument("--max-new", type=int, default=1000 if with_adapter else 1024)
    args = parser.parse_args()
    if args.batch < 1 or not 1 <= args.max_new <= 1024:
        parser.error("Use a positive batch size and a token cap from 1 to 1,024.")
    solve(args, with_adapter)


if __name__ == "__main__":
    main()
