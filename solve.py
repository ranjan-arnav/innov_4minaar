# %% [markdown]
# # Small Brain, Big Reasoning — submission template
# Develop and test this on Kaggle. For the final run the organisers execute it as a script,
# **offline**, on their GPU server (1x NVIDIA RTX 4000 Ada, 20 GB):
#
#     python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
#
# `weights/` is your weights download (Kaggle Dataset/Model or Hugging Face repo, as given in the submission
# form). This template expects `weights/base/` (base model) and, optionally, `weights/adapter/` (LoRA).
# The whole run, model loading included, must finish within 120 minutes.
#
# * Total <= 2.0B parameters (base model + any unmerged adapter).
# * Only the first 1,024 generated tokens per puzzle are read; the last `ANSWER: ...` line is used.
# * No solvers, parsers, tools or internet at inference — the model must produce the answer.
# * Answers must be a single line of <= 64 characters (see `validate.py`).

# %%
import csv, glob, hashlib, json, os, platform, re, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

BASE_MODEL = None
ADAPTER = None
OUTPUT = None
WEIGHTS_ROOT = None
MAX_NEW_TOKENS = 1000
CUDA_MEMORY_FRACTION = 0.88
BATCH = 14                                      # halved automatically on CUDA out-of-memory
TIME_LIMIT_S = 110 * 60                          # stop starting new batches after this (limit 120 min); files are still written
REPLICAS = None                                  # None = one model copy per visible GPU
LOOP_REPEATS = 4                                 # stop a sequence once one reasoning line repeats this often (0 = off)
RETRY_EMPTY = False
LONG_FALLBACK = False
SYSTEM = ("You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
          "concisely. Finish with a final line of the form 'ANSWER: <answer>'.")
# Same rule as the official scorer (evaluate.py): the text after the LAST "ANSWER:".
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def extract_answer(text):
    m = ANSWER_RE.findall(text or "")
    ans = m[-1].strip().splitlines()[0].strip() if m else ""
    n = NESTED_RE.match(ans)
    while n:  # "Final Answer:\nANSWER: X" -> X
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return ans[:64]  # the validator rejects answers longer than 64 characters


def weight_hashes():
    """SHA-256 of every weight file used (base model + adapter). Must match the hashes in your submission form."""
    out = {}
    for root in [BASE_MODEL] + ([ADAPTER] if ADAPTER else []):
        for p in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
            if p.endswith((".safetensors", ".bin", ".pt", ".gguf")):
                h = hashlib.sha256()
                with open(p, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 24), b""):
                        h.update(chunk)
                relative = os.path.relpath(p, WEIGHTS_ROOT).replace(os.sep, "/")
                out[relative] = h.hexdigest()
    return out


def load_model(device=0):
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # transformers >= 4.56 takes `dtype`; older versions only know `torch_dtype` (and would silently load fp32)
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, device_map={"": device}, local_files_only=True, **{dtype_kw: torch.float16},
    )
    if ADAPTER:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, ADAPTER, local_files_only=True)
    if n_params(model) > 2_000_000_000:
        raise ValueError(f"Model and adapter exceed 2B parameters: {n_params(model):,}")
    if ADAPTER:
        model = model.merge_and_unload(safe_merge=True)
    return tok, model.eval()


def n_params(model):
    """Unique parameters, the count used by the 2.0B rule (tied embeddings count once)."""
    return sum(p.numel() for p in model.parameters())


def prompt(tok, q):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}]
    try:  # Qwen3: non-thinking mode (thinking traces rarely fit in 1,024 tokens)
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


class LoopStop(StoppingCriteria):
    """Ends a sequence that is stuck in a loop (the same line >= LOOP_REPEATS times). Such outputs almost never
    reach an ANSWER line within 1,024 tokens, but they keep the whole batch running to the token cap."""

    def __init__(self, tok, prompt_len, every=32):
        self.tok, self.prompt_len, self.every = tok, prompt_len, every

    def __call__(self, input_ids, scores, **kwargs):
        done = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        n = input_ids.shape[1] - self.prompt_len
        if n < 128 or n % self.every:
            return done
        for i, t in enumerate(self.tok.batch_decode(input_ids[:, self.prompt_len:], skip_special_tokens=True)):
            lines = [l.strip() for l in t.splitlines()[:-1] if len(l.strip()) >= 20]  # complete lines only
            if lines and max(Counter(lines).values()) >= LOOP_REPEATS:
                done[i] = True
        return done


@torch.no_grad()
def generate(tok, model, questions, sample=False, max_new_tokens=None):
    enc = tok(
        [prompt(tok, q) for q in questions], return_tensors="pt", padding=True, add_special_tokens=False,
    ).to(model.device)
    stop = StoppingCriteriaList([LoopStop(tok, enc["input_ids"].shape[1])] if LOOP_REPEATS else [])
    decoding = {"temperature": 0.5, "top_p": 0.9, "top_k": 20} if sample else {}
    gen = model.generate(**enc, max_new_tokens=max_new_tokens or MAX_NEW_TOKENS, do_sample=sample, pad_token_id=tok.pad_token_id,
                         stopping_criteria=stop, **decoding)
    gen = gen[:, enc["input_ids"].shape[1]:].tolist()
    eos = model.generation_config.eos_token_id
    stop_ids = {*eos} if isinstance(eos, list) else {eos}
    stop_ids.add(tok.pad_token_id)
    lens = [next((i + 1 for i, token in enumerate(g) if token in stop_ids), len(g)) for g in gen]
    return [tok.decode(g[:n], skip_special_tokens=True) for g, n in zip(gen, lens)], lens


def run_shard(k, tok, model, rows, order, answers, gens, t0, snapshot_dir=None):
    n_tok, bs, b, t_gen = 0, BATCH, 0, time.time()
    while b < len(order):
        if time.time() - t0 > TIME_LIMIT_S:
            print(f"[gpu{k}] TIME LIMIT: {len(order) - b} puzzles left unanswered")
            break
        idx = order[b:b + bs]
        try:
            texts, lens = generate(tok, model, [rows[i]["question"] for i in idx])
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
        else:
            n_tok += sum(lens)
            for i, t, n in zip(idx, texts, lens):
                answers[rows[i]["id"]] = extract_answer(t)
                gens[rows[i]["id"]] = [{"id": rows[i]["id"], "sample": 0, "n_tokens": n, "text": t}]
            if snapshot_dir is not None:
                with open(os.path.join(snapshot_dir, f"partial-predictions-{k}.jsonl"), "a", encoding="utf-8") as stream:
                    for i in idx:
                        identifier = rows[i]["id"]
                        stream.write(json.dumps({"id": identifier, "answer": answers[identifier]}, ensure_ascii=False) + "\n")
            b += len(idx)
            dt = time.time() - t_gen
            print(f"[gpu{k}] {b}/{len(order)} done, {dt:.0f}s, {n_tok / dt:.0f} tok/s, mean {n_tok / b:.0f} tok/puzzle", flush=True)
            continue
        torch.cuda.empty_cache()
        bs = max(1, bs // 2)
        print(f"[gpu{k}] CUDA allocation failed, reducing batch size to {bs}", flush=True)
    if RETRY_EMPTY or LONG_FALLBACK:
        pending = []
        for i in order[:b]:
            identifier = rows[i]["id"]
            if LONG_FALLBACK:
                if gens[identifier][0]["n_tokens"] >= MAX_NEW_TOKENS:
                    pending.append(i)
            elif not answers[identifier]:
                pending.append(i)
        cursor = 0
        while cursor < len(pending) and time.time() - t0 <= TIME_LIMIT_S:
            idx = pending[cursor:cursor + bs]
            try:
                texts, lens = generate(
                    tok, model, [rows[i]["question"] for i in idx],
                    sample=RETRY_EMPTY, max_new_tokens=1024 if LONG_FALLBACK else MAX_NEW_TOKENS,
                )
            except torch.cuda.OutOfMemoryError:
                if bs == 1:
                    raise
            else:
                for i, t, n in zip(idx, texts, lens):
                    identifier = rows[i]["id"]
                    answers[identifier] = extract_answer(t) or answers[identifier]
                    gens[identifier].append({"id": identifier, "sample": 1, "n_tokens": n, "text": t})
                n_tok += sum(lens)
                cursor += len(idx)
                continue
            torch.cuda.empty_cache()
            bs = max(1, bs // 2)
        print(f"[gpu{k}] retried {cursor}/{len(pending)} answers", flush=True)
    return n_tok


def solve(input_path, output_path=OUTPUT, snapshot_progress=False):
    t0 = time.time()
    with open(input_path, encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected a nonempty input with unique puzzle IDs")
    n_gpu = torch.cuda.device_count()
    if not n_gpu:
        raise RuntimeError("CUDA is required")
    torch.manual_seed(27331)
    if CUDA_MEMORY_FRACTION is not None:
        for device in range(n_gpu):
            torch.cuda.set_per_process_memory_fraction(CUDA_MEMORY_FRACTION, device)
    reps = REPLICAS or max(1, n_gpu)
    models = [load_model(k % n_gpu) for k in range(reps)]  # own tokenizer per replica (thread safety)
    print(f"{reps} model replica(s) on {n_gpu} GPU(s) loaded in {time.time() - t0:.0f}s; {len(rows)} puzzles")
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["question"]))
    answers, gens = {}, {}
    snapshot_dir = None
    if snapshot_progress:
        snapshot_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(snapshot_dir, exist_ok=True)
        for k in range(reps):
            with open(os.path.join(snapshot_dir, f"partial-predictions-{k}.jsonl"), "w", encoding="utf-8"):
                pass
    with ThreadPoolExecutor(reps) as ex:  # generate() releases the GIL inside CUDA kernels
        futs = [ex.submit(run_shard, k, *models[k], rows, order[k::reps], answers, gens, t0, snapshot_dir) for k in range(reps)]
        n_tok = sum(f.result() for f in futs)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r in rows:
            w.writerow([r["id"], answers.get(r["id"], "")])
    # One line per generation call: {id, sample, n_tokens, text}. Several samples per puzzle (voting) -> sample 0, 1, ...
    with open(os.path.join(os.path.dirname(os.path.abspath(output_path)), "generations.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            for generation in gens.get(r["id"], []):
                f.write(json.dumps(generation, ensure_ascii=False) + "\n")
    info = {"n_params": n_params(models[0][1]), "base_model": BASE_MODEL, "adapter": ADAPTER,
            "weight_sha256": weight_hashes(), "n_puzzles": len(rows), "n_answered": sum(bool(a) for a in answers.values()),
            "retry_empty": RETRY_EMPTY, "long_fallback": LONG_FALLBACK, "max_new_tokens": MAX_NEW_TOKENS,
            "mean_generated_tokens": n_tok / max(1, len(rows)), "replicas": reps,
            "gpus": [torch.cuda.get_device_name(k) for k in range(n_gpu)],
            "initial_batch_size": BATCH,
            "cuda_memory_fraction": CUDA_MEMORY_FRACTION,
            "peak_cuda_reserved_bytes": [torch.cuda.max_memory_reserved(k) for k in range(n_gpu)],
            "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
            "wall_seconds": round(time.time() - t0, 1)}
    with open(os.path.join(os.path.dirname(os.path.abspath(output_path)), "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"parameters: {info['n_params']:,} (limit 2,000,000,000)")
    print(f"wrote {output_path}: {sum(1 for a in answers.values() if a)}/{len(rows)} non-empty answers, "
          f"mean {n_tok / len(rows):.0f} generated tokens/puzzle, total {time.time() - t0:.0f}s")
    return output_path


def main():
    import argparse

    global BASE_MODEL, ADAPTER, OUTPUT, WEIGHTS_ROOT
    parser = argparse.ArgumentParser(description="Run the Innov-AI-tion submission offline.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--weights-dir", required=True)
    args = parser.parse_args()
    WEIGHTS_ROOT = os.path.abspath(args.weights_dir)
    BASE_MODEL = os.path.join(WEIGHTS_ROOT, "base")
    ADAPTER = os.path.join(WEIGHTS_ROOT, "adapter")
    OUTPUT = os.path.join(args.output_dir, "predictions.csv")
    for path in (os.path.join(BASE_MODEL, "config.json"), os.path.join(ADAPTER, "adapter_config.json")):
        if not os.path.isfile(path):
            parser.error(f"Required weight configuration is missing: {path}")
    solve(args.input, OUTPUT)


if __name__ == "__main__":
    main()
