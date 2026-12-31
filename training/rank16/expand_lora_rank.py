"""Add zero-initial-output capacity to a standard PEFT LoRA adapter."""

import argparse
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from common import dump_json, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--seed", type=int, default=27331)
    args = parser.parse_args()

    config = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if (config["peft_type"] != "LORA" or config.get("use_rslora") or config.get("use_dora")
            or config.get("rank_pattern") or config.get("alpha_pattern")):
        raise ValueError("Expected a standard LoRA adapter with uniform rank and scaling")
    old_rank = config["r"]
    extra_rank = args.rank - old_rank
    alpha, remainder = divmod(config["lora_alpha"] * args.rank, old_rank)
    if extra_rank <= 0 or remainder:
        raise ValueError("The new rank must be larger and preserve the exact LoRA scaling ratio")

    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(args.seed)
    source = args.adapter / "adapter_model.safetensors"
    old = load_file(source)
    expanded = {}
    for name, tensor in sorted(old.items()):
        if name.endswith(".lora_A.weight") and tensor.ndim == 2 and tensor.shape[0] == old_rank:
            bound = 1 / math.sqrt(tensor.shape[1])
            extra = torch.empty((extra_rank, tensor.shape[1]), dtype=tensor.dtype)
            extra.uniform_(-bound, bound, generator=rng)
            expanded[name] = torch.cat((tensor, extra), dim=0)
        elif name.endswith(".lora_B.weight") and tensor.ndim == 2 and tensor.shape[1] == old_rank:
            extra = tensor.new_zeros((tensor.shape[0], extra_rank))
            expanded[name] = torch.cat((tensor, extra), dim=1)
        else:
            raise ValueError(f"Unexpected LoRA tensor {name}: {tuple(tensor.shape)}")

    config.update(r=args.rank, lora_alpha=alpha, base_model_name_or_path=str(args.base))
    args.out.mkdir(parents=True, exist_ok=False)
    target = args.out / source.name
    save_file(expanded, target, metadata={"format": "pt"})
    dump_json(args.out / "adapter_config.json", config)
    dump_json(args.out / "expansion.json", {
        "source": str(source), "source_sha256": sha256(source), "expanded_sha256": sha256(target),
        "original_rank": old_rank, "expanded_rank": args.rank, "seed": args.seed,
    })
    print(f"Expanded {len(expanded)} tensors from rank {old_rank} to {args.rank}; new B columns are zero")


if __name__ == "__main__":
    main()
