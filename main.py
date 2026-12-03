"""Adaptive LoRA Merging: one domain-incremental run, saved as <out>/results.json.

    python main.py --config configs/pacs.yaml --seed 1 --out results/main/pacs/seed1

Config values can be overridden with --set key.sub=value (the value is read as YAML).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from alm.train import run  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mem-gb", type=float, help="cap PyTorch's GPU memory (for a shared GPU)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text())
    for assignment in args.set:
        key, value = assignment.split("=", 1)
        *path, last = key.split(".")
        node = config
        for part in path:
            node = node[part]
        node[last] = yaml.safe_load(value)

    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        if args.mem_gb:
            total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30
            torch.cuda.set_per_process_memory_fraction(min(1.0, args.mem_gb / total), torch.cuda.current_device())

    result = run(config, args.seed, args.device, lambda message: print(message, flush=True))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(result, indent=1))
    if args.device.startswith("cuda"):
        print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")


if __name__ == "__main__":
    main()
