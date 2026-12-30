"""Supervised fine-tuning (SFT) on your own pages, on one GPU.

    python -m atocr.finetune --model atocr-model --data my_pages.jsonl --out runs/my_domain

my_pages.jsonl holds one page per line: {"image": "page.png", "md": "# Title ..."}. Image paths are relative to the file.
The language model is trained and the vision encoder stays frozen. The result is a complete model folder.
"""
import argparse
import math
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .check import load
from .training import Encoder, Optimizer, load_model, nll, save

LORA_LAYERS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"


class Pages(Dataset):
    def __init__(self, rows, encoder):
        self.rows, self.encoder = rows, encoder

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.encoder(self.rows[i]["image"], self.rows[i]["md"])


def main():
    ap = argparse.ArgumentParser(description="Fine-tune AtOCR on your own pages.")
    ap.add_argument("--model", required=True, help="folder with the weights to start from")
    ap.add_argument("--data", required=True, nargs="+", help="one or more .jsonl files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lora", type=int, default=0, help="LoRA rank, 0 trains all language-model weights")
    ap.add_argument("--lr", type=float, help="default 1e-6, with LoRA 1e-4")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32, help="pages per optimizer step")
    ap.add_argument("--max-len", type=int, default=12288, help="longer pages are skipped")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed), torch.manual_seed(a.seed)
    if not Path(a.model).is_dir():
        raise SystemExit(f"{a.model} is not a folder. Download the weights first.")
    rows = [r for f in a.data for r in load(f)]
    order = [r for _ in range(a.epochs) for r in random.sample(rows, len(rows))]
    steps = math.ceil(len(order) / a.batch)
    if not steps:
        raise SystemExit("No pages in the data files.")

    encoder, model = Encoder(a.model, a.max_len), load_model(a.model)
    if a.lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r=a.lora, lora_alpha=2 * a.lora, target_modules=LORA_LAYERS))
    opt = Optimizer(model, a.lr or (1e-4 if a.lora else 1e-6), steps)
    print(f"{len(rows)} pages, {steps} steps, {sum(p.numel() for p in opt.weights) / 1e6:.0f}M trained weights", flush=True)

    loader = iter(DataLoader(Pages(order, encoder), batch_size=None, num_workers=a.workers))
    skipped, start = 0, time.time()
    for step in range(steps):
        total, tokens = 0.0, 0
        for _ in range(min(a.batch, len(order) - step * a.batch)):
            batch = next(loader)
            if batch is None:
                skipped += 1
                continue
            loss, n = nll(model, batch)
            loss.backward()
            total, tokens = total + loss.item(), tokens + n
        if tokens:
            opt.step(divide_by=tokens)
            print(f"step {step + 1}/{steps}  loss {total / tokens:.4f}  {time.time() - start:.0f} s", flush=True)
    save(model, a.model, a.out)
    print(f"Saved to {a.out}. Pages skipped because they are too long: {skipped}")


if __name__ == "__main__":
    main()
