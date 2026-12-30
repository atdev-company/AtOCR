"""Fine-tune AtOCR on your own pages, on one GPU.

    python -m atocr.finetune --model <model_dir> --data my_pages.jsonl --out runs/my_domain

my_pages.jsonl holds one page per line: {"image": "page.png", "md": "# Title ..."}. Image paths are relative to the file.
The language model is trained and the vision encoder stays frozen. The result is a complete model folder.
"""
import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from torch.utils.checkpoint import checkpoint
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForImageTextToText, AutoProcessor

from . import MAX_PIXELS, MIN_PIXELS, PROMPT

LORA_LAYERS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj|in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)"


class Pages(Dataset):
    def __init__(self, rows, processor, max_len):
        self.rows, self.processor, self.max_len = rows, processor, max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(row["image"]) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        question = self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        size = {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS}
        n = self.processor(text=[question], images=[image], images_kwargs=size, return_tensors="pt")["input_ids"].shape[1]
        x = self.processor(text=[question + row["md"].strip() + "<|im_end|>"], images=[image], images_kwargs=size, return_tensors="pt")
        if x["input_ids"].shape[1] > self.max_len:
            return None
        x["labels"] = x["input_ids"].clone()
        x["labels"][:, :n] = -100
        return dict(x)


def loss_of(model, batch, chunk=512):
    """Summed cross-entropy over the answer. The vocabulary has 248K entries, so the logits are made in chunks."""
    labels = batch.pop("labels")[0, 1:]
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    hidden = base.model(**batch)[0][0, :-1]
    keep = labels != -100
    hidden, labels = hidden[keep], labels[keep]

    def part(h, y):
        return F.cross_entropy(base.lm_head(h).float(), y, reduction="sum")

    return sum(checkpoint(part, hidden[i:i + chunk], labels[i:i + chunk], use_reentrant=False) for i in range(0, len(labels), chunk)), len(labels)


def save(model, source, out):
    """Write bf16 weights and copy every other file from the starting model."""
    out.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(out)
    for f in Path(source).iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name not in ("README.md", "model.safetensors.index.json"):
            shutil.copyfile(f, out / f.name)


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
    lr = a.lr or (1e-4 if a.lora else 1e-6)
    random.seed(a.seed), torch.manual_seed(a.seed)
    if not Path(a.model).is_dir():
        raise SystemExit(f"{a.model} is not a folder. Download the weights first.")

    rows = []
    for f in map(Path, a.data):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows.append({"image": str(f.parent / r["image"]), "md": r["md"]})
    order = []
    for _ in range(a.epochs):
        order += random.sample(rows, len(rows))
    steps = math.ceil(len(order) / a.batch)
    if not steps:
        raise SystemExit("No pages in the data files.")

    processor = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa")
    for name, p in model.named_parameters():
        if "visual" in name:
            p.requires_grad_(False)
    if a.lora:
        from peft import LoraConfig, get_peft_model

        model = get_peft_model(model, LoraConfig(r=a.lora, lora_alpha=2 * a.lora, target_modules=LORA_LAYERS))
    model.cuda().train()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    weights = [p for p in model.parameters() if p.requires_grad]
    print(f"{len(rows)} pages, {steps} steps, {sum(p.numel() for p in weights) / 1e6:.0f}M trained weights", flush=True)
    opt = torch.optim.AdamW(weights, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    warmup = max(1, min(30, steps // 10))
    plan = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / steps)) + 1e-3))

    loader = iter(DataLoader(Pages(order, processor, a.max_len), batch_size=None, num_workers=a.workers))
    skipped, start = 0, time.time()
    for step in range(steps):
        total, tokens = 0.0, 0
        for _ in range(min(a.batch, len(order) - step * a.batch)):
            batch = next(loader)
            if batch is None:
                skipped += 1
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, n = loss_of(model, {k: v.cuda(non_blocking=True) for k, v in batch.items()})
            loss.backward()
            total, tokens = total + loss.item(), tokens + n
        if not tokens:
            continue
        for p in weights:
            if p.grad is not None:
                p.grad /= tokens
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        opt.step(), opt.zero_grad(set_to_none=True), plan.step()
        print(f"step {step + 1}/{steps}  loss {total / tokens:.4f}  {time.time() - start:.0f} s", flush=True)
    save(model, a.model, Path(a.out))
    print(f"Saved to {a.out}. Pages skipped because they are too long: {skipped}")


if __name__ == "__main__":
    main()
