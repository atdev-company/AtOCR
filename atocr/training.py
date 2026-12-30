"""Shared parts of the training scripts: page encoding, losses, optimizer, saving, and sampling answers with vLLM."""
import json
import math
import shutil
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from . import MAX_PIXELS, MIN_PIXELS, PROMPT
from .infer import load as open_image

IGNORE = -100


class Encoder:
    """Turns (image, answer) into one training example. Only answer tokens get labels."""

    def __init__(self, model_dir, max_len=12288):
        from transformers import AutoProcessor

        self.processor, self.max_len, self.cache = AutoProcessor.from_pretrained(model_dir), max_len, OrderedDict()
        self.tokenizer = self.processor.tokenizer
        self.end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        self.question = self.processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def ids(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def page(self, image):
        if image not in self.cache:
            size = {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS}
            self.cache[image] = dict(self.processor(text=[self.question], images=[open_image(image, None)], images_kwargs=size, return_tensors="pt"))
            if len(self.cache) > 4:
                self.cache.popitem(last=False)
        return self.cache[image]

    def __call__(self, image, answer, end=True, skip=0):
        """answer: text or token ids. end: the answer stops here. skip: the first tokens are context without loss. None if too long."""
        ids = list(self.ids(answer.strip()) if isinstance(answer, str) else answer)
        if end and (not ids or ids[-1] != self.end):
            ids.append(self.end)
        page = self.page(image)
        n = page["input_ids"].shape[1]
        if n + len(ids) > self.max_len or not ids:
            return None
        tail, out = torch.tensor(ids)[None], {}
        for k, v in page.items():
            if k not in ("input_ids", "attention_mask") and torch.is_tensor(v) and v.dim() == 2 and v.shape == (1, n):
                v = torch.cat([v, torch.zeros((1, len(ids)), dtype=v.dtype)], 1)     # per-token inputs are 0 for text
            out[k] = v
        out["input_ids"] = torch.cat([page["input_ids"], tail], 1)
        out["attention_mask"] = torch.ones_like(out["input_ids"])
        out["labels"] = out["input_ids"].clone()
        out["labels"][:, :n + skip] = IGNORE
        return out


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def load_model(path, dtype=torch.float32, train_vision=False):
    """A model on the GPU. Weights in 32 bits, because steps of 1e-6 vanish in 16 bits."""
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(path, dtype=dtype, attn_implementation="sdpa").cuda()
    model.config.use_cache = False
    if dtype != torch.float32:
        return model.eval().requires_grad_(False)
    for name, p in model.named_parameters():
        p.requires_grad_(train_vision or "visual" not in name)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    return model.train()


def hidden_states(model, batch):
    """Hidden states that predict the answer tokens, and those tokens."""
    batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
    labels = batch.pop("labels")[0, 1:]
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = base.model(**batch)[0][0, :-1]
    keep = labels != IGNORE
    return hidden[keep], labels[keep]


def nll(model, batch, chunk=512):
    """Summed negative log-probability of the answer and its length. The vocabulary has 248K entries, so the logits are made in chunks."""
    hidden, labels = hidden_states(model, batch)
    head = (model.get_base_model() if hasattr(model, "get_base_model") else model).lm_head

    def part(h, y):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = head(h)
        return F.cross_entropy(logits.float(), y, reduction="sum")

    parts = [checkpoint(part, hidden[i:i + chunk], labels[i:i + chunk], use_reentrant=False) for i in range(0, len(labels), chunk)]
    return sum(parts), len(labels)


class Optimizer:
    """AdamW with warm-up, cosine decay and gradient clipping. Vision weights, if trained, get a tenth of the learning rate."""

    def __init__(self, model, lr, steps, warmup=30, vision_share=0.1):
        text, vision = [], []
        for name, p in model.named_parameters():
            if p.requires_grad:
                (vision if "visual" in name else text).append(p)
        self.weights = text + vision
        groups = [{"params": text, "lr": lr}] + ([{"params": vision, "lr": lr * vision_share}] if vision else [])
        self.opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
        warmup = max(1, min(warmup, steps // 10))
        self.plan = torch.optim.lr_scheduler.LambdaLR(self.opt, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * min(s / steps, 1))) + 1e-3))

    def step(self, divide_by=1):
        for p in self.weights:
            if p.grad is not None and divide_by != 1:
                p.grad /= divide_by
        torch.nn.utils.clip_grad_norm_(self.weights, 1.0)
        self.opt.step(), self.opt.zero_grad(set_to_none=True), self.plan.step()


def save(model, source, out):
    """Write a complete model folder with bf16 weights. The model in memory is not changed, except that LoRA weights are merged."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "merge_and_unload"):
        model = model.merge_and_unload()
    weights = {k: v.detach().to(torch.bfloat16) for k, v in model.state_dict().items()}
    if model.lm_head.weight is model.get_input_embeddings().weight:
        weights.pop("lm_head.weight")                            # the same matrix as the input embeddings, stored once
    model.save_pretrained(out, state_dict=weights)
    for f in Path(source).iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name not in ("README.md", "model.safetensors.index.json"):
            shutil.copyfile(f, out / f.name)
    return out


def sample(model_dir, images, out, n=1, temperature=0.7, max_tokens=8192, gpu_memory=0.8, seed=0):
    """Answers of a saved model in a separate process, so that vLLM gives its memory back. One list of {ids, text, stop} per image."""
    out = Path(out)
    write_jsonl(out, [{"image": x} for x in images])
    args = {"model": str(model_dir), "file": str(out), "n": n, "temperature": temperature, "max_tokens": max_tokens, "gpu_memory": gpu_memory, "seed": seed}
    with open(out.with_suffix(".log"), "w") as log:
        code = subprocess.run([sys.executable, "-m", "atocr.training", json.dumps(args)], stdout=log, stderr=subprocess.STDOUT).returncode
    if code:
        raise SystemExit(f"Sampling failed, see {out.with_suffix('.log')}")
    return [r["answers"] for r in read_jsonl(out)]


def _sample(model, file, n, temperature, max_tokens, gpu_memory, seed):
    from vllm import SamplingParams

    from .infer import Parser

    rows, parser = read_jsonl(file), Parser(model, gpu_memory=gpu_memory)
    # top_k 20: without a cut the model sometimes drifts into other languages at this temperature
    how = SamplingParams(n=n, temperature=temperature, max_tokens=max_tokens, seed=seed, **({"top_k": 20, "top_p": 0.95} if temperature else {}))
    for i in range(0, len(rows), 256):
        part = rows[i:i + 256]
        for r, answers in zip(part, parser.generate([open_image(r["image"], None) for r in part], how)):
            r["answers"] = [{"ids": list(a.token_ids), "text": a.text.strip(), "stop": a.finish_reason == "stop"} for a in answers]
    write_jsonl(file, rows)


if __name__ == "__main__":
    _sample(**json.loads(sys.argv[1]))
