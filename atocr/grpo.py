"""Reinforcement learning (GRPO): sample several answers per page, score them, and make the better ones more likely.

    python -m atocr.grpo --model runs/my_domain --data train.jsonl --out runs/my_domain_rl --rounds 30

Reward: text and table score against the label, 0 for loops and cut answers, and less for answers that leave text out.
Your own reward: --reward my_rewards:invoice_total, a function (answer, label) -> number from 0 to 1.
"""
import argparse
import importlib
import json
import random
import re
import sys
import time
from pathlib import Path

import torch

from .check import load, looped
from .evaluate import _text, table_score, text_score
from .training import Encoder, Optimizer, load_model, nll, sample, save


def _letters(md):
    return re.sub(r"\s+", "", re.sub(r"</?[a-z_]+\b[^>]*>", "", md))


def page_reward(answer, label):
    """0 to 1. Text and tables count by their share of the label."""
    if not answer or looped(answer):
        return 0.0
    text, table = text_score(answer, label), table_score(answer, label)
    if text is None and table is None:
        return 0.0
    share = len(_text(label)) / max(len(_letters(label)), 1)
    score = text if table is None else table if text is None else share * text + (1 - share) * table
    covered = len(_letters(answer)) / max(len(_letters(label)), 1)
    return score / 100 * min(1.0, covered / 0.85)                # stopping early must not pay


def main():
    ap = argparse.ArgumentParser(description="Reinforcement learning with a score as the reward.")
    ap.add_argument("--model", required=True), ap.add_argument("--data", required=True, nargs="+"), ap.add_argument("--out", required=True)
    ap.add_argument("--reward", help="module:function(answer, label) -> 0 to 1")
    ap.add_argument("--rounds", type=int, default=30), ap.add_argument("--pages", type=int, default=64, help="pages per round")
    ap.add_argument("--answers", type=int, default=8, help="answers per page"), ap.add_argument("--steps", type=int, default=2, help="optimizer steps per round")
    ap.add_argument("--lr", type=float, default=1e-6), ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--label-weight", type=float, default=0.0, help="weight of the ordinary loss on the label, holds the model in place")
    ap.add_argument("--max-tokens", type=int, default=8192), ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--gpu-memory", type=float, default=0.4, help="share for sampling, next to the optimizer state")
    ap.add_argument("--save-every", type=int, default=10), ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    reward = page_reward
    if a.reward:
        module, name = a.reward.split(":")
        reward = getattr(importlib.import_module(module), name)
    rng, out = random.Random(a.seed), Path(a.out)
    rows = [r for f in a.data for r in load(f)]
    if not rows:
        raise SystemExit("No pages in the data files.")
    encoder, model = Encoder(a.model, a.max_len), load_model(a.model)
    opt = Optimizer(model, a.lr, a.rounds * a.steps, warmup=3 * a.steps)
    queue = []
    for turn in range(a.rounds):
        start = time.time()
        while len(queue) < a.pages:
            queue += rng.sample(rows, len(rows))
        pages, queue = queue[:a.pages], queue[a.pages:]
        now = save(model, a.model, out / "current")
        model.cpu(), torch.cuda.empty_cache()                    # room for vLLM
        groups = sample(now, [r["image"] for r in pages], out / "answers.jsonl", a.answers, a.temperature, a.max_tokens, a.gpu_memory, a.seed + turn)
        model.cuda()

        todo, rewards = [], []
        for r, answers in zip(pages, groups):
            got = [float(reward(x["text"], r["md"])) if x["stop"] else 0.0 for x in answers]
            rewards += got
            mean = sum(got) / len(got)
            if max(got) - min(got) > 1e-6:                       # a group where all answers are equally good teaches nothing
                todo += [(r, x, g - mean) for x, g in zip(answers, got)]
        rng.shuffle(todo)
        size = -(-len(todo) // a.steps)
        for i in range(0, len(todo), max(size, 1)):
            part = todo[i:i + size]
            for r, x, advantage in part:
                batch = encoder(r["image"], x["ids"], end=x["stop"])
                if batch is not None and advantage:
                    loss, _ = nll(model, batch)
                    (advantage * loss / 4096 / len(part)).backward()          # one fixed length for all, so long answers are not favoured
            if a.label_weight:
                labels = {r["image"]: r for r, *_ in part}
                for r in labels.values():
                    batch = encoder(r["image"], r["md"])
                    if batch is not None:
                        loss, n = nll(model, batch)
                        (a.label_weight * loss / n / len(labels)).backward()
            opt.step()
        cut = sum(not x["stop"] for g in groups for x in g)
        line = {"round": turn + 1, "reward": round(sum(rewards) / len(rewards), 4), "cut": cut, "answers used": len(todo), "seconds": round(time.time() - start)}
        print(json.dumps(line), flush=True)
        if (turn + 1) % a.save_every == 0 and turn + 1 < a.rounds:
            save(model, a.model, out / f"round{turn + 1}")
    save(model, a.model, out / "final")
    print(f"Saved to {out / 'final'}")


if __name__ == "__main__":
    main()
