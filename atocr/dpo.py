"""Preference training (DPO): prefer the label over the model's own bad answer.

    python -m atocr.dpo --model runs/my_domain --pairs pairs.jsonl --out runs/my_domain_dpo

Loss per pair: DPO against the starting model, plus the ordinary loss on the good answer (RPO). Rows without "rejected" only get the ordinary loss.
"""
import argparse
import math
import random
import time

import torch
import torch.nn.functional as F

from .training import Encoder, Optimizer, load_model, nll, read_jsonl, save


def encode(encoder, row):
    """(good answer, bad answer or None), or None if the page is too long."""
    good = encoder(row["image"], row["chosen"])
    if "rejected" not in row:
        return good and (good, None)
    text, start = row["rejected"], row.get("start", 0)
    full, before, skip = encoder.ids(text), encoder.ids(text[:start]), 0
    while skip < min(len(full) - 1, len(before)) and full[skip] == before[skip]:
        skip += 1
    bad = encoder(row["image"], full, end=row.get("kind") != "loop", skip=skip)          # a loop never ended, so no end token
    return good and bad and (good, bad)


def main():
    ap = argparse.ArgumentParser(description="Preference training on answer pairs.")
    ap.add_argument("--model", required=True), ap.add_argument("--pairs", required=True), ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-6), ap.add_argument("--epochs", type=int, default=2), ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--beta", type=float, default=0.1, help="strength of the preference")
    ap.add_argument("--alpha", type=float, default=1.0, help="weight of the ordinary loss on the good answer")
    ap.add_argument("--max-len", type=int, default=12288), ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed), torch.manual_seed(a.seed)
    encoder, model = Encoder(a.model, a.max_len), load_model(a.model, train_vision=True)

    rows, start = [], time.time()                                # first pass: log-probabilities under the starting model
    model.eval()
    with torch.no_grad():
        for r in read_jsonl(a.pairs):
            if both := encode(encoder, r):
                rows.append((r, both[1] and [-nll(model, x)[0].item() for x in both]))
    model.train()
    if not rows:
        raise SystemExit("No usable pairs.")
    order = [x for _ in range(a.epochs) for x in random.sample(rows, len(rows))]
    steps = math.ceil(len(order) / a.batch)
    opt = Optimizer(model, a.lr, steps, warmup=5)
    print(f"{sum(bool(ref) for _, ref in rows)} pairs, {sum(not ref for _, ref in rows)} anchors, {steps} steps, {time.time() - start:.0f} s", flush=True)

    for step in range(steps):
        part, wins, pairs, total = order[step * a.batch:(step + 1) * a.batch], 0, 0, 0.0
        for r, ref in part:
            good, bad = encode(encoder, r)
            good_nll, n = nll(model, good)
            loss = a.alpha * good_nll / n
            if ref:
                bad_nll, _ = nll(model, bad)
                margin = a.beta * ((-good_nll - ref[0]) - (-bad_nll - ref[1]))
                loss = loss - F.logsigmoid(margin)
                wins, pairs = wins + int(margin.item() > 0), pairs + 1
            (loss / len(part)).backward()
            total += loss.item()
        opt.step()
        print(f"step {step + 1}/{steps}  loss {total / len(part):.4f}  moved the right way {wins}/{pairs}  {time.time() - start:.0f} s", flush=True)
    save(model, a.model, a.out)
    print(f"Saved to {a.out}")


if __name__ == "__main__":
    main()
