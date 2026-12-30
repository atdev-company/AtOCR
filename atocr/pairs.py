"""Collect answer pairs for DPO from pages where the model fails.

    python -m atocr.pairs --model runs/my_domain --data train.jsonl --out pairs.jsonl

The model reads its training pages. Three kinds of rows come out:
  loop    the model repeated itself. Rejected is its own answer, cut shortly after the repetition starts, and only the repetition is penalised.
  poor    the score against the label is below --below. Rejected is the whole answer.
  anchor  pages that went well, with the label only. They keep the rest of the model in place.
Use training pages only, never test pages.
"""
import argparse
import random
import re
from collections import Counter
from pathlib import Path

from .check import load
from .evaluate import table_score, text_score
from .training import sample, write_jsonl


def loop_start(text, times=4, longest=400):
    """Where the repetition at the end of a text begins: the first character after one full copy of the repeated piece. None if there is no loop."""
    end = text.rstrip()[:-longest] or text                     # the last copy is often cut off, so look a little before the end
    for size in range(1, min(longest, len(end) // times) + 1):
        piece = end[-size:]
        if end.endswith(piece * times) and size * times >= 40:
            i = len(end) - size
            while i > 0 and end[i - 1] == end[i - 1 + size]:
                i -= 1
            return i + size
    return None


def main():
    ap = argparse.ArgumentParser(description="Collect answer pairs for DPO.")
    ap.add_argument("--model", required=True), ap.add_argument("--data", required=True, nargs="+"), ap.add_argument("--out", required=True)
    ap.add_argument("--below", type=float, default=0, help="also pair pages with a text or table score below this, for example 60")
    ap.add_argument("--anchors", type=int, default=300, help="fewest anchor pages, more if there are more pairs")
    ap.add_argument("--tail", type=int, default=300, help="characters of the repetition that are penalised")
    ap.add_argument("--gpu-memory", type=float, default=0.8), ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rows = [r for f in a.data for r in load(f)]
    answers = sample(a.model, [r["image"] for r in rows], Path(a.out).with_suffix(".answers.jsonl"), temperature=0.0, max_tokens=16384, gpu_memory=a.gpu_memory)
    pairs, good, count = [], [], Counter()
    for r, (answer, *_) in zip(rows, answers):
        text, page = answer["text"], {"image": str(Path(r["image"]).resolve()), "chosen": r["md"].strip()}
        if not answer["stop"]:
            start = loop_start(text)
            if start is None:
                count["cut without a loop, not used"] += 1
            elif re.sub(r"\s+", " ", text[start:start + 60]) in re.sub(r"\s+", " ", r["md"]) and len(text) - start < 200:
                count["repetition is in the label, not used"] += 1
            else:
                pairs.append({**page, "kind": "loop", "rejected": text[:start + a.tail], "start": start})
            continue
        scores = [s for s in (text_score(text, r["md"]), table_score(text, r["md"])) if s is not None]
        if scores and min(scores) < a.below:
            pairs.append({**page, "kind": "poor", "rejected": text, "start": 0})
        elif scores and min(scores) > 85:
            good.append({**page, "kind": "anchor"})
    random.Random(a.seed).shuffle(good)
    out = pairs + good[:max(a.anchors, len(pairs))]
    write_jsonl(a.out, out)
    count.update(r["kind"] for r in out)
    print(f"{len(rows)} pages read. " + ", ".join(f"{k} {n}" for k, n in count.items()))
    if not pairs:
        print("No failures found, so there is nothing to train on.")


if __name__ == "__main__":
    main()
