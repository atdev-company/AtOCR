"""On-policy distillation: the model writes answers, and teachers show it better word probabilities for each content type.

    python -m atocr.distill --model atocr-model --data train.jsonl --out runs/distilled \\
        --teacher default=teachers/general --teacher table=teachers/table --teacher chart=teachers/chart

Content types: chart, diagram, picture, table, formula, checkbox, page (header, footer and number). "default" gets everything else.
A teacher can be any size, but it must share the tokenizer and the image settings of the model and understand the AtOCR prompt,
for example a larger Qwen3.5 model that you fine-tuned with atocr.finetune. All teachers stay on the GPU in bf16.
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from .check import load
from .training import Encoder, Optimizer, hidden_states, load_model, nll, sample, save

OPEN = {
    "chart": (rb'<figure data-type="chart">', b"</figure>"),
    "diagram": (rb'<figure data-type="flow_chart">', b"</figure>"),
    "picture": (rb'<figure data-type="(?!chart"|flow_chart")[^"]*">', b"</figure>"),
    "table": (rb"<table\b[^>]*>", b"</table>"),
    "formula": (rb"\$\$", b"$$"),
    "checkbox": (rb"<checkbox_(?:un)?selected>", None),
    "page": (rb"<page_(?:header|footer|number)>", None),
}


def byte_map():
    """The GPT-2 style table that byte-level tokenizers use to write bytes as characters."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in keep]
    return {**{chr(b): b for b in keep}, **{chr(256 + i): b for i, b in enumerate(rest)}}


def token_bytes(tokenizer, ids, table=byte_map()):
    added = tokenizer.get_added_vocab()
    return [t.encode() if t in added or any(c not in table for c in t) else bytes(table[c] for c in t) for t in tokenizer.convert_ids_to_tokens(ids)]


def spans(data, kinds):
    """Parts of the answer as (start, end, kind). The outermost part wins, so a table inside a chart belongs to the chart."""
    found = []
    for kind in kinds:
        opening, closing = OPEN[kind]
        for m in re.finditer(opening, data):
            close = closing or m.group().replace(b"<", b"</", 1)
            pos, depth = m.end(), 1
            while depth:                                          # tables can hold tables
                end = data.find(close, pos)
                if end < 0:
                    pos = len(data)
                    break
                inner = re.compile(opening).search(data, pos, end) if kind == "table" else None
                depth, pos = (depth + 1, inner.end()) if inner else (depth - 1, end + len(close))
            found.append((m.start(), pos, kind))
    out, last = [], 0
    for s in sorted(found, key=lambda x: (x[0], -x[1])):
        if s[0] >= last:
            out.append(s)
            last = s[1]
    return out


def route(pieces, kinds):
    """The content type of every token."""
    todo, out, pos = spans(b"".join(pieces), kinds), [], 0
    for piece in pieces:
        while todo and todo[0][1] <= pos:
            todo.pop(0)
        out.append(todo[0][2] if todo and todo[0][0] <= pos else "default")
        pos += len(piece)
    return out


def distance(h, head, h_teacher, head_teacher, k, cap):
    """Reverse KL per token over the k most likely tokens of the student, capped so that a few tokens cannot dominate."""
    with torch.no_grad():
        top = (h.float() @ head.float().t()).topk(k, dim=-1).indices
        teacher = torch.einsum("nd,nkd->nk", h_teacher.float(), head_teacher[top].float()).log_softmax(-1)
    student = torch.einsum("nd,nkd->nk", h.float(), head[top].float()).log_softmax(-1)
    return (student.exp() * (student - teacher)).sum(-1).clamp(max=cap).sum()


def main():
    ap = argparse.ArgumentParser(description="On-policy distillation from one or more teachers.")
    ap.add_argument("--model", required=True), ap.add_argument("--data", required=True, nargs="+"), ap.add_argument("--out", required=True)
    ap.add_argument("--teacher", required=True, action="append", help="type=folder, can be given several times")
    ap.add_argument("--rounds", type=int, default=4), ap.add_argument("--pages", type=int, default=2560, help="pages per round")
    ap.add_argument("--lr", type=float, default=2e-6), ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--top", type=int, default=16, help="tokens compared at each position"), ap.add_argument("--cap", type=float, default=0.5)
    ap.add_argument("--label-weight", type=float, default=0.1, help="weight of the ordinary loss on the label")
    ap.add_argument("--temperature", type=float, default=0.7), ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-len", type=int, default=14000)
    ap.add_argument("--gpu-memory", type=float, default=0.4, help="share for sampling"), ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    where = dict(t.split("=", 1) for t in a.teacher)
    if "default" not in where or set(where) - set(OPEN) - {"default"}:
        raise SystemExit(f"Give a default teacher. Other types: {', '.join(OPEN)}")
    rows, rng, out = [r for f in a.data for r in load(f)], random.Random(a.seed), Path(a.out)
    encoder = Encoder(a.model, a.max_len)
    for t in set(where.values()):
        if Encoder(t).tokenizer.get_vocab() != encoder.tokenizer.get_vocab():
            raise SystemExit(f"{t} has a different tokenizer than the model.")
    model = load_model(a.model)
    folders = {t: load_model(t, torch.bfloat16).cpu() for t in set(where.values())}
    a.pages = min(a.pages, len(rows))
    steps = -(-a.pages // a.batch)
    opt = Optimizer(model, a.lr, steps * a.rounds, warmup=5)
    head = model.lm_head.weight
    for turn in range(a.rounds):
        pages = rng.sample(rows, a.pages)
        now = save(model, a.model, out / "current")
        model.cpu(), torch.cuda.empty_cache()
        answers = sample(now, [r["image"] for r in pages], out / "answers.jsonl", 1, a.temperature, a.max_tokens, a.gpu_memory, a.seed + turn)
        model.cuda(), [t.cuda() for t in folders.values()]
        start = time.time()
        for step in range(steps):
            part = []
            for r, (x, *_) in list(zip(pages, answers))[step * a.batch:(step + 1) * a.batch]:
                batch = encoder(r["image"], x["ids"], end=True) if x["stop"] else None             # cut answers are left out
                if batch is not None:
                    ids = batch["input_ids"][batch["labels"] != -100].tolist()
                    label = encoder(r["image"], r["md"]) if a.label_weight else None
                    part.append((batch, route(token_bytes(encoder.tokenizer, ids), [k for k in where if k != "default"]), label))
            if not part:
                continue
            tokens = sum(len(kinds) for _, kinds, _ in part)
            label_tokens = sum(int((x["labels"] != -100).sum()) for *_, x in part if x is not None)
            total, by_kind = 0.0, {}
            for batch, kinds, label in part:
                h, _ = hidden_states(model, batch)
                loss = 0.0
                for folder, teacher in folders.items():
                    at = torch.tensor([i for i, k in enumerate(kinds) if where.get(k, where["default"]) == folder], device="cuda")
                    if not len(at):
                        continue
                    with torch.no_grad():
                        h_teacher = hidden_states(teacher, batch)[0][at]
                    for i in range(0, len(at), 256):
                        loss = loss + checkpoint(distance, h[at[i:i + 256]], head, h_teacher[i:i + 256], teacher.lm_head.weight, a.top, a.cap, use_reentrant=False)
                (loss / tokens).backward()
                total += loss.item()
                for k in kinds:
                    by_kind[k] = by_kind.get(k, 0) + 1
                if label is not None:
                    loss, _ = nll(model, label)
                    (a.label_weight * loss / label_tokens).backward()
            opt.step()
            print(json.dumps({"round": turn + 1, "step": step + 1, "distance": round(total / tokens, 4), "tokens": by_kind, "seconds": round(time.time() - start)}), flush=True)
        [t.cpu() for t in folders.values()]
        save(model, a.model, out / f"round{turn + 1}")
    print(f"Saved to {out / f'round{a.rounds}'}")


if __name__ == "__main__":
    main()
