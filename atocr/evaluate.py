"""Score a model on your own test pages and compare it with an earlier one.

    python -m atocr.evaluate --model atocr-model --data test.jsonl --out before.json
    python -m atocr.evaluate --model runs/my_domain --data test.jsonl --out after.json --compare before.json

Text: 100 minus the edit distance in percent, tags, tables and descriptions removed.
Tables: F1 over pairs of neighbouring cells, so both the values and their place in the table count.
"""
import argparse
import json
import random
import re
from collections import Counter

from .check import grids, load, looped

BLOCKS = re.compile(r"<(page_header|page_footer|page_number|picture_description)\b[^>]*>.*?</\1>", re.S)


def _text(md):
    md, n = BLOCKS.sub(" ", md), 1
    while n:
        md, n = re.subn(r"<table\b(?:(?!<table\b).)*?</table>", " ", md, flags=re.S)
    return re.sub(r"[\s#*•·-]+", "", re.sub(r"</?[a-z_]+\b[^>]*>", " ", md))


def text_score(md, truth):
    from rapidfuzz.distance import Levenshtein

    a, b = _text(md), _text(truth)
    return 100 * (1 - Levenshtein.normalized_distance(a, b)) if b else None


def _pairs(md):
    out = Counter()
    for grid, texts, *_ in grids(md):
        for (r, c), i in grid.items():
            for way, j in (("right", grid.get((r, c + 1))), ("down", grid.get((r + 1, c)))):
                if j is not None and j != i:
                    out[way, texts[i], texts[j]] += 1
    return out


def table_score(md, truth):
    a, b = _pairs(md), _pairs(truth)
    return 200 * sum((a & b).values()) / (sum(a.values()) + sum(b.values())) if b else None


def interval(diffs, n=2000):
    rng = random.Random(0)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(n))
    return means[int(n * 0.025)], means[int(n * 0.975)]


def main():
    ap = argparse.ArgumentParser(description="Score a model on your own test pages.")
    ap.add_argument("--model", required=True), ap.add_argument("--data", required=True), ap.add_argument("--out", required=True)
    ap.add_argument("--compare", help="result file of an earlier model on the same pages")
    ap.add_argument("--gpu-memory", type=float, default=0.8)
    a = ap.parse_args()
    from .infer import Parser
    from .infer import load as open_page

    rows, parser, result = load(a.data), Parser(a.model, gpu_memory=a.gpu_memory), {}
    for i in range(0, len(rows), 256):
        part = rows[i:i + 256]
        for r, (md, reason) in zip(part, parser.parse([open_page(r["image"], None) for r in part])):
            result[r["image"]] = {"text": text_score(md, r["md"]), "table": table_score(md, r["md"]),
                                  "looped": reason == "length" or looped(md), "md": md}
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    old = json.load(open(a.compare, encoding="utf-8")) if a.compare else {}
    if old and set(old) != set(result):
        raise SystemExit("The two results are not from the same pages.")
    for k in ("text", "table"):
        pages = [p for p in result if result[p][k] is not None]
        if not pages:
            continue
        mean = sum(result[p][k] for p in pages) / len(pages)
        line = f"{k:6} {mean:6.2f}  ({len(pages)} pages)"
        if old:
            d = [result[p][k] - old[p][k] for p in pages]
            line += "  change {:+.2f}, 95% interval {:+.2f} to {:+.2f}".format(sum(d) / len(d), *interval(d))
        print(line)
    print(f"looped {sum(v['looped'] for v in result.values())} of {len(result)} pages" + (f", before {sum(v['looped'] for v in old.values())}" if old else ""))
    worst = sorted((v[k], p, k) for p, v in result.items() for k in ("text", "table") if v[k] is not None)[:5]
    print("Look at these first:", *(f"  {k} {s:.1f}  {p}" for s, p, k in worst), sep="\n")


if __name__ == "__main__":
    main()
