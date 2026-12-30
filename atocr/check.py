"""Check training or test pages before you use them.

    python -m atocr.check train.jsonl --test test.jsonl

Errors should be fixed. Warnings are worth a look. With --test, pages that are in both files are errors.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

from PIL import Image

PAIRED = ("table", "tr", "td", "th", "caption", "footnote", "figure", "figcaption", "picture_text", "picture_description",
          "checkbox_selected", "checkbox_unselected", "page_header", "page_footer", "page_number")
FIGURES = ("chart", "flow_chart", "natural_image", "infographic", "map", "screenshot_from_computer", "stamp", "signature", "logo", "qr_code", "bar_code", "other")


class _Tables(HTMLParser):
    """Collects every table, inner ones too, as rows of [text, rowspan, colspan]."""

    def __init__(self):
        super().__init__()
        self.done, self.open = [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "table":
            self.open.append({"rows": [], "cell": None})
        elif self.open and tag == "tr":
            self.open[-1]["rows"].append([])
        elif self.open and tag in ("td", "th"):
            t = self.open[-1]
            if not t["rows"]:
                t["rows"].append([])
            span = [max(1, int(a[k])) if (a.get(k) or "").isdigit() else 1 for k in ("rowspan", "colspan")]
            t["cell"] = ["", *span]
            t["rows"][-1].append(t["cell"])

    def handle_endtag(self, tag):
        if self.open and tag in ("td", "th"):
            self.open[-1]["cell"] = None
        elif self.open and tag == "table":
            self.done.append(self.open.pop()["rows"])

    def handle_data(self, data):
        if self.open and self.open[-1]["cell"] is not None:
            self.open[-1]["cell"][0] += data


def grids(md):
    """Every table as {(row, column): cell number}, the cell texts, the row count and the column count."""
    p = _Tables()
    p.feed(md)
    p.close()
    out = []
    for rows in p.done:
        grid, texts, deepest = {}, [], 0
        for r, row in enumerate(rows):
            c = 0
            for text, rs, cs in row:
                while (r, c) in grid:
                    c += 1
                for i in range(min(rs, 500)):
                    for j in range(min(cs, 500)):
                        grid.setdefault((r + i, c + j), len(texts))
                texts.append(re.sub(r"\s+", "", text))
                deepest = max(deepest, r + rs)
                c += cs
        out.append((grid, texts, len(rows), max((k[1] for k in grid), default=-1) + 1, deepest))
    return out


def looped(md, times=10):
    """True if one line, or a short piece of text, is repeated many times in a row."""
    lines = [x.strip() for x in md.splitlines() if x.strip()]
    run = 1
    for a, b in zip(lines, lines[1:]):
        run = run + 1 if a == b else 1
        if run >= times:
            return True
    return bool(re.search(r"([^\s_.\-=·…|]{2,40}?)\1{%d,}" % (times * 2), md))


def check(md):
    """Lists of errors and warnings for one label."""
    err, warn = [], []
    if not md.strip():
        return ["empty label"], warn
    for t in PAIRED:
        a, b = len(re.findall(rf"<{t}\b[^>]*>", md)), md.count(f"</{t}>")
        if a != b:
            err.append(f"<{t}> opened {a} times, closed {b} times")
    if looped(md):
        err.append("the same text is repeated many times in a row")
    for grid, _, rows, cols, deepest in grids(md):
        if deepest > rows:
            err.append("a rowspan reaches below the last row of its table")
        elif len(grid) != rows * cols:
            err.append("table rows have different numbers of columns")
    for kind, body in re.findall(r'<figure data-type="([^"]*)">(.*?)</figure>', md, re.S):
        if kind not in FIGURES:
            err.append(f'unknown figure type "{kind}"')
        if kind == "chart" and "<table" not in body:
            warn.append("chart without a data table")
    if re.search(r"^\s*\|.*\|\s*$\n^\s*\|[\s:|-]+\|\s*$", md, re.M):
        err.append("Markdown table, use <table border=1>")
    if re.search(r"<table>", md):
        warn.append("<table> without border=1, the model writes <table border=1>")
    if "```" in md:
        warn.append("code fence, the model writes code as plain text")
    if re.search(r"!\[[^\]]*\]\(|<img\b", md):
        warn.append('image link, use <figure data-type="...">')
    if re.search(r"[☐☑☒]", md):
        warn.append("checkbox symbol, use <checkbox_selected> or <checkbox_unselected>")
    if len(md) > 20000:
        warn.append("very long label, pages above --max-len are skipped in training")
    return err, warn


def load(path):
    """Rows of a .jsonl file with absolute image paths. Broken lines stop with a clear message."""
    rows, path = [], Path(path)
    for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):        # splitlines() would also cut at rare characters inside a page
        if line.strip():
            try:
                r = json.loads(line)
                rows.append({"line": n, "image": str(path.parent / r["image"]), "md": r["md"]})
            except (ValueError, KeyError, TypeError) as e:
                raise SystemExit(f"{path}, line {n}: not a page with \"image\" and \"md\" ({e!r})")
    return rows


def _marks(row):
    text = re.sub(r"\W+", "", re.sub(r"<[^>]+>", "", row["md"]))
    keys = {"text:" + hashlib.md5(text.encode()).hexdigest()} if len(text) > 100 else set()
    if Path(row["image"]).is_file():
        keys.add("image:" + hashlib.md5(Path(row["image"]).read_bytes()).hexdigest())
    return keys


def main():
    ap = argparse.ArgumentParser(description="Check training or test pages.")
    ap.add_argument("data"), ap.add_argument("--test", help="test pages that must not be in the data")
    ap.add_argument("--show", type=int, default=5, help="lines shown per problem")
    a = ap.parse_args()
    rows, found = load(a.data), {}
    test = set().union(*(_marks(r) for r in load(a.test))) if a.test else set()
    seen, kinds = set(), Counter()
    for r in rows:
        err, warn = check(r["md"])
        try:
            with Image.open(r["image"]) as im:
                if min(im.size) < 200:
                    warn.append("image side below 200 pixels")
                im.verify()
        except Exception:
            err.append("image is missing or broken")
        marks = _marks(r)
        if marks & test:
            err.append("page is also in the test set")
        if marks & seen:
            warn.append("same image or same text as an earlier line")
        seen |= marks
        for level, items in (("ERROR", err), ("warning", warn)):
            for x in set(items):
                found.setdefault((level, re.sub(r"\d+ times", "N times", x)), []).append(r["line"])
        kinds.update({"table": "<table" in r["md"], "formula": "$$" in r["md"], "checkbox": "<checkbox_" in r["md"]})
        kinds.update({k: f'data-type="{k}"' in r["md"] for k in FIGURES})
    print(f"{len(rows)} pages. Pages with: " + ", ".join(f"{k} {n}" for k, n in kinds.most_common() if n))
    for (level, what), lines in sorted(found.items()):
        print(f"{level}: {what}: {len(lines)} pages, lines {', '.join(map(str, lines[:a.show]))}{' ...' if len(lines) > a.show else ''}")
    bad = any(k[0] == "ERROR" for k in found)
    print("Fix the errors before training." if bad else "No errors.")
    raise SystemExit(bad)


if __name__ == "__main__":
    main()
