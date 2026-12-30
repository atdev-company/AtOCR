"""Make AtOCR Markdown ready for a search index.

    python -m atocr.search output/ search/

Drops page headers, footers, page numbers and picture descriptions, unwraps figures, and flattens tables inside tables.
"""
import argparse
import re
from html.parser import HTMLParser
from pathlib import Path

DROP = re.compile(r"<(page_header|page_footer|page_number|picture_description)\b[^>]*>.*?</\1>", re.S)
UNWRAP = re.compile(r"</?(?:figure|figcaption|picture_text|footnote)\b[^>]*>")
SELECTED = re.compile(r"<checkbox_selected>(.*?)</checkbox_selected>", re.S)
UNSELECTED = re.compile(r"<checkbox_unselected>(.*?)</checkbox_unselected>", re.S)


class _Flat(HTMLParser):
    """Copies the text as it is, but writes a table inside a cell as plain text: cells joined by spaces, rows by semicolons."""

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.out, self.depth = [], 0

    def handle_starttag(self, tag, attrs):
        self.depth += tag == "table"
        if self.depth < 2:
            self.out.append(self.get_starttag_text())
        else:
            self.out.append(" ")

    handle_startendtag = handle_starttag

    def handle_endtag(self, tag):
        if self.depth < 2:
            self.out.append(f"</{tag}>")
        else:
            self.out.append("; " if tag == "tr" else " ")
        if tag == "table":
            self.depth = max(0, self.depth - 1)

    def handle_data(self, data):
        self.out.append(data)

    def handle_entityref(self, name):
        self.out.append(f"&{name};")

    def handle_charref(self, name):
        self.out.append(f"&#{name};")


def _flatten(table):
    if table.count("<table") < 2:
        return table
    p = _Flat()
    p.feed(table)
    p.close()
    return re.sub(r"[ \t]{2,}", " ", "".join(p.out)).replace(" ;", ";")


def _tables(md):
    """Apply _flatten to every outermost table and leave the rest of the text alone."""
    out, depth, start, last = [], 0, 0, 0
    for m in re.finditer(r"<(/?)table\b[^>]*>", md):
        if not m[1]:
            if depth == 0:
                start = m.start()
            depth += 1
        elif depth:
            depth -= 1
            if depth == 0:
                out += [md[last:start], _flatten(md[start:m.end()])]
                last = m.end()
    return "".join(out) + md[last:]


def for_search(md):
    md = UNWRAP.sub("\n", DROP.sub("", md))
    md = UNSELECTED.sub("☐ \\1", SELECTED.sub("☑ \\1", md))
    return re.sub(r"\n{3,}", "\n\n", _tables(md)).strip()


def main():
    ap = argparse.ArgumentParser(description="Make AtOCR Markdown ready for a search index.")
    ap.add_argument("input"), ap.add_argument("output")
    a = ap.parse_args()
    files = sorted(Path(a.input).rglob("*.md"))
    for f in files:
        out = Path(a.output) / f.relative_to(a.input)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(for_search(f.read_text(encoding="utf-8")) + "\n", encoding="utf-8")
    print(f"{len(files)} files")


if __name__ == "__main__":
    main()
