"""Images and PDFs to Markdown with vLLM.

    atocr my_documents/ output/ --model <model_dir>
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from . import MAX_PIXELS, MIN_PIXELS, PROMPT

IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


class Parser:
    def __init__(self, model, max_tokens=16384, gpu_memory=0.8, max_num_seqs=128):
        from vllm import LLM, SamplingParams

        self.llm = LLM(model=model, gpu_memory_utilization=gpu_memory, max_num_seqs=max_num_seqs, max_model_len=32768, limit_mm_per_prompt={"image": 1})
        self.sampling = SamplingParams(max_tokens=max_tokens, temperature=0.0)
        message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        self.prompt = self.llm.get_tokenizer().apply_chat_template(message, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def parse(self, images):
        """PIL images -> list of (markdown, finish_reason). "length" means that the page hit the token limit, usually because it repeats itself."""
        return [(a[0].text.strip(), a[0].finish_reason) for a in self.generate(images, self.sampling)]

    def generate(self, images, sampling):
        """The raw vLLM answers for each image, with your own SamplingParams."""
        size = {"images_kwargs": {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS}}
        requests = [{"prompt": self.prompt, "multi_modal_data": {"image": im.convert("RGB")}, "mm_processor_kwargs": size} for im in images]
        return [a.outputs for a in self.llm.generate(requests, sampling, use_tqdm=False)]


def find_pages(source):
    """Every image and every PDF page under `source`, as (output name, file, page number or None)."""
    import pypdfium2 as pdfium

    source = Path(source)
    root = source if source.is_dir() else source.parent
    pages = []
    for f in sorted(source.rglob("*")) if source.is_dir() else [source]:
        name = f.relative_to(root).as_posix()                 # keeps the extension: a.png and a.pdf do not overwrite each other
        if f.suffix.lower() == ".pdf":
            pdf = pdfium.PdfDocument(str(f))
            pages += [(f"{name}.{i + 1}.md", f, i) for i in range(len(pdf))]
            pdf.close()
        elif f.suffix.lower() in IMAGES:
            pages.append((f"{name}.md", f, None))
    return pages


def load(file, page, long_side=1800):
    if page is None:
        with Image.open(file) as im:
            return ImageOps.exif_transpose(im).convert("RGB")
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(file))
    try:
        p = pdf[page]
        return p.render(scale=long_side / max(p.get_size())).to_pil().convert("RGB")
    finally:
        pdf.close()


def main():
    ap = argparse.ArgumentParser(description="Turn document images and PDFs into Markdown.")
    ap.add_argument("input", help="image, PDF or folder")
    ap.add_argument("output", help="folder for the .md files, one per page")
    ap.add_argument("--model", required=True, help="folder with the weights")
    ap.add_argument("--batch", type=int, default=256, help="pages loaded at once")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--gpu-memory", type=float, default=0.8)
    a = ap.parse_args()
    pages = find_pages(a.input)
    if not pages:
        raise SystemExit(f"No images or PDFs in {a.input}")
    parser, cut = Parser(a.model, a.max_tokens, a.gpu_memory), []
    for i in range(0, len(pages), a.batch):
        part = pages[i:i + a.batch]
        with ThreadPoolExecutor(8) as pool:                   # PDFium is not thread-safe, so only image files are loaded in parallel
            jobs = [pool.submit(load, f, p) if p is None else None for _, f, p in part]
            images = [j.result() if j else load(f, p) for j, (_, f, p) in zip(jobs, part)]
        for (name, _, _), (text, finish) in zip(part, parser.parse(images)):
            out = Path(a.output) / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text + "\n", encoding="utf-8")
            if finish == "length":
                cut.append(name)
        print(f"{min(i + a.batch, len(pages))}/{len(pages)} pages", flush=True)
    if cut:
        print(f"{len(cut)} pages hit the token limit, check them:", *cut, sep="\n  ")


if __name__ == "__main__":
    main()
