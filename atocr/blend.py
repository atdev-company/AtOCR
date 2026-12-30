"""Average two models: a cheap way to keep part of a gain and lose side effects such as looping.

    python -m atocr.blend atocr-model runs/my_domain runs/my_blend --share 0.5
"""
import argparse
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main():
    ap = argparse.ArgumentParser(description="Average the weights of two models.")
    ap.add_argument("first"), ap.add_argument("second"), ap.add_argument("out")
    ap.add_argument("--share", type=float, default=0.5, help="share of the second model")
    a = ap.parse_args()
    x, y = (load_file(Path(p) / "model.safetensors") for p in (a.first, a.second))
    if x.keys() != y.keys():
        raise SystemExit("The two folders do not hold the same model.")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    mixed = {k: ((1 - a.share) * v.float() + a.share * y[k].float()).to(torch.bfloat16).contiguous() for k, v in x.items()}
    save_file(mixed, out / "model.safetensors", metadata={"format": "pt"})
    for f in Path(a.first).iterdir():
        if f.is_file() and f.suffix != ".safetensors" and f.name != "README.md":
            shutil.copyfile(f, out / f.name)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
