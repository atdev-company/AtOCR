"""Document image to Markdown with one small model and one prompt."""
from pathlib import Path

PROMPT = (Path(__file__).parent / "prompt.txt").read_text(encoding="utf-8")   # the leading newline is part of the prompt
MIN_PIXELS, MAX_PIXELS = 448 * 448, 2880 * 2880

from .infer import Parser  # noqa: E402

__all__ = ["PROMPT", "Parser"]
