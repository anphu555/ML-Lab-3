"""OCR with layout for the layout_ocr condition (owner: L3-improve).

Uses EasyOCR (Apache-2.0). Detected words are grouped into lines, sorted top-to-bottom
then left-to-right, and tagged with a coarse 3x3 position so the prompt stays short.
Results are cached to outputs/ocr_cache.jsonl so OCR runs once per image.

TODO (L3-improve):
- compare EasyOCR vs PaddleOCR on ~50 train images and justify the choice;
- tune min_confidence and the line-grouping tolerance on TRAIN images only;
- log OCR time per image (it is part of the cost of the improvement).
"""
import json
from pathlib import Path

import easyocr

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs" / "ocr_cache.jsonl"

_reader = None


def _get_reader():
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(["en"], gpu=True)
    return _reader


def _position(cx: float, cy: float, w: int, h: int) -> str:
    row = ["top", "middle", "bottom"][min(2, int(3 * cy / h))]
    col = ["left", "center", "right"][min(2, int(3 * cx / w))]
    return f"{row}-{col}"


def ocr_lines(image_path: Path, min_confidence: float = 0.3) -> list[dict]:
    from PIL import Image

    w, h = Image.open(image_path).size
    words = []
    for box, text, conf in _get_reader().readtext(str(image_path)):
        if conf < min_confidence:
            continue
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        words.append({"text": text, "cx": sum(xs) / 4, "cy": sum(ys) / 4, "height": max(ys) - min(ys)})
    # group words whose vertical centres are within half a word-height into one line
    words.sort(key=lambda d: d["cy"])
    lines, current = [], []
    for wd in words:
        if current and abs(wd["cy"] - current[-1]["cy"]) > 0.5 * max(wd["height"], 1):
            lines.append(current)
            current = []
        current.append(wd)
    if current:
        lines.append(current)
    out = []
    for line in lines:
        line.sort(key=lambda d: d["cx"])
        cx = sum(d["cx"] for d in line) / len(line)
        cy = sum(d["cy"] for d in line) / len(line)
        out.append({"text": " ".join(d["text"] for d in line), "position": _position(cx, cy, w, h)})
    return out


def cached_ocr_lines(image_id: str, image_path: Path) -> list[dict]:
    cache = {}
    if CACHE.exists():
        cache = {r["image_id"]: r["lines"] for r in map(json.loads, CACHE.open())}
    if image_id not in cache:
        lines = ocr_lines(image_path)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("a") as f:
            f.write(json.dumps({"image_id": image_id, "lines": lines}, ensure_ascii=False) + "\n")
        return lines
    return cache[image_id]
