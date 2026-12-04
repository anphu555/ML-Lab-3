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
        words.append({"text": text, "x0": min(xs), "x1": max(xs), "y0": min(ys), "y1": max(ys)})
    return group_words(words, w, h)


def group_words(words: list[dict], w: int, h: int, gap_factor: float = 1.5) -> list[dict]:
    """Group word boxes into text segments with a coarse position.

    1. Rows: words whose vertical centres lie within half a word-height of the row.
    2. Segments: a row is split wherever the horizontal gap between neighbouring words
       exceeds gap_factor x word height, so text on objects side by side (e.g. three
       bottles) stays separate instead of being glued into one line.
    3. Order: top-to-bottom by row, left-to-right inside a row.
    Each segment is tagged with the 3x3 cell of its own centre.
    """
    for d in words:
        d["cx"], d["cy"] = (d["x0"] + d["x1"]) / 2, (d["y0"] + d["y1"]) / 2
        d["height"] = max(d["y1"] - d["y0"], 1)
    rows = []
    for wd in sorted(words, key=lambda d: d["cy"]):
        if rows:
            row = rows[-1]
            row_cy = sum(d["cy"] for d in row) / len(row)
            if abs(wd["cy"] - row_cy) <= 0.5 * wd["height"]:
                row.append(wd)
                continue
        rows.append([wd])
    out = []
    for row in rows:
        row.sort(key=lambda d: d["x0"])
        segments = [[row[0]]]
        for prev, cur in zip(row, row[1:]):
            if cur["x0"] - prev["x1"] > gap_factor * max(prev["height"], cur["height"]):
                segments.append([])
            segments[-1].append(cur)
        for seg in segments:
            cx = (seg[0]["x0"] + seg[-1]["x1"]) / 2
            cy = sum(d["cy"] for d in seg) / len(seg)
            out.append({"text": " ".join(d["text"] for d in seg), "position": _position(cx, cy, w, h)})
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
