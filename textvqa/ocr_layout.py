"""Turn raw OCR words into lines of text with a position. Pure functions: no GPU, no files.

A word is a row of ocr_precompute.py: {"text", "conf", "x0", "y0", "x1", "y1"} (EasyOCR may return a
short phrase as one "word"). The constants below are frozen before the validation run.
"""
from statistics import median
from typing import NamedTuple

MIN_CONFIDENCE = 0.3
GAP_FACTOR = 1.5  # a gap wider than this many word heights starts a new line
# Upper bound on the prompt tokens spent on OCR. Vicuna v1.3 has a 2,048-token context, shared with 576 image
# tokens, 64 answer tokens and the question; a longer prompt would be cut off at the end.
MAX_OCR_TOKENS = 1200
TAG_TOKENS = 10  # a "\n- [bottom-center] " tag


class Line(NamedTuple):
    text: str
    position: str  # e.g. "top-left"


def keep(words: list[dict]) -> list[dict]:
    """Drop unsure words, then the least sure ones until the rest fit. Keeps the original order."""
    sure = [w for w in words if w["conf"] >= MIN_CONFIDENCE and w["text"].strip()]
    budget, kept = MAX_OCR_TOKENS, set()
    for i in sorted(range(len(sure)), key=lambda i: -sure[i]["conf"]):
        budget -= len(sure[i]["text"].encode()) + TAG_TOKENS  # a token is at least one byte
        if budget < 0:
            break
        kept.add(i)
    return [w for i, w in enumerate(sure) if i in kept]


def _height(w: dict) -> float:
    return max(w["y1"] - w["y0"], 1)


def _cy(w: dict) -> float:
    return (w["y0"] + w["y1"]) / 2


def _cell(x: float, size: int) -> int:
    return min(2, max(0, int(3 * x / size)))


def to_lines(words: list[dict], width: int, height: int) -> list[Line]:
    """Group words into lines, top to bottom then left to right, each tagged with its 3x3 cell.

    A word joins the nearest row if their centres differ by at most half of the smaller height, so a
    tall word does not absorb small text beside it. A row is split at large horizontal gaps, so text
    on objects side by side stays separate.
    """
    rows: list[list[dict]] = []
    for w in sorted(words, key=_cy):
        row = min(rows, key=lambda r: abs(_cy(w) - median(map(_cy, r))), default=None)
        if row and abs(_cy(w) - median(map(_cy, row))) <= 0.5 * min(_height(w), median(map(_height, row))):
            row.append(w)
        else:
            rows.append([w])

    lines = []
    for row in sorted(rows, key=lambda r: median(map(_cy, r))):
        row.sort(key=lambda w: w["x0"])
        segments = [[row[0]]]
        for prev, cur in zip(row, row[1:]):
            if cur["x0"] - prev["x1"] > GAP_FACTOR * max(_height(prev), _height(cur)):
                segments.append([])
            segments[-1].append(cur)
        for seg in segments:
            x = (seg[0]["x0"] + max(w["x1"] for w in seg)) / 2
            y = sum(map(_cy, seg)) / len(seg)
            position = (f"{('top', 'middle', 'bottom')[_cell(y, height)]}-"
                        f"{('left', 'center', 'right')[_cell(x, width)]}")
            lines.append(Line(" ".join(w["text"] for w in seg), position))
    return lines
