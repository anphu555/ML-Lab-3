"""Build the prompts for one question from the saved OCR words (no GPU).

  python3 textvqa/show_prompts.py 39363
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from textvqa.prompts import build_prompt  # noqa: E402


def find(path, key, value):
    with open(path) as f:
        return next(r for r in map(json.loads, f) if r[key] == value)


row = find("outputs/v1/textvqa_v1_val.jsonl", "question_id", int(sys.argv[1]))
ocr = find("outputs/ocr_improve/ocr_val.jsonl", "image_id", row["image_id"])
question = {"question": row["prompt"].splitlines()[0]}

print(f"IMAGE SIZE: {ocr['width']} x {ocr['height']}\n\nOCR WORDS:")
for w in ocr["words"]:
    print(f"  {w['text']:<20} conf={w['conf']:.2f}  x={w['x0']:.0f}-{w['x1']:.0f}  y={w['y0']:.0f}-{w['y1']:.0f}")
for condition in ("baseline", "easyocr_flat", "layout_ocr"):
    print(f"\n{'=' * 20} {condition}\n{build_prompt(condition, question, ocr)}")
