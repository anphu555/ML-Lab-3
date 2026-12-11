"""The four prompts compared on TextVQA. Same model and questions; only the OCR text changes.

  baseline      question only
  rosetta_ocr   + TextVQA's own Rosetta OCR words (the LLaVA-1.5 authors' trick, not ours)
  easyocr_flat  + EasyOCR words in the same flat format
  layout_ocr    + the same EasyOCR words as lines with positions (our proposal)
"""
from src.old.prompts import SHORT_ANSWER, baseline, rosetta_ocr
from textvqa.ocr_layout import keep, to_lines

CONDITIONS = ("baseline", "rosetta_ocr", "easyocr_flat", "layout_ocr")
NEEDS_OCR_FILE = ("easyocr_flat", "layout_ocr")


def build_prompt(condition: str, question: dict, ocr: dict | None = None) -> str:
    """question: a row of questions.jsonl. ocr: the image's row of the ocr_precompute.py file."""
    if condition == "baseline":
        return baseline(question["question"])
    if condition == "rosetta_ocr":
        return rosetta_ocr(question["question"], question["ocr_tokens"])
    if condition not in NEEDS_OCR_FILE:
        raise ValueError(f"unknown condition {condition!r}")

    words = keep(ocr["words"])
    if condition == "easyocr_flat" or not words:  # no words: both write "none"
        return rosetta_ocr(question["question"], [w["text"] for w in words])
    lines = "\n".join(f"- [{l.position}] {l.text}" for l in to_lines(words, ocr["width"], ocr["height"]))
    return f"{question['question']}\nReference OCR token:\n{lines}\n{SHORT_ANSWER}"
