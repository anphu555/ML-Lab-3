"""Build the fixed TextVQA evaluation subset (same questions for every experiment).

Source: TextVQA validation split (Singh et al., CVPR 2019), Hugging Face mirror
`lmms-lab-encoder/textvqa` (the old `lmms-lab/textvqa` redirects here).
Validation is used because the test answers are hidden.

Writes data/textvqa_val_subset.jsonl (question ids, questions, 10 answers, Rosetta OCR
tokens) and data/images/<image_id>.jpg. Run once, then commit the jsonl so every
member and every Kaggle session uses the identical subset.

Usage:  python -m src.textvqa_subset --n 1000
"""
import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def main(n: int) -> None:
    ds = load_dataset("lmms-lab-encoder/textvqa", split="validation")
    idx = sorted(random.Random(SEED).sample(range(len(ds)), n))
    img_dir = ROOT / "data" / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    out = ROOT / "data" / "textvqa_val_subset.jsonl"
    with out.open("w") as f:
        for i in idx:
            ex = ds[i]
            path = img_dir / f"{ex['image_id']}.jpg"
            if not path.exists():
                ex["image"].convert("RGB").save(path, quality=95)
            f.write(json.dumps({
                "question_id": ex["question_id"],
                "image_id": ex["image_id"],
                "question": ex["question"],
                "answers": ex["answers"],
                "ocr_tokens": ex["ocr_tokens"],  # Rosetta OCR shipped with TextVQA
                "image_width": ex["image_width"],
                "image_height": ex["image_height"],
            }, ensure_ascii=False) + "\n")
    print(f"Wrote {n} questions to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    main(ap.parse_args().n)
