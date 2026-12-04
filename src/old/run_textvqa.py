"""Run one prompt condition over the fixed TextVQA subset and cache every prediction.

Resumable: already-answered question ids in the output file are skipped, so a Kaggle
session that times out can simply be restarted.

Usage (on a GPU):
    python -m src.run_textvqa --condition baseline
    python -m src.run_textvqa --condition rosetta_ocr
    python -m src.run_textvqa --condition layout_ocr
    python -m src.run_textvqa --score            # print accuracy table for all finished runs
"""
import argparse
import json
import time
from pathlib import Path

from src.old.prompts import CONDITIONS
from src.old.vqa_metric import vqa_accuracy

ROOT = Path(__file__).resolve().parents[1]
SUBSET = ROOT / "data" / "textvqa_val_subset.jsonl"
OUT_DIR = ROOT / "outputs"


def run(condition: str) -> None:
    from PIL import Image

    from src.llava_runner import LlavaRunner

    out = OUT_DIR / f"textvqa_{condition}.jsonl"
    done = {json.loads(l)["question_id"] for l in out.open()} if out.exists() else set()
    todo = [q for q in map(json.loads, SUBSET.open()) if q["question_id"] not in done]
    print(f"{condition}: {len(done)} done, {len(todo)} to go")
    runner = LlavaRunner()
    make_prompt = CONDITIONS[condition]
    OUT_DIR.mkdir(exist_ok=True)
    with out.open("a") as f:
        for q in todo:
            img_path = ROOT / "data" / "images" / f"{q['image_id']}.jpg"
            extra = {}
            if condition == "layout_ocr":
                from src.ocr import cached_ocr_lines
                extra["ocr_lines"] = cached_ocr_lines(q["image_id"], img_path)
            prompt = make_prompt(q["question"], ocr_tokens=q["ocr_tokens"], **extra)
            t0 = time.time()
            pred = runner.answer(Image.open(img_path).convert("RGB"), prompt)
            f.write(json.dumps({
                "question_id": q["question_id"], "condition": condition, "prompt": prompt,
                "prediction": pred, "answers": q["answers"],
                "accuracy": vqa_accuracy(pred, q["answers"]), "seconds": round(time.time() - t0, 3),
            }, ensure_ascii=False) + "\n")
            f.flush()


def score() -> None:
    for path in sorted(OUT_DIR.glob("textvqa_*.jsonl")):
        rows = [json.loads(l) for l in path.open()]
        acc = 100 * sum(r["accuracy"] for r in rows) / len(rows)
        sec = sum(r["seconds"] for r in rows) / len(rows)
        print(f"{path.stem:<28} n={len(rows):>5}  VQA acc={acc:6.2f}%  avg {sec:.2f}s/question")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=list(CONDITIONS))
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    score() if args.score else run(args.condition)
