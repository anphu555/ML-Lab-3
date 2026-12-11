"""Print what each prompt answered for some questions (no GPU).

  python3 textvqa/show_answers.py 39363 37003
"""
import json
import sys

FILES = {
    "baseline": "outputs/v1/textvqa_v1_val.jsonl",
    "rosetta_ocr": "outputs/ocr_improve/textvqa_v1_val_rosetta_ocr.jsonl",
    "easyocr_flat": "outputs/ocr_improve/textvqa_v1_val_easyocr_flat.jsonl",
    "layout_ocr": "outputs/ocr_improve/textvqa_v1_val_layout_ocr.jsonl",
}

answers = {}
for name, path in FILES.items():
    with open(path) as f:
        answers[name] = {r["question_id"]: r for r in map(json.loads, f)}

for qid in map(int, sys.argv[1:]):
    first = answers["baseline"][qid]
    print(f"\n{'=' * 70}\nQUESTION: {first['prompt'].splitlines()[0]}")
    print(f"CORRECT:  {max(first['answers'], key=first['answers'].count)}\n")
    for name in FILES:
        print(f"{name:<14}{answers[name][qid]['prediction']}")
