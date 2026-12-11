#!/usr/bin/env bash
# Final comparison of the four prompts on 5,000 questions (no GPU, about 30 seconds).
cd "$(dirname "$0")/.." || exit 1
D=outputs/ocr_improve/textvqa_v1_val
python3 textvqa/compare_textvqa.py --rule short_answer --questions ${D}_layout_ocr.jsonl \
    baseline=outputs/v1/textvqa_v1_val.jsonl rosetta_ocr=${D}_rosetta_ocr.jsonl \
    easyocr_flat=${D}_easyocr_flat.jsonl layout_ocr=${D}_layout_ocr.jsonl
