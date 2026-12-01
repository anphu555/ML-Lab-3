# ScienceQA reproduction (owner: L3-repro)

Goal: reproduce the paper's headline ScienceQA result (LLaVA 90.92% overall, Table 7 of
Liu et al. NeurIPS 2023) with the authors' released ScienceQA checkpoint.

| Item | Value |
| --- | --- |
| Checkpoint | [`liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3`](https://huggingface.co/liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3) |
| Code | Authors' repo [haotian-liu/LLaVA](https://github.com/haotian-liu/LLaVA): `llava/eval/model_vqa_science.py`, `llava/eval/eval_science_qa.py` |
| Data | ScienceQA test split, [`derek-thomas/ScienceQA`](https://huggingface.co/datasets/derek-thomas/ScienceQA) parquet (4,241 questions; 2,017 with an image) |
| Hardware | Kaggle T4 16 GB; 13B needs 4-bit (~8 GB) — **differs from the paper's fp16 on A100s; report it** |

## Steps (TODO, day 1–3)

1. On Kaggle: `git clone https://github.com/haotian-liu/LLaVA && pip install -e LLaVA`.
   That checkpoint uses the LLaVA v1 code path; if the latest repo fails to load it, check out an older tag.
2. Convert the ScienceQA test parquet into the repo's question JSON format
   (see `scripts/convert_sqa_to_llava.py` in the authors' repo) and save images to a folder.
3. `model_vqa_science.py` loads the model via `load_pretrained_model`; pass `load_4bit=True`
   (small patch to the script — record the diff in this folder).
4. Run on the image subset first (≈2,017 questions). If too slow, use a fixed random subset
   (seed 42) and state the size.
5. Score with `eval_science_qa.py`; compare per-category accuracy with the paper's Table 7.
6. Save raw answers as `outputs/scienceqa_answers.jsonl` and the accuracy table as `outputs/scienceqa_results.csv`.

Report: gap vs 90.92%, likely causes (4-bit quantisation, subset vs full test, library versions),
and why LLaVA-Bench is not reproduced (needs a GPT-4 judge that has since changed).
