# Lab 03 — LLaVA: reproduction and a layout-aware OCR prompting improvement

**Paper:** Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee. *Visual Instruction Tuning.*
NeurIPS 2023 (CORE A*). [arXiv:2304.08485](https://arxiv.org/abs/2304.08485) ·
[proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html)

**Direction:** Option 2 — model improvement.

## What this repo does

| Part | Where | Owner |
| --- | --- | --- |
| Reproduce ScienceQA result (paper: 90.92%) with the released checkpoint | `scienceqa/` | L3-repro |
| New dataset: TextVQA val, fixed 1,000-question subset (seed 42) | `src/textvqa_subset.py` | L3-repro |
| Baseline: zero-shot LLaVA-1.5-7B (4-bit) | `src/llava_runner.py`, `src/prompts.py` | L3-repro |
| Improvement: layout-aware OCR prompting | `src/ocr.py`, `src/prompts.py` | L3-improve |
| Metric: official VQA accuracy | `src/vqa_metric.py` | L3-improve |

### Experiment design

Three prompt conditions on the **same** 1,000 questions, same model, greedy decoding:

1. `baseline` — question only.
2. `rosetta_ocr` — question + TextVQA's bundled Rosetta OCR tokens. This is the LLaVA-1.5
   authors' own evaluation trick, re-implemented as a strong baseline — **not our contribution**.
3. `layout_ocr` — **our proposal**: a modern OCR engine (EasyOCR), words grouped into lines in
   reading order, each tagged with a coarse position (e.g. `top-left`).

Hypothesis: CLIP sees the image at 336×336, so small text is unreadable; OCR restores it, and
reading order + position helps the model pick the right text for questions like "what does the
sign at the top say?".

Variability: greedy decoding is deterministic, so instead of repeated seeds we report
**bootstrap 95% confidence intervals** over questions and a **paired test** between conditions.
Prompt wording is tuned on TextVQA *train* questions only, never on the evaluation subset.
TextVQA numbers are **not directly comparable** to the paper's ScienceQA/LLaVA-Bench numbers.

## Setup (Kaggle, GPU T4 ×1)

```bash
pip install -r requirements.txt
python -m src.textvqa_subset --n 1000                 # once; commit data/textvqa_val_subset.jsonl
python -m src.run_textvqa --condition baseline
python -m src.run_textvqa --condition rosetta_ocr
python -m src.run_textvqa --condition layout_ocr
python -m src.run_textvqa --score
```

Runs are resumable: restart the same command after a Kaggle timeout.
All predictions are cached in `outputs/*.jsonl`, so analysis never needs the GPU.

Local check without a GPU: `python -m src.vqa_metric`.

## Environment to record in the report

GPU model, CUDA, `torch`/`transformers`/`bitsandbytes` versions (`pip freeze > outputs/env.txt`),
seed 42, decoding (greedy, max 16 new tokens), quantisation (4-bit NF4, fp16 compute).

## Citations

- Liu et al., Visual Instruction Tuning, NeurIPS 2023; Liu et al., Improved Baselines with Visual Instruction Tuning, CVPR 2024.
- Singh et al., Towards VQA Models That Can Read (TextVQA), CVPR 2019.
- Lu et al., Learn to Explain (ScienceQA), NeurIPS 2022.
- EasyOCR (JaidedAI); VQA evaluation code (GT-Vision-Lab/VQA).
