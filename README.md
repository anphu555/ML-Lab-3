# Lab 03 — LLaVA: reproduction and a layout-aware OCR prompting improvement

**Paper:** Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee. *Visual Instruction Tuning.*
NeurIPS 2023 (CORE A*). [arXiv:2304.08485](https://arxiv.org/abs/2304.08485) ·
[proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html)

**Direction:** Option 2 — model improvement.

**Scope of the reproduction (§3.3.4), confirmed with the instructor on 2026-12-07:** evaluation
only, no training. We evaluate released checkpoints on one dataset from the paper (ScienceQA)
and one new dataset (TextVQA).

**Model: LLaVA v1 everywhere** (the paper's architecture: linear projector + Vicuna-13B v1.3,
authors' code). ScienceQA uses the authors' ScienceQA checkpoint
(`liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3`, the authors' re-release of the Table 7 model); TextVQA uses their
general v1 checkpoint (`liuhaotian/llava-v1-0719-336px-lora-merge-vicuna-13b-v1.3`). ScienceQA runs
in fp16 on a Colab A100, TextVQA in 4-bit on Kaggle's free T4 x2.
The earlier LLaVA-1.5 TextVQA runs (`outputs/textvqa_baseline.jsonl`, `outputs/textvqa_rosetta_ocr.jsonl`)
are kept only as an appendix (does the method transfer to the newer version?).

## What this repo does

| Part | Where | Owner |
| --- | --- | --- |
| Evaluation data package (ScienceQA test + TextVQA val + 50 TextVQA train questions), published as a Kaggle Dataset | `data_prep/` | L3-repro |
| Reproduce ScienceQA result (paper: 90.92%) with the released checkpoint (inference only, no training) | `scienceqa/` | L3-repro |
| New dataset: LLaVA v1 13B (fp16, original model) on TextVQA val, all 5,000 questions | `textvqa/` | L3-repro |
| Metric: official VQA accuracy | `textvqa/score_textvqa.py` (uses `src/old/vqa_metric.py`) | L3-repro |
| Appendix only: earlier LLaVA-1.5-7B (4-bit) runs | `src/old/llava_runner.py`, `src/old/prompts.py` | L3-repro |
| Improvement: layout-aware OCR prompting ([design](docs/layout_ocr_v1_design.md)) | `textvqa/` (`ocr_precompute.py`, `ocr_layout.py`, `prompts.py`, `compare_textvqa.py`) | L3-improve |

### Experiment design

**Current phase: reproduction.** The original LLaVA v1 model, no OCR: ScienceQA test (paper's dataset) and
TextVQA val (new dataset), prompt = question + "Answer the question using a single word or phrase."

**Improvement.** Prompt conditions on the **same** 2,000 TextVQA val questions (seed 42), same model:

1. `baseline` — question only (the reproduction run above).
2. `rosetta_ocr` — question + TextVQA's bundled Rosetta OCR tokens. This is the LLaVA-1.5
   authors' own evaluation trick, re-implemented as a strong baseline — **not our contribution**.
3. `easyocr_flat` — ablation: EasyOCR's words in exactly the Rosetta format, so `rosetta_ocr` vs
   `easyocr_flat` isolates the OCR engine and `easyocr_flat` vs `layout_ocr` isolates our formatting.
4. `layout_ocr` — **our proposal**: a modern OCR engine (EasyOCR), words grouped into lines in
   reading order, each tagged with a coarse position (e.g. `top-left`).

Hypothesis: CLIP sees the image at 336×336 (resize + center crop), so small text is unreadable; OCR restores it, and
reading order + position helps the model pick the right text for questions like "what does the
sign at the top say?".

Variability: greedy decoding is deterministic, so instead of repeated seeds we report
**bootstrap 95% confidence intervals** over questions and a **paired test** between conditions.
Prompt wording is tuned on TextVQA *train* questions only, never on the validation questions.
TextVQA numbers are **not directly comparable** to the paper's ScienceQA/LLaVA-Bench numbers.

## How to run

**Main experiments (LLaVA v1):** follow the first cell of each notebook.

- ScienceQA: [`notebooks/scienceqa_colab_a100.ipynb`](notebooks/scienceqa_colab_a100.ipynb) (Colab, A100)
- TextVQA: [`notebooks/textvqa_kaggle_t4x2.ipynb`](notebooks/textvqa_kaggle_t4x2.ipynb) (Kaggle free tier, T4 x2)
- TextVQA with OCR prompts (the improvement): [`notebooks/textvqa_ocr_kaggle_t4x2.ipynb`](notebooks/textvqa_ocr_kaggle_t4x2.ipynb) (Kaggle, T4 x2)
- Data for all: <https://www.kaggle.com/datasets/voanphu/llava-lab3-eval>

### Appendix only: earlier LLaVA-1.5 runs (Kaggle, GPU T4 ×1)

These commands predate the move of the pipeline to `src/old/` and need their imports fixed before rerunning.

```bash
pip install -r requirements.txt
python -m src.textvqa_subset --n 5000                 # once (5,000 = the whole val split)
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
seed 42, decoding (greedy; v1: max 64 new tokens, raw text kept), precision (v1: fp16 on A100;
appendix LLaVA-1.5: 4-bit NF4 on T4).

## Citations

- Liu et al., Visual Instruction Tuning, NeurIPS 2023; Liu et al., Improved Baselines with Visual Instruction Tuning, CVPR 2024.
- Singh et al., Towards VQA Models That Can Read (TextVQA), CVPR 2019.
- Lu et al., Learn to Explain (ScienceQA), NeurIPS 2022.
- EasyOCR (JaidedAI); VQA evaluation code (GT-Vision-Lab/VQA).
