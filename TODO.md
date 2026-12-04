# ML Lab 03 — Master TODO Checklist

- **Paper:** *Visual Instruction Tuning* (LLaVA) — Liu et al., NeurIPS 2023 (CORE A\*) · [arXiv:2304.08485](https://arxiv.org/abs/2304.08485)
- **Direction (Sec. 3.4):** Option 2 — Model Improvement (`layout_ocr` prompting on TextVQA)
- **Compute:** Kaggle / Colab Free GPU (T4 16 GB, 4-bit NF4)
- **Target Deadline:** **December 12, 2026** (8 days from Dec 4)
- **Rubric:** Research Paper Understanding (**40 pts**) + Implementation & Evaluation (**20 pts**) + Experimental Analysis & Discussion (**40 pts**) + Model Improvement Bonus (**+10 pts**)

---

## Suggested 8-Day Timeline (Dec 4 – Dec 12)

| Day | Date | Focus |
| --- | --- | --- |
| Day 1 | Dec 5 | Finalize paper analysis notes (Sec. 3.1–3.2), verify local code, generate & commit TextVQA 1,000-Q subset |
| Day 2 | Dec 6 | Run ScienceQA reproduction on Kaggle T4 + tune `layout_ocr` on ~50 TextVQA **train** samples |
| Day 3 | Dec 7 | Freeze `src/ocr.py` & `src/prompts.py`; run `baseline` & `rosetta_ocr` on TextVQA 1,000-Q val subset (Kaggle T4) |
| Day 4 | Dec 8 | Run `layout_ocr` (+ optional `easyocr_flat` ablation) on TextVQA 1,000-Q val subset (Kaggle T4) |
| Day 5 | Dec 9 | Build `src/analyze.py`: bootstrap 95% CIs, paired significance tests, error analysis, figures & tables |
| Day 6 | Dec 10 | Draft IEEE Conference report (all sections) + complete Code Understanding walkthrough |
| Day 7 | Dec 11 | Polish IEEE PDF report, clean repo & `README.md`, record & edit Demo Video (≤ 30 min) |
| Day 8 | Dec 12 | Upload external dataset (if needed), test all links in incognito, zip `[Group-ID].zip`, submit on Moodle |

---

## Phase 1 — Topic Selection & Research Paper Analysis (Lab03 Sec. 3.1–3.2 · 40 pts)

- [ ] **Problem definition & learning setting (Sec. 3.1)**
  - [ ] Define the ML problem: Multimodal Visual Instruction Following / Visual Question Answering (VQA).
  - [ ] Explain why ML / Large Multimodal Models (LMMs) are suitable vs. fixed-interface vision models.
  - [ ] Identify the learning setting: two-stage supervised autoregressive visual instruction tuning (frozen vision encoder + linear projector + LLM).
  - [ ] Record exact paper metadata: Title, Authors, Year (2023), Venue (NeurIPS 2023, CORE A\*), URL/DOI, and justification for selection.
- [ ] **Problem & proposed method (Sec. 3.2.1)**
  - [ ] Summarize the core gap: scarcity of multimodal instruction-following data and lack of interactive general-purpose visual assistants.
  - [ ] Explain the GPT-4 symbolic-representation data pipeline (COCO captions + bounding boxes → 158K samples: 58K Conversation, 23K Detailed Description, 77K Complex Reasoning).
- [ ] **Related work (Sec. 3.2.2)**
  - [ ] Summarize multimodal agents (end-to-end task-specific like VLN/InstructPix2Pix vs. LLM-orchestrated tools like Visual ChatGPT/MM-REACT/VisProg/ViperGPT).
  - [ ] Summarize NLP instruction tuning (InstructGPT, FLAN, Alpaca, Vicuna) and LMM baselines (Flamingo/OpenFlamingo, BLIP-2, KOSMOS-1, PaLM-E, LLaMA-Adapter).
  - [ ] Note the distinction between *visual instruction tuning* and *visual prompt tuning*.
- [ ] **Model architecture, math & training strategy (Sec. 3.2.3)**
  - [ ] Document architecture: CLIP ViT-L/14 visual encoder $Z_v = g(X_v)$ → projection $H_v = W \cdot Z_v$ → Vicuna LLM $f_\phi$.
  - [ ] Write down multi-turn input formatting (Eq. 2, Table 2) and autoregressive loss computed **only** on assistant response + `<STOP>` tokens (Eq. 3).
  - [ ] Explain the two-stage training strategy:
    - Stage 1 (Feature Alignment): freeze CLIP & Vicuna, train $W$ only on CC-595K (1 epoch, lr `2e-3`, bs `128`).
    - Stage 2 (End-to-End Fine-tuning): freeze CLIP, train $\{W, \phi\}$ on LLaVA-Instruct-158K (3 epochs, lr `2e-5`, bs `32`) or ScienceQA (12 epochs).
  - [ ] Include concrete input/output examples (image + instruction → response).
- [ ] **Evaluation metrics, datasets & paper results (Sec. 3.2.4–3.2.6)**
  - [ ] Explain & justify LLaVA-Bench GPT-4 relative judge score (1–10 scale vs. text-only GPT-4 upper bound) and ScienceQA multiple-choice accuracy (%).
  - [ ] Summarize paper datasets: CC-595K (noun-phrase filtered CC3M), LLaVA-Instruct-158K, LLaVA-Bench (COCO: 30 imgs/90 Qs; In-the-Wild: 24 imgs/60 Qs), ScienceQA (12,726 / 4,241 / 4,241 splits), and hardware (8× A100, Adam, cosine LR, 3% warmup, FSDP, BF16/TF32).
  - [ ] Summarize key results & ablations: LLaVA-Bench COCO (**85.1%**), In-the-Wild (**67.3%** vs. BLIP-2 38.1% / OpenFlamingo 19.1%), ScienceQA (**90.92%** LLaVA alone; **92.53%** LLaVA+GPT-4 judge), and Table 8 ablations (before-last CLIP layer, CoT order, pre-training -5.11%, 7B vs. 13B -1.08%).
  - [ ] Highlight paper limitations that directly motivate our improvement: low image resolution hurting fine text/brand reading and "bag of patches" spatial hallucination (Table 6 fridge/ramen examples).

---

## Phase 2 — Code Setup, Verification & Understanding (Lab03 Sec. 3.3.1–3.3.2 · 20 pts)

- [ ] **Verify existing codebase locally & on Kaggle T4**
  - [ ] Run local metric sanity check: `python -m src.vqa_metric`.
  - [ ] Run a 5-question smoke test of `src/llava_runner.py` on Kaggle T4 to verify `transformers`/`bitsandbytes` versions, VRAM usage (~5 GB), and `inputs.to(...)` dtype handling before full runs.
  - [ ] Decide whether `ref/LLaVA-Llama-3` is needed; if unused, remove it before final packaging to keep the repo and submission zip clean.
- [ ] **Small code improvements needed before running full experiments**
  - [ ] Update `src/ocr.py` so `cached_ocr_lines` keeps an in-memory cache dict (instead of re-reading `outputs/ocr_cache.jsonl` on every call) and logs per-image OCR runtime (`ocr_seconds`) to report computational overhead fairly.
  - [ ] Save runtime environment automatically (`pip freeze > outputs/env.txt` + record GPU name, CUDA version, Python version, seed `42`, greedy decoding, 4-bit NF4 config).
- [ ] **Prepare Code Understanding notes (for Report & Video)**
  - [ ] Map overall execution flow across `src/textvqa_subset.py` → `src/ocr.py` → `src/prompts.py` → `src/llava_runner.py` → `src/run_textvqa.py` → `src/vqa_metric.py` (and `scienceqa/` scripts).
  - [ ] Explain `AutoProcessor` (image resize to 336×336, CLIP normalization, Vicuna chat template), `<image>` token expansion into 576 visual patch embeddings (24×24 grid), projector mapping into LLM hidden space, greedy decoding (`do_sample=False`, `max_new_tokens=16`), and 4-bit NF4 quantization.
  - [ ] Explicitly document & justify differences from the NeurIPS 2023 v1 paper:
    - TextVQA uses `llava-hf/llava-1.5-7b-hf` (2-layer MLP projector, 336px CLIP, Vicuna-1.5, extra academic VQA data) vs. paper's v1 model (linear projector, 224px CLIP).
    - 4-bit NF4 quantization on 1× T4 (16 GB) vs. FP16/BF16 on 8× A100.

---

## Phase 3 — Reproduction on Original Paper Dataset: ScienceQA (Lab03 Sec. 3.3.4)

- [ ] **Set up & run ScienceQA evaluation on Kaggle T4** (follow `scienceqa/README.md`)
  - [ ] Clone `haotian-liu/LLaVA` (pin/record commit hash or tag compatible with v1 checkpoint) and load `liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3` with `load_4bit=True`.
  - [ ] Record the minimal patch/diff to `model_vqa_science.py` inside `scienceqa/`.
  - [ ] Download `derek-thomas/ScienceQA` test split (4,241 Qs; 2,017 with image) and convert to LLaVA JSON format + images.
  - [ ] Run inference on the image subset (2,017 Qs) or full test split (or a fixed seed-42 subset if T4 quota is tight — clearly document sample size).
  - [ ] Score with `eval_science_qa.py` and save `outputs/scienceqa_answers.jsonl` + `outputs/scienceqa_results.csv`.
- [ ] **Compare & explain reproduction gap**
  - [ ] Compare per-category accuracy (NAT/SOC/LAN, TXT/IMG/NO, G1–6/G7–12, Overall) against paper Table 7 (**90.92%**).
  - [ ] Explain sources of any gap (4-bit quantization, subset vs. full split, library versions) and justify why LLaVA-Bench is not reproduced (depends on deprecated/changing GPT-4 judge API).

---

## Phase 4 — New Dataset & Model Improvement: TextVQA + `layout_ocr` (Lab03 Sec. 3.3.3–3.3.4 & 3.4 Option 2 · 40 pts + 10 Bonus)

- [ ] **Step 4.1: Prepare fixed evaluation subset (MANDATORY new dataset)**
  - [ ] Run `python -m src.textvqa_subset --n 1000` (seed `42`) to create `data/textvqa_val_subset.jsonl` and `data/images/*.jpg`.
  - [ ] Commit `data/textvqa_val_subset.jsonl` to Git so all experiments use the exact same 1,000 questions.
  - [ ] Document train/val/test roles & anti-leakage policy: TextVQA test labels are hidden, so `validation` is strictly held out for final scoring; **zero tuning on `validation`**.
- [ ] **Step 4.2: Tune `layout_ocr` strictly on TextVQA `train` split (~50 samples)**
  - [ ] Sample ~50 questions from TextVQA **train** split (separate script/notebook, never touching `val`).
  - [ ] Tune `min_confidence` (e.g., 0.2 / 0.3 / 0.5) and line-grouping vertical tolerance in `src/ocr.py`.
  - [ ] *(Optional if time allows)* Compare EasyOCR vs. PaddleOCR on those ~50 train images and document the justification.
  - [ ] Finalize prompt wording in `src/prompts.py`, then **freeze** `src/ocr.py` and `src/prompts.py` before touching the 1,000-question val set.
- [ ] **Step 4.3: Run controlled experiments on the frozen 1,000-Q val subset (Kaggle T4)**
  - [ ] Condition 1 — `baseline` (zero-shot LLaVA-1.5-7B, question only): `python -m src.run_textvqa --condition baseline` → `outputs/textvqa_baseline.jsonl`.
  - [ ] Condition 2 — `rosetta_ocr` (strong baseline: LLaVA-1.5 authors' bundled Rosetta OCR tokens, explicitly credited as *not* our contribution): `python -m src.run_textvqa --condition rosetta_ocr` → `outputs/textvqa_rosetta_ocr.jsonl`.
  - [ ] Condition 3 — `layout_ocr` (**our proposal**: EasyOCR + reading-order line grouping + 3×3 coarse position tags): `python -m src.run_textvqa --condition layout_ocr` → `outputs/textvqa_layout_ocr.jsonl`.
  - [ ] *(Strongly recommended for +10 Bonus)* Condition 4 — `easyocr_flat` ablation (same EasyOCR text **without** line grouping / position tags) to isolate **OCR engine gain** vs. **layout-aware formatting gain**.
  - [ ] Run `python -m src.run_textvqa --score` and archive all `outputs/*.jsonl` + `outputs/ocr_cache.jsonl`.

---

## Phase 5 — Quantitative Analysis, Statistics & Error Analysis (Lab03 Sec. 3.4 Option 2 · 40 pts + 10 Bonus)

- [ ] **Create `src/analyze.py` (runs locally on CPU using cached `outputs/*.jsonl`)**
  - [ ] Compute overall VQA accuracy for every condition with **bootstrap 95% confidence intervals** (e.g., 10,000 resamples over the 1,000 questions).
  - [ ] Run **paired statistical significance tests** (paired bootstrap p-value & paired Wilcoxon / sign test) for:
    - `layout_ocr` vs. `baseline`
    - `layout_ocr` vs. `rosetta_ocr`
    - *(if run)* `layout_ocr` vs. `easyocr_flat`
  - [ ] Slice performance by question subtype: spatial/positional questions (containing keywords like *top, bottom, left, right, corner, sign, background*) vs. non-spatial questions, and empty-OCR vs. non-empty-OCR images.
  - [ ] Compute latency & cost trade-off: average VQA inference seconds + average OCR seconds per image + average prompt token overhead.
  - [ ] Generate publication-quality figures (`outputs/figures/`) and CSV/LaTeX tables for the IEEE report (accuracy bar chart with 95% CIs, win/tie/loss matrix, accuracy vs. latency trade-off).
- [ ] **Qualitative error analysis**
  - [ ] Select 6–8 representative examples (with images, prompts, ground-truth answers, and predictions across all conditions):
    - Cases where `layout_ocr` fixes `baseline` (small text restored).
    - Cases where `layout_ocr` beats `rosetta_ocr` (cleaner modern OCR and/or spatial disambiguation).
    - Failure cases where `layout_ocr` still fails or degrades (OCR misreads, dense/noisy clutter distracting the LLM, non-text visual reasoning errors).
  - [ ] Discuss trade-offs, limitations (extra OCR latency, coarse 3×3 grid limits, non-English/handwritten text), and future work.
  - [ ] Explicitly state in the report that TextVQA scores are **not directly equivalent** to ScienceQA / LLaVA-Bench scores.

---

## Phase 6 — Final Report (IEEE PDF), Demo Video & Submission (Lab03 Sec. 4)

- [ ] **Final Report (PDF, IEEE Conference Template from Moodle)**
  - [ ] **Abstract**: Problem, LLaVA summary, ScienceQA reproduction result, TextVQA `layout_ocr` result & key takeaway.
  - [ ] **I. Introduction**: Problem definition, why ML, learning setting, paper metadata (NeurIPS 2023, CORE A\*), motivation, clear statement of group contributions vs. reused code/weights.
  - [ ] **II. Related Work**: Prior multimodal agents, NLP instruction tuning, LMMs (BLIP-2, OpenFlamingo, LLaMA-Adapter), TextVQA/OCR-VQA context.
  - [ ] **III. Proposed Model / Method**:
    - LLaVA architecture, equations (1)–(3), two-stage training, GPT-4 data generation.
    - Code Understanding summary (data pipeline, processor, 576 visual tokens, decoding, quantization).
    - Proposed improvement (`layout_ocr`): identified limitation, hypothesis, OCR line-grouping & 3×3 spatial tagging algorithm, distinction from `rosetta_ocr`.
  - [ ] **IV. Experimental Setup**: Datasets (ScienceQA + TextVQA val 1,000-Q subset), train/val/test anti-leakage protocol, evaluation metrics (ScienceQA accuracy, official VQA accuracy), hardware/software environment (`outputs/env.txt`), differences from original paper.
  - [ ] **V. Results and Discussion**:
    - ScienceQA reproduction table vs. paper Table 7 + gap explanation.
    - TextVQA quantitative comparison table + 95% bootstrap CIs + paired significance tests + ablations + latency trade-off.
    - Qualitative examples & error analysis.
    - Limitations & future work.
  - [ ] **VI. Conclusion**: Evidence-based summary of findings.
  - [ ] **References**: Properly cite LLaVA (NeurIPS 2023), LLaVA-1.5 (CVPR 2024), CLIP, Vicuna, ScienceQA, TextVQA, EasyOCR, GT-Vision-Lab VQA eval code, and any other baselines.
- [ ] **Demo Video (Maximum 30 minutes — Option 2 Requirements)**
  - [ ] Introduce problem, LLaVA architecture/training, and concrete input/output examples.
  - [ ] Walk through source code (`llava_runner.py`, `ocr.py`, `prompts.py`, `run_textvqa.py`, `vqa_metric.py`) explaining how each component works (demonstrating understanding, not just running commands).
  - [ ] Show execution/demo of ScienceQA reproduction and TextVQA `baseline` / `rosetta_ocr` / `layout_ocr`.
  - [ ] Present quantitative comparison, statistical tests, qualitative win/failure examples, and critical explanation of findings.
- [ ] **Repository & Packaging (`[Group-ID].zip`)**
  - [ ] Polish `README.md` with clear, reproducible installation and run instructions (exact commands, seeds, environment).
  - [ ] If dataset images (`data/images/`) are too large for Moodle, upload to Google Drive with a **public link valid for ≥ 2 years** and include the link clearly in `README.md` and the submission.
  - [ ] Package `[Group-ID].zip` containing:
    1. Source code folder (or verified public GitHub link + `README.md`)
    2. Demo video (≤ 30 min)
    3. Final IEEE Conference PDF report
    4. Public dataset link (if hosted externally)
  - [ ] **Pre-submission check (CRITICAL — 50% deduction if links fail!):** Open every GitHub / Google Drive / video link in an **incognito browser** to confirm public accessibility.
  - [ ] Designate one group representative to submit `[Group-ID].zip` on Moodle by **December 12**.
