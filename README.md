# Lab 03: LLaVA reproduction and layout-aware OCR prompting

**Paper:** Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee. *Visual Instruction Tuning.* NeurIPS 2023.
[arXiv:2304.08485](https://arxiv.org/abs/2304.08485)

**Direction:** Option 2, model improvement.

| Link | |
| --- | --- |
| Source code | <https://github.com/anphu555/ML-Lab-3> |
| Dataset (public, 1.2 GB) | <https://www.kaggle.com/datasets/voanphu/llava-lab3-eval> |
| Demo video | <https://drive.google.com/file/d/1841wGCGHEZF2F3ii7gDm-gOcnwRA-AXP/view?usp=sharing> |

The project has three parts. All of them run released LLaVA v1 13B checkpoints; nothing is trained.

1. **Reproduction:** ScienceQA, a dataset used in the paper.
2. **New dataset:** TextVQA val, 5,000 questions about text in images.
3. **Improvement:** add OCR text to the TextVQA prompt, grouped into lines with positions.

## Quick check (no GPU, no installation)

All model answers are saved in `outputs/`, so the TextVQA results can be recomputed with Python 3.10 or newer.
Run every command in this README from the folder that contains this file.

```bash
bash textvqa/final_results.sh                    # result table and confidence intervals, about 30 seconds
python3 textvqa/show_prompts.py 39363            # OCR words and the prompts built from them
python3 textvqa/show_answers.py 39363 37003      # what each prompt answered: one success, one failure
```

To recompute the ScienceQA scores, download the questions and the authors' predictions first (a few MB):

```bash
mkdir -p data/sqa
RAW=https://raw.githubusercontent.com
AUTHORS=test_sqa_llava_lcs_558k_sqa_12e_vicuna_v1_3_13b.json
curl -L -o data/sqa/problems.json   $RAW/lupantech/ScienceQA/main/data/scienceqa/problems.json
curl -L -o data/sqa/pid_splits.json $RAW/lupantech/ScienceQA/main/data/scienceqa/pid_splits.json
curl -L -o data/sqa/$AUTHORS        $RAW/haotian-liu/LLaVA/main/llava/eval/table/results/$AUTHORS

for G in SOC LAN IMG NO; do
  python3 scienceqa/score_sqa.py --base-dir data/sqa --authors-file data/sqa/$AUTHORS \
      --result-file outputs/ML-Lab-3-scienceqa-$G/scienceqa_answers_4bit.jsonl
done
```

Each run is comparable with the paper only in the column that says `yes`.

## Results

### ScienceQA accuracy (%)

| Group | Questions | Ours (4-bit, greedy) | Authors' predictions, same checkpoint | Paper, Table 7 |
| --- | ---: | ---: | ---: | ---: |
| SOC (social science) | 889 | 94.38 | 95.05 | 95.95 |
| LAN (language science) | 1,100 | 86.91 | 88.45 | 88.00 |
| IMG (with an image) | 2,017 | 87.85 | 88.30 | 88.00 |
| NO (no context) | 1,435 | 89.62 | 91.08 | 90.66 |

The groups overlap. The other groups were not run in full, so there is no number comparable with the paper's 90.92% average.

### TextVQA val, 5,000 questions

| Prompt | Text added to the question | VQA accuracy [95% interval] |
| --- | --- | ---: |
| `baseline` | none | 30.23 [28.89, 31.48] |
| `rosetta_ocr` | Rosetta words, flat list (used by LLaVA-1.5, **not ours**) | 38.93 [37.64, 40.31] |
| `easyocr_flat` | EasyOCR words, flat list (ablation) | 35.93 [34.61, 37.26] |
| `layout_ocr` | the same EasyOCR words as lines with positions (**ours**) | 34.09 [32.78, 35.47] |

- OCR text helps: `layout_ocr` is 3.87 points above `baseline` [+2.67, +5.04].
- Layout does not help further: `layout_ocr` is 1.83 points below `easyocr_flat` [-2.68, -0.97].

Scores are computed after the same short-answer rule for all four prompts. TextVQA and ScienceQA numbers are not
directly comparable, because the data and the metric differ.

## Run the model (GPU)

### Option A: notebooks (recommended)

These are the environments we used. The notebooks install everything, and they download the code from GitHub, the
data and the model (26 GB).

| Notebook | Runs | Where |
| --- | --- | --- |
| `notebooks/scienceqa_kaggle_t4x2.ipynb` | ScienceQA (IMG, NO) | Kaggle, GPU T4 x2 |
| `notebooks/scienceqa_colab_a100.ipynb` | ScienceQA (SOC, LAN) | Google Colab, L4 (4-bit) or A100 (fp16) |
| `notebooks/textvqa_kaggle_t4x2.ipynb` | TextVQA `baseline` | Kaggle, GPU T4 x2 |
| `notebooks/textvqa_ocr_kaggle_t4x2.ipynb` | TextVQA, the three OCR prompts | Kaggle, GPU T4 x2 |

**On Kaggle:**

1. Choose **Create → New Notebook**, then **File → Import Notebook**, and upload the notebook.
2. Under **Session options**, choose Accelerator **GPU T4 x2** and Internet **On**.
3. Choose **Add Input** and add the dataset `voanphu/llava-lab3-eval`.
4. **TextVQA:** run all cells with `FULL = False` (smoke test). For the real run, set `FULL = True` and choose
   **Save Version → Save & Run All**.
   **ScienceQA:** set `RUN` in section 3 to the groups you want, for example `['IMG']`, then choose
   **Save Version → Save & Run All**.

**On Colab:** open the notebook, choose an L4 or A100 runtime, set `RUN` in section 3, and run the cells in order.
Answers are copied to your Google Drive.

A run can take several hours. ScienceQA took 4 to 20 seconds per question and TextVQA about 2.3 seconds.

### Option B: command line (Linux, NVIDIA GPU)

You need one GPU with about 16 GB of memory for `--precision 4bit`, or about 27 GB for `--precision fp16`. We ran the
code on Kaggle and Colab only, so a different machine may need other package versions. Run this from the folder that
contains this file:

```bash
# 1. Install
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
git clone https://github.com/haotian-liu/LLaVA.git ../LLaVA
pip install -e ../LLaVA --no-deps

# 2. Download and unpack the data. It must end with "Data ready".
PKG=$(python -c "import kagglehub; print(kagglehub.dataset_download('voanphu/llava-lab3-eval'))" | tail -1)
python data_prep/unpack_eval_data.py --package "$PKG" --out data/eval

# 3. ScienceQA
S=data/eval/scienceqa
python scienceqa/make_subset.py --questions $S/llava_test_QCM-LEA.json --problems $S/problems.json \
    --category SOC --out data/soc.json
CUDA_VISIBLE_DEVICES=0 python scienceqa/run_sqa.py --precision 4bit --question-file data/soc.json \
    --image-folder $S/images/test --answers-file runs/scienceqa_SOC.jsonl

# 4. TextVQA. Conditions: baseline, rosetta_ocr, easyocr_flat, layout_ocr. Add --limit 20 for a quick test.
T=data/eval/textvqa/val
CUDA_VISIBLE_DEVICES=0 python textvqa/ocr_precompute.py --questions $T/questions.jsonl --image-dir $T/images --out runs/ocr_val.jsonl
CUDA_VISIBLE_DEVICES=0 python textvqa/run_textvqa_v1.py --precision 4bit --condition layout_ocr --ocr-file runs/ocr_val.jsonl \
    --questions $T/questions.jsonl --image-dir $T/images --answers-file runs/textvqa_layout_ocr.jsonl
python textvqa/score_textvqa.py runs/textvqa_layout_ocr.jsonl --rule short_answer
```

You can skip the `ocr_precompute.py` step by using `--ocr-file outputs/ocr_improve/ocr_val.jsonl`.
The run scripts are resumable: run the same command again to continue.

## Source code

| Path | Purpose |
| --- | --- |
| `data_prep/prepare_eval_data.py` | Builds the Kaggle dataset from the original sources |
| `data_prep/unpack_eval_data.py` | Unpacks the dataset and checks that no image is missing |
| `scienceqa/make_subset.py` | Selects the ScienceQA questions to run |
| `scienceqa/run_sqa.py` | Runs LLaVA on ScienceQA (adapted from the authors' script; changes are listed in the file) |
| `scienceqa/score_sqa.py` | Accuracy by group, next to the paper's Table 7 |
| `textvqa/make_textvqa.py` | Exports TextVQA questions and images |
| `textvqa/ocr_precompute.py` | Runs EasyOCR once per image; saves words, confidence and boxes |
| `textvqa/ocr_layout.py` | **Our method:** filters words, groups them into lines, assigns positions |
| `textvqa/prompts.py` | Builds the four prompts |
| `textvqa/run_textvqa_v1.py`, `run_two_gpus.py` | Run LLaVA on TextVQA, on one or two GPUs |
| `textvqa/score_textvqa.py` | Short-answer rule, VQA accuracy and contains accuracy |
| `textvqa/compare_textvqa.py`, `final_results.sh` | Compare prompts with bootstrap 95% confidence intervals |
| `textvqa/show_prompts.py`, `show_answers.py` | Show the prompts and answers for one question |
| `src/old/prompts.py`, `src/old/vqa_metric.py` | Shared prompt text and the official VQA metric |
| `src/llava.py` | Our short version of the LLaVA architecture, for study; the experiments use the authors' code |
| `outputs/` | Saved answers, OCR words, scores and environment records |

**Data flow:** image and question → EasyOCR words → lines with positions → prompt → LLaVA (greedy decoding) →
answers in JSONL → scores.

## Differences from the paper

- **Checkpoints:** ScienceQA uses `liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3` and TextVQA uses
  `liuhaotian/llava-v1-0719-336px-lora-merge-vicuna-13b-v1.3`. Both use Vicuna v1.3; the paper's model uses Vicuna v0.
- **Precision:** 4-bit instead of 16-bit, because of GPU memory.
- **Decoding:** greedy, so a run is repeatable.

## What is ours and what is reused

- **Ours:** the line grouping and position labels, the four-prompt experiment, the short-answer rule, and the analysis.
- **Reused:** [LLaVA](https://github.com/haotian-liu/LLaVA) code and checkpoints,
  [EasyOCR](https://github.com/JaidedAI/EasyOCR), the Rosetta OCR words included in
  [TextVQA](https://textvqa.org), [ScienceQA](https://github.com/lupantech/ScienceQA), and the answer normalization of
  the official [VQA evaluation code](https://github.com/GT-Vision-Lab/VQA).
