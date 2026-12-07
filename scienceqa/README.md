# ScienceQA reproduction: step-by-step guide for Kaggle

> **Have Colab Pro with an A100? Use [`COLAB.md`](COLAB.md) instead.** It runs the model in
> fp16 (the paper's precision), faster, with no team split. This Kaggle guide is the free fallback.

**Goal:** reproduce the paper's main ScienceQA result, **LLaVA = 90.92%** (Table 7 of Liu et al.,
NeurIPS 2023), using the authors' released checkpoint. This is the "reproduce at least one key
result" requirement in the lab sheet, §3.3.4.

You do **not** train anything. You download the authors' finished model, let it answer ScienceQA
test questions, and compare the score with the paper.
The instructor confirmed (2026-12-07) that the reproduction only needs evaluation, no training:
ScienceQA (a dataset from the paper) plus one new dataset (TextVQA).

---

## 0. What you need to know first (2 minutes)

**What ScienceQA is:** multiple-choice science questions from school exams (grades 1–12). Some
have an image (a map, a diagram, a chart). The model reads the question and the options, writes a
short explanation, and ends with `The answer is B.` We check whether B is correct.

**Which model:** `liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3`
- This is the authors' re-release of the ScienceQA model: same method and training recipe as the
  paper, newer Vicuna (v1.3 instead of v0). The paper's exact v0 weights are only available as
  "delta weights", which need the original LLaMA weights (restricted access), so we don't use them.
- The authors published their own predictions for this checkpoint. They score **91.09%** on the
  full test set. We compare against that number and the paper's 90.92%.

**Why it's slow:** 13B parameters, 4-bit, on a T4, and the model writes a whole explanation
(up to 1,024 tokens) before the answer. Expect **~15–40 seconds per question**. Measure it in
step 4 before starting the big run.

**Files in this folder:**

| File | What it does |
| --- | --- |
| `make_subset.py` | Picks which test questions to run (image questions only, or a fixed random sample with seed 42) |
| `run_sqa.py` | Runs the model. It's the authors' `model_vqa_science.py` with 5 small changes, explained at the top of the file |
| `score_sqa.py` | Computes accuracy by category, in the same layout as the paper's Table 7 |

---

## 1. Create the Kaggle notebook

1. Kaggle → **Create → New Notebook**.
2. Right panel → **Session options**:
   - **Accelerator: GPU T4 ×2** (two GPUs means we can run two halves at the same time)
   - **Internet: On** (needs a phone-verified Kaggle account)
3. Paste each cell below into its own notebook cell.

> Disk note: the model is ~26 GB. It downloads into `~/.cache/huggingface`, which is fine.
> **Do not** move the Hugging Face cache into `/kaggle/working`, which only holds 20 GB.

---

## 2. Install (Cell 1)

```bash
%%bash
set -e   # stop at the first error so the real message is easy to find
cd /kaggle/working
# -b scienceqa-repro: these scripts live on this branch until it is merged into main
# (the "[ -d ... ] ||" part skips the clone if you re-run this cell)
[ -d ML-Lab-3 ] || git clone -b scienceqa-repro https://github.com/anphu555/ML-Lab-3.git
[ -d LLaVA ]    || git clone https://github.com/haotian-liu/LLaVA.git
# --no-deps: don't let the old LLaVA repo downgrade Kaggle's PyTorch
pip install -q -e LLaVA --no-deps
# The LLaVA repo was written for transformers 4.37.2. We pin only that and let pip pick
# tokenizers/sentencepiece versions that have ready-made packages for Kaggle's Python 3.13
# (the repo's old pins, e.g. sentencepiece==0.1.99, don't, and fail to compile).
pip install -q "transformers==4.37.2" sentencepiece shortuuid \
    "einops==0.6.1" "einops-exts==0.0.4" "timm==0.6.13" fire bitsandbytes
echo "INSTALL OK"
```

**Expected:** `INSTALL OK`, followed by a long `ERROR: pip's dependency resolver ...` list
(`llava requires torch==2.1.2`, `gradio ...`, `sentence-transformers ...`, etc.). That list is
only a **warning**: we skip the repo's old pins on purpose, and the other packages it mentions
aren't used here. Ignore it.

If this cell fails, the real error is the **red text above** the long `CalledProcessError`
traceback, so read or copy that part.

Then **Run → Restart kernel** once, so Python picks up the new `transformers`.

Quick check (Cell 2):
```python
import transformers, torch, llava
print(transformers.__version__, torch.__version__, torch.cuda.device_count(), "GPUs")
```
Expected: `4.37.2 ... 2 GPUs`. If this fails, see **Troubleshooting** at the bottom.

---

## 3. Download ScienceQA (Cell 3)

```bash
%%bash
DATA=/kaggle/working/sqa_data
mkdir -p $DATA/images && cd $DATA
# question text, answers, and train/val/test split (from the official ScienceQA repo)
wget -q https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/problems.json
wget -q https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/pid_splits.json
# the authors' own predictions for this checkpoint (to compare with)
wget -q https://raw.githubusercontent.com/haotian-liu/LLaVA/main/llava/eval/table/results/test_sqa_llava_lcs_558k_sqa_12e_vicuna_v1_3_13b.json
# test images only
cd images && wget -q https://scienceqa.s3.us-west-1.amazonaws.com/images/test.zip && unzip -q test.zip && rm test.zip
cd /kaggle/working
# convert to the prompt format the model was trained on (authors' script)
python LLaVA/scripts/convert_sqa_to_llava.py convert_to_llava \
    --base-dir $DATA --prompt-format "QCM-LEA" --split test
ls $DATA
```
Expected: the last command prints `Number of samples: 4241`, and `llava_test_QCM-LEA.json` appears
in the folder.

What a question looks like after conversion:
```
What is the name of the colony shown?
Context: N/A
Options: (A) Maryland (B) New Hampshire (C) Rhode Island (D) Vermont
<image>
```

---

## 4. Smoke test: 20 questions on one GPU (Cell 4)

**One person does this first, interactively**, before everyone starts the real run. It checks
that everything loads and measures the speed.

```bash
%%bash
set -e   # stop at the first error
cd /kaggle/working/ML-Lab-3
DATA=/kaggle/working/sqa_data
python scienceqa/make_subset.py --questions $DATA/llava_test_QCM-LEA.json \
    --out $DATA/smoke.json --images-only --n 20
CUDA_VISIBLE_DEVICES=0 python scienceqa/run_sqa.py \
    --question-file $DATA/smoke.json --image-folder $DATA/images/test \
    --answers-file /kaggle/working/smoke.jsonl
python scienceqa/score_sqa.py --base-dir $DATA --result-file /kaggle/working/smoke.jsonl \
    --authors-file $DATA/test_sqa_llava_lcs_558k_sqa_12e_vicuna_v1_3_13b.json
```

The first run downloads the model, which takes ~10 minutes. Then check:
- a line `model loaded: parameters on ['cuda:0'], GPU memory ~7 GB`
- the answers file has text ending in `The answer is X.`: `head -c 1500 /kaggle/working/smoke.jsonl`
- `Scored 20 questions (0 with no parseable answer ...)`
- the **average s/question** line at the bottom. Write it down.

---

## 5. Plan the split (agree on this as a team before anyone starts)

**Why split:** one question takes ~20–35 s, and one GPU answers one question at a time.
Kaggle gives **each account** 2 GPUs (T4 ×2) and ~30 GPU-hours per week. If several teammates each
run a different part of the questions on their own accounts, the parts run at the same time and
the whole job finishes much sooner. It also doesn't use anyone else's quota (e.g. the person running
TextVQA).

The questions are cut into `2 × PEOPLE` equal **chunks**, one per GPU. Person number `ME` runs chunks
`2×ME` (on GPU 0) and `2×ME + 1` (on GPU 1). With 3 people:

| Person | `ME` | Chunks | GPUs |
| --- | --- | --- | --- |
| A | 0 | 0, 1 | 2 |
| B | 1 | 2, 3 | 2 |
| C | 2 | 4, 5 | 2 |

**Agree on these two settings, identical for everyone:**
1. `PEOPLE`: how many people run ScienceQA.
2. `SUBSET`: `--images-only` = the 2,017 test questions with an image (**recommended**, since
   images are what LLaVA is about), or `""` = the full test set (4,241, best match to the paper).

The question list is deterministic, so with the same settings everyone gets the same list and the
chunks fit together with no gaps or overlaps. If two people use different settings, the
chunks won't fit together. Then give each person a **different** `ME`: 0, 1, 2, ...

**Time per person** (at 20 s/question, plus ~20 min for install, data and model download):

| PEOPLE | 2,017 image questions | 4,241 full test |
| --- | --- | --- |
| 1 | 5.6 h | 11.8 h (too close to the 12 h limit) |
| 2 | 2.8 h | 5.9 h |
| 3 | 1.9 h | 3.9 h |
| 4 | 1.4 h | 2.9 h |

(At 35 s/question, multiply by ~1.75. Use the speed from the smoke test.)

---

## 6. Run your share with "Save & Run All" (Cell 5)

Your notebook for the real run needs only **Cell 1 (install), Cell 3 (data) and Cell 5 (below)**.
Delete Cell 2 and the smoke test (Cell 4) if they're still in the notebook. Only one person needs to
do the smoke test, before everyone starts. **Edit the three lines at the top of Cell 5:**

```bash
%%bash
# ======== EDIT THESE 3 LINES ========
PEOPLE=3                 # how many people run ScienceQA       (SAME for everyone)
ME=0                     # your number: 0, 1, 2, ...           (DIFFERENT for everyone)
SUBSET="--images-only"   # "--images-only" or "" for full test (SAME for everyone)
# ====================================
cd /kaggle/working/ML-Lab-3
DATA=/kaggle/working/sqa_data
python scienceqa/make_subset.py --questions $DATA/llava_test_QCM-LEA.json \
    --out $DATA/sqa_subset.json $SUBSET
# download the model once, before both GPUs start (so they don't download it twice at the same time)
python -c "from huggingface_hub import snapshot_download; snapshot_download('liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3')"
CHUNKS=$((2 * PEOPLE))
for GPU in 0 1; do
  IDX=$((2 * ME + GPU))
  echo "GPU $GPU -> chunk $IDX of $CHUNKS"
  CUDA_VISIBLE_DEVICES=$GPU python scienceqa/run_sqa.py \
      --question-file $DATA/sqa_subset.json --image-folder $DATA/images/test \
      --answers-file /kaggle/working/sqa_chunk$IDX.jsonl \
      --num-chunks $CHUNKS --chunk-idx $IDX > /kaggle/working/sqa_log$IDX.txt 2>&1 &
  if [ $GPU -eq 0 ]; then sleep 240; fi   # load the 2nd model 4 min later, so CPU RAM isn't exhausted
done
wait
tail -n 3 /kaggle/working/sqa_log*.txt
wc -l /kaggle/working/sqa_chunk*.jsonl
pip freeze > /kaggle/working/scienceqa_env.txt; nvidia-smi > /kaggle/working/scienceqa_gpu.txt
```

**How to run it:**
1. Top right: **Save Version** → choose **Save & Run All (Commit)** → **Save**.
2. Kaggle now runs the whole notebook top to bottom **in the background**, and you can close the
   browser. You don't need to restart the kernel: Cell 5 runs the model in separate processes, which
   load the new `transformers` themselves.
3. Watch it under **View Active Events** (bottom left), or open the version and look at **Logs**.
   The progress lines go into `sqa_log*.txt`, so the log shows little until the run ends.
4. When it shows **Complete**, open that version → **Output** tab → download your two files
   `sqa_chunk<2×ME>.jsonl` and `sqa_chunk<2×ME+1>.jsonl` (for example, ME=1 → `sqa_chunk2.jsonl`,
   `sqa_chunk3.jsonl`). Person 0 also downloads `scienceqa_env.txt` and `scienceqa_gpu.txt`.
5. Upload them on GitHub: open the `scienceqa-repro` branch → folder `outputs/scienceqa_chunks/`
   → **Add file → Upload files** → commit. (If the folder doesn't exist yet, type
   `outputs/scienceqa_chunks/` in front of the file name when uploading.)

**Check the line count:** each of your two files should have about `questions ÷ (2 × PEOPLE)` lines
(e.g. 2,017 ÷ 6 ≈ 336). The `wc -l` at the end of Cell 5 prints it.

**If the run failed or stopped early:** look at the end of `sqa_log*.txt` in the Output tab for the
error. Fix it (or ask), then just **Save & Run All** again. Your share is only a few hours, so
starting over is simpler than resuming.

---

## 7. Merge and score (one person, on any computer, no GPU needed)

When all chunk files are on GitHub:

```bash
git checkout scienceqa-repro && git pull
# metadata needed for scoring (small files, no images needed)
mkdir -p /tmp/sqa && cd /tmp/sqa
wget -q https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/problems.json
wget -q https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/pid_splits.json
wget -q https://raw.githubusercontent.com/haotian-liu/LLaVA/main/llava/eval/table/results/test_sqa_llava_lcs_558k_sqa_12e_vicuna_v1_3_13b.json
cd -
cat outputs/scienceqa_chunks/sqa_chunk*.jsonl > outputs/scienceqa_answers.jsonl
python3 scienceqa/score_sqa.py --base-dir /tmp/sqa --result-file outputs/scienceqa_answers.jsonl \
    --authors-file /tmp/sqa/test_sqa_llava_lcs_558k_sqa_12e_vicuna_v1_3_13b.json \
    --out-csv outputs/scienceqa_results.csv --expect images     # --expect all for the full test set
```

The first line of output must say **`Complete: all 2017 expected questions answered.`**
(or 4241 for the full test). If it says `WARNING: ... MISSING`, someone's chunk file is missing or
their run didn't finish. Find out whose before using the numbers.

Example output format (these numbers are the authors' predictions on 500 image questions, **not**
ours):
```
                                     NAT     SOC     LAN     TXT     IMG      NO    G1-6   G7-12     Avg
n (our questions)                    302     191       7     315     500       0     358     142     500
Ours (4-bit, greedy)               ...
Authors' predictions, same ids     85.43   93.72   71.43   85.40   88.40     nan   90.22   83.80   88.40
Paper Table 7 (full test set)      90.36   95.95   88.00   89.49   88.00   90.66   90.93   90.90   90.92
```

**How to read it:**
- **NAT / SOC / LAN**: natural, social and language science questions.
- **TXT / IMG / NO**: the question has a text context / an image / no context. One question can
  count as both TXT and IMG.
- **G1-6 / G7-12**: grade level.
- **Compare "Ours" with "Authors' predictions, same ids" first.** That's the fair comparison:
  same model, same questions. The only differences are 4-bit quantization, greedy decoding and
  library versions.
- Compare with the paper's row only with care. It was measured on all 4,241 questions, and a
  subset has a different mix (the example above shows the authors' own model scoring 88.40%, not
  90.92%, on 500 image questions).
- `nan` = no questions of that kind in your subset (image-only runs have no "NO" questions).

---

## 8. Save the results to GitHub

After merging (step 7), commit these on the `scienceqa-repro` branch:
- `outputs/scienceqa_answers.jsonl`: every raw answer, so analysis never needs the GPU again
- `outputs/scienceqa_results.csv`: the table above
- `outputs/scienceqa_env.txt`, `outputs/scienceqa_gpu.txt`: environment, for the report
- also write down `PEOPLE`, `SUBSET` and the average s/question (printed by the scorer)

---

## 9. What to write in the report

- The results table (Ours vs Authors' same ids vs Paper).
- **Differences from the paper and why:**
  1. Checkpoint: Vicuna-13B **v1.3** re-release, not the paper's v0. The authors' own score for it
     is 91.09%.
  2. **4-bit NF4 quantization** on one 16 GB T4, vs fp16 on 8× A100 in the paper.
  3. **Greedy decoding** instead of the authors' default temperature 0.2.
  4. **Subset** (state which one and how many questions) because of GPU time.
  5. Newer PyTorch / library versions (`scienceqa_env.txt`).
- **Why LLaVA-Bench is not reproduced:** it's scored by a GPT-4 judge, which is a paid API, and
  the GPT-4 version used in 2023 is no longer available, so the numbers can't be reproduced.
- A few example outputs: one correct and one wrong, with the model's explanation.

---

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `import llava` fails, or errors mentioning `transformers` | Make sure Cell 1 finished, then **restart the kernel**. Check `transformers.__version__ == 4.37.2`. |
| Cell 1: `Failed building wheel for ...` / `error: subprocess-exited-with-error` | A package version too old for Kaggle's Python 3.13. Remove its `==version` pin and re-run. |
| Errors that look like a PyTorch incompatibility (e.g. missing attributes in `torch`) | You can't install the repo's original `torch==2.1.2`, because it has no Python 3.13 build. Copy the error and ask, since it needs a small code patch. |
| `bitsandbytes` / CUDA errors | `pip install -U bitsandbytes`, then restart |
| CUDA out of memory | Each process must see **one** GPU, so keep `CUDA_VISIBLE_DEVICES=$i`. Don't run the smoke test while the real run is going. |
| Kernel dies while loading the second model (CPU RAM) | Increase the `sleep 240` in Cell 5 |
| Many "no parseable answer" | Look at the raw text. If it's cut off mid-explanation, the answer never appeared; the authors use `--max-new-tokens 1024`, so keep it. |
| Scores far below the "same ids" row | Check the smoke-test outputs make sense, and that `--conv-mode` is `llava_v1` (the default) |
