# ScienceQA reproduction: step-by-step guide for Kaggle

**Goal:** reproduce the paper's main ScienceQA result, **LLaVA = 90.92%** (Table 7 of Liu et al.,
NeurIPS 2023), using the authors' released checkpoint. This is the "reproduce at least one key
result" requirement in the lab sheet, §3.3.4.

You do **not** train anything. You download the authors' finished model, let it answer ScienceQA
test questions, and compare the score with the paper.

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
| `run_sqa.py` | Runs the model. It's the authors' `model_vqa_science.py` with 4 small changes, explained at the top of the file |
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

**Always do this first.** It checks that everything loads and measures the speed.

```bash
%%bash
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
- the answers file has text ending in `The answer is X.`: `head -c 1500 /kaggle/working/smoke.jsonl`
- `Scored 20 questions (0 with no parseable answer ...)`
- the **average s/question** line at the bottom. Write it down.

---

## 5. Choose how many questions to run

With 2 GPUs, total time ≈ `questions × seconds_per_question ÷ 2`. A Kaggle session lasts **at most
12 hours**, and the weekly GPU quota is ~30 hours, which is **shared with the TextVQA runs**.

| Option | Questions | at 20 s/q | at 35 s/q |
| --- | --- | --- | --- |
| **A (recommended)**: all image questions | 2,017 | ~5.6 h | ~9.8 h |
| B: random 1,000 image questions | 1,000 | ~2.8 h | ~4.9 h |
| C: full test set | 4,241 | ~11.8 h | ~20.6 h (needs 2 sessions) |

Image questions are the multimodal part, which is what LLaVA is about, so option A is the best
use of GPU time. Use B if you measured more than ~35 s/q.

---

## 6. The real run (Cell 5)

Change the `make_subset.py` line to match your option:
- A: `--images-only`
- B: `--images-only --n 1000`
- C: no extra flags

```bash
%%bash
cd /kaggle/working/ML-Lab-3
DATA=/kaggle/working/sqa_data
python scienceqa/make_subset.py --questions $DATA/llava_test_QCM-LEA.json \
    --out $DATA/sqa_subset.json --images-only
for i in 0 1; do
  CUDA_VISIBLE_DEVICES=$i nohup python scienceqa/run_sqa.py \
      --question-file $DATA/sqa_subset.json --image-folder $DATA/images/test \
      --answers-file /kaggle/working/sqa_chunk$i.jsonl \
      --num-chunks 2 --chunk-idx $i > /kaggle/working/sqa_log$i.txt 2>&1 &
  sleep 240   # start GPU 1 four minutes later so the two model loads don't run out of CPU RAM together
done
wait
```

GPU 0 answers the first half and GPU 1 the second half. Each answer is saved to the
`.jsonl` file as soon as it's produced.

**To run without keeping the browser open:** click **Save Version → Save & Run All (Commit)**.
Kaggle runs the whole notebook in the background (max 12 h) and keeps everything in
`/kaggle/working` as the version's output.

**Check progress** (in another cell, interactive mode):
```bash
!tail -n 2 /kaggle/working/sqa_log0.txt /kaggle/working/sqa_log1.txt
!wc -l /kaggle/working/sqa_chunk*.jsonl
```

**If the session dies halfway:** nothing is lost. Get the two `sqa_chunk*.jsonl` files back from
the stopped version's Output tab (or add that version as an input), copy them into
`/kaggle/working/`, and run Cell 5 again with the **same** subset command. `run_sqa.py` skips every
question already in the file. Don't change the subset options between restarts, or the
halves will be different.

---

## 7. Score it (Cell 6)

```bash
%%bash
cd /kaggle/working/ML-Lab-3
DATA=/kaggle/working/sqa_data
cat /kaggle/working/sqa_chunk0.jsonl /kaggle/working/sqa_chunk1.jsonl > outputs/scienceqa_answers.jsonl
python scienceqa/score_sqa.py --base-dir $DATA --result-file outputs/scienceqa_answers.jsonl \
    --authors-file $DATA/test_sqa_llava_lcs_558k_sqa_12e_vicuna_v1_3_13b.json \
    --out-csv outputs/scienceqa_results.csv
pip freeze > outputs/scienceqa_env.txt; nvidia-smi > outputs/scienceqa_gpu.txt
```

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

Download these from `/kaggle/working/ML-Lab-3/outputs/` (or the version's Output tab) and commit
them:
- `outputs/scienceqa_answers.jsonl`: every raw answer, so analysis never needs the GPU again
- `outputs/scienceqa_results.csv`: the table above
- `outputs/scienceqa_env.txt`, `outputs/scienceqa_gpu.txt`: environment, for the report
- also write down which option (A/B/C) you ran and the average s/question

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
