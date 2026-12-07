# ScienceQA reproduction on Google Colab Pro (A100)

> **Easiest: use the notebook [`notebooks/llava_v1_colab.ipynb`](../notebooks/llava_v1_colab.ipynb).** It runs
> these same ScienceQA steps and the TextVQA v1 experiments in one place. This page explains the
> ScienceQA steps in more detail.

This is the **Colab version** of [`README.md`](README.md) (the Kaggle guide). Read section 0 of
`README.md` for what ScienceQA is and what we're reproducing (paper: **90.92%**; the
authors' own predictions for this checkpoint: **91.09%**).
Nothing is trained: the instructor confirmed (2026-12-07) that the reproduction only needs
evaluation on ScienceQA plus one new dataset.

**Why Colab A100 is better than Kaggle T4:** the A100 has 40 GB of memory, so the 13B model runs
in **fp16, the same precision as the paper**, with no 4-bit quantization. It's also several times
faster, so one person can probably run the **whole test set (4,241 questions)** with no team split.
That removes two caveats from the report at once (4-bit and subset).

---

## 0. Pick the GPU

**Runtime → Change runtime type → A100 GPU** (turn **High-RAM on** if offered) → **Save**.

| GPU | Use it? |
| --- | --- |
| **A100** | **Yes.** fp16 fits (~27 GB of 40 GB) |
| G4 | Probably works (96 GB), but it's a newer GPU and less tested with this 2023 code. Use it only if A100 is unavailable |
| L4 / T4 | Only with `--precision 4bit` (fp16 doesn't fit), and slower |

Colab Pro spends **compute units** per hour, and A100 costs the most. You can see the rate under
**Runtime → View resources**. Check it against your remaining units before the big run.

---

## 1. Connect Google Drive (Cell 1)

Answers are saved to Drive **after every question**, so if Colab disconnects, nothing is lost.

```python
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/ML-Lab-3-sqa
```

## 2. Install (Cell 2)

```bash
%%bash
set -e
cd /content
[ -d ML-Lab-3 ] || git clone -b scienceqa-repro https://github.com/anphu555/ML-Lab-3.git
[ -d LLaVA ]    || git clone https://github.com/haotian-liu/LLaVA.git
cd ML-Lab-3 && git pull -q && cd ..
pip install -q -e LLaVA --no-deps
pip install -q "transformers==4.37.2" sentencepiece shortuuid \
    "einops==0.6.1" "einops-exts==0.0.4" "timm==0.6.13" fire bitsandbytes
echo "INSTALL OK"
```

Expected: `INSTALL OK`, plus a long list of `pip's dependency resolver` complaints. Those are
**only warnings** (see `README.md` step 2). You don't need to restart the runtime: every model run
below starts a fresh Python process.

## 3. Download ScienceQA (Cell 3)

```bash
%%bash
set -e
DATA=/content/sqa_data
mkdir -p $DATA/images && cd $DATA
wget -q -nc https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/problems.json
wget -q -nc https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/pid_splits.json
wget -q -nc https://raw.githubusercontent.com/haotian-liu/LLaVA/main/llava/eval/table/results/test_sqa_llava_lcs_558k_sqa_12e_vicuna_v1_3_13b.json
cd images && [ -d test ] || (wget -q https://scienceqa.s3.us-west-1.amazonaws.com/images/test.zip && unzip -q test.zip && rm test.zip)
cd /content
python LLaVA/scripts/convert_sqa_to_llava.py convert_to_llava \
    --base-dir $DATA --prompt-format "QCM-LEA" --split test
```
Expected: `Number of samples: 4241`.

## 4. Smoke test: 20 questions (Cell 4)

```bash
%%bash
set -e
cd /content/ML-Lab-3
DATA=/content/sqa_data
python scienceqa/make_subset.py --questions $DATA/llava_test_QCM-LEA.json \
    --out $DATA/smoke.json --images-only --n 20
rm -f /content/smoke.jsonl
python scienceqa/run_sqa.py --precision fp16 \
    --question-file $DATA/smoke.json --image-folder $DATA/images/test \
    --answers-file /content/smoke.jsonl
python scienceqa/score_sqa.py --base-dir $DATA --result-file /content/smoke.jsonl \
    --authors-file $DATA/test_sqa_llava_lcs_558k_sqa_12e_vicuna_v1_3_13b.json
head -c 1500 /content/smoke.jsonl
```

The first run downloads the model (~26 GB, a few minutes). Check:
- `model loaded (fp16): parameters on ['cuda:0'], GPU memory ~26 GB`
- `Scored 20 questions (0 with no parseable answer ...)`, and the text ends in `The answer is X.`
- **`Average X s/question`**: write it down, it decides step 5

If it crashes with **out of memory**, use `--precision 4bit` everywhere instead of `fp16`, and
tell the team (the report then has to mention 4-bit). For any other error, copy the full output
and ask.

## 5. Decide what to run

Time = questions × seconds per question:

| s/question (from step 4) | Full test, 4,241 q | Image questions, 2,017 q |
| --- | --- | --- |
| 4 s | 4.7 h | 2.2 h |
| 6 s | 7.1 h | 3.4 h |
| 10 s | 11.8 h | 5.6 h |

- **Full test set (recommended if ≤ ~8 s/question and you have the compute units):** directly
  comparable with the paper's Table 7, with no subset caveat.
- **Image questions only:** if it's slower or units are tight.

## 6. The real run (Cell 5)

Set `SUBSET` (`""` = full test, `"--images-only"` = image questions) and run:

```bash
%%bash
SUBSET=""        # "" = full test set (4,241) | "--images-only" = 2,017 image questions
cd /content/ML-Lab-3
DATA=/content/sqa_data
OUT=/content/drive/MyDrive/ML-Lab-3-sqa
python scienceqa/make_subset.py --questions $DATA/llava_test_QCM-LEA.json \
    --out $DATA/sqa_subset.json $SUBSET
python scienceqa/run_sqa.py --precision fp16 \
    --question-file $DATA/sqa_subset.json --image-folder $DATA/images/test \
    --answers-file $OUT/scienceqa_answers.jsonl 2>&1 | tee -a $OUT/run_log.txt
```

Progress is printed every 10 questions (`[chunk 0] 120/4241  last 5.3s`).

**Keep the Colab tab open and the computer awake.** Colab Pro can stop a runtime when the browser
is closed or idle for long.

**If Colab disconnects or the runtime stops:** reconnect, run **Cells 1, 2, 3 again** (mount,
install, data; they're quick the second time), then **Cell 5 again with the same `SUBSET`**. It
reads the answers file on Drive and continues where it stopped (`... N already done, M to go`).

## 7. Score and save (Cell 6)

```bash
%%bash
cd /content/ML-Lab-3
DATA=/content/sqa_data
OUT=/content/drive/MyDrive/ML-Lab-3-sqa
EXPECT=all       # "all" for the full test set, "images" for --images-only
python scienceqa/score_sqa.py --base-dir $DATA --result-file $OUT/scienceqa_answers.jsonl \
    --authors-file $DATA/test_sqa_llava_lcs_558k_sqa_12e_vicuna_v1_3_13b.json \
    --out-csv $OUT/scienceqa_results.csv --expect $EXPECT | tee $OUT/scienceqa_score.txt
pip freeze > $OUT/scienceqa_env.txt; nvidia-smi > $OUT/scienceqa_gpu.txt
```

The first line must say **`Complete: all ... expected questions answered.`** If it says
`MISSING`, the run isn't finished, so run Cell 5 again.

Then upload these from the Drive folder `ML-Lab-3-sqa` to GitHub, branch `scienceqa-repro`,
folder `outputs/` (**Add file → Upload files**):
`scienceqa_answers.jsonl`, `scienceqa_results.csv`, `scienceqa_score.txt`, `scienceqa_env.txt`,
`scienceqa_gpu.txt`, `run_log.txt`.

Read the table as explained in `README.md` step 7. Compare **"Ours (fp16, greedy)"** with
**"Authors' predictions, same ids"** first. For the report, follow `README.md` step 9. With fp16
on the full test set, the differences from the paper reduce to: Vicuna v1.3 checkpoint instead of
v0, greedy decoding, newer library versions, and a different GPU.
