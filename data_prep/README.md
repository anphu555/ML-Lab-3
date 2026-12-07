# Evaluation data package (ScienceQA + TextVQA) on Kaggle

One person builds the data **once**, publishes it as a **Kaggle Dataset**, and every Colab run
downloads that single package (~1.2 GB) instead of fetching from four different sources. Everyone then
evaluates on byte-identical files, and the dataset link can be given in the submission.

What goes in the package (built by `prepare_eval_data.py`):

| Path | What | Used for |
| --- | --- | --- |
| `scienceqa/llava_test_QCM-LEA.json` | **all 4,241 test questions** | **main ScienceQA run** |
| `scienceqa/images/test/` | 2,017 test images | |
| `scienceqa/problems.json`, `pid_splits.json` | answers, categories, splits | scoring |
| `scienceqa/authors_predictions/` | authors' predictions: v0 = paper (90.92%), lcs558k v1.3 (91.09%) | comparison |
| `scienceqa/subsets/smoke20.json` | 20 image questions | smoke test only |
| `scienceqa/subsets/images_only.json` | the 2,017 image questions | only if compute runs out |
| `textvqa/val/questions.jsonl` + `images/` | **all 5,000 val questions**, 3,166 images (original files) | **main TextVQA run** |
| `textvqa/val/questions_2000.jsonl` | 2,000 val questions (seed 42) | only if compute runs out |
| `textvqa/train50/` | 50 **train** questions + images | smoke test: answer-format check (never tune on val) |
| `MANIFEST.json`, `README.md` | counts, sources, licenses, sha256 | report / reproducibility |

The evaluation always uses the **full** sets. The subsets are just short lists of question ids for the
smoke tests and for a fallback if the A100 time runs out. They add no images.

## Build it in a Kaggle notebook (recommended: no upload from your PC, no GPU needed)

1. kaggle.com → **Create → New Notebook**. Right panel → **Session options**: Accelerator **None** (CPU is
   enough), **Internet on** (needs a phone-verified account).
2. One cell:

```bash
%%bash
set -e
cd /tmp
[ -d ML-Lab-3 ] || git clone -q -b scienceqa-repro https://github.com/anphu555/ML-Lab-3.git
cd ML-Lab-3 && git pull -q
pip install -q datasets
python data_prep/prepare_eval_data.py --out /kaggle/working/llava-lab3-eval
```

   It takes a few minutes (downloads ~1.6 GB; about 1.5 min on a home connection in our test). It stops with
   `CHECK FAILED` if any count is wrong. At the end it prints the manifest.
3. **Save Version → Save & Run All (Commit)**. The committed run produces the files in **Output**.
4. Open the committed version → **Output** tab → **New Dataset**. Name it e.g. `llava-lab3-eval`.
   Keep it **Private** for now; the instructor's link must work in an incognito window, so switch it
   to **Public** before submitting (the dataset licenses allow redistribution with attribution, see the
   package `README.md`).
5. Send the team the dataset handle: `<your-kaggle-username>/llava-lab3-eval`.

(Alternative without Kaggle notebooks: run the same command on any computer, zip the folder and upload it
via **kaggle.com → Datasets → New Dataset**.)

## Use it in Colab

The notebook `notebooks/llava_v1_colab.ipynb` (cell 1.3) downloads it with `kagglehub`.
For a **private** dataset Colab needs your Kaggle API credentials:

1. kaggle.com → **Settings → API → Create New Token**.
2. Colab → key icon (**Secrets**) → add `KAGGLE_USERNAME` and `KAGGLE_KEY` (or `KAGGLE_API_TOKEN` if
   Kaggle gave you a single token), and allow notebook access.

The package lands in the Colab cache and is linked to `/content/data`.
