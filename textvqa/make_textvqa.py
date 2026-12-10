"""Download TextVQA questions + images for the v1 experiments.

Source: TextVQA (Singh et al., CVPR 2019), Hugging Face mirror `lmms-lab-encoder/textvqa`.
  * validation: 5,000 questions (3,166 images). Final evaluation only - never tune on it.
  * train: 34,602 questions in 20 parquet shards (~10 GB). For the smoke test / tuning we read
    ONE shard only and sample from it (seed 42), so we don't download the whole split.

Images are written with their ORIGINAL bytes (no JPEG re-compression), so the model sees exactly
the dataset's image. (`ocr_tokens` is a field of the dataset itself; the baseline does not use it.)

Output (in --out-dir):
  questions.jsonl   one row per question: question_id, image_id, question, answers (10),
                    ocr_tokens (Rosetta OCR shipped with TextVQA), image_width, image_height
  images/<image_id>.jpg

Examples:
  python textvqa/make_textvqa.py --split validation --out-dir /content/textvqa_val
  python textvqa/make_textvqa.py --split train --n 50 --out-dir /content/textvqa_train50
"""
import argparse
import io
import json
import random
from pathlib import Path

REPO = "lmms-lab-encoder/textvqa"
TRAIN_SHARD = "data/train-00000-of-00020.parquet"
VAL_FILES = "data/validation-*.parquet"  # only the validation files, not the 10 GB train split
SEED = 42


def _save_image(img: dict, path: Path) -> None:
    data = img["bytes"]
    if data[:3] == b"\xff\xd8\xff":  # already JPEG: keep the original file byte for byte
        path.write_bytes(data)
    else:  # rare non-JPEG source: convert once
        from PIL import Image
        Image.open(io.BytesIO(data)).convert("RGB").save(path, quality=95)


def export(split: str, out_dir: str | Path, n: int | None = None) -> int:
    """Write questions.jsonl + images/ for a split (or a seed-42 sample of n questions)."""
    from datasets import Image as HFImage
    from datasets import load_dataset

    files = {"train": TRAIN_SHARD} if split == "train" else {"validation": VAL_FILES}
    # We load only some files of the repo on purpose, so skip the check that every split listed in the
    # dataset card was downloaded (newer `datasets` versions raise ExpectedMoreSplitsError otherwise).
    # Our own counts are checked by data_prep/prepare_eval_data.py.
    ds = load_dataset(REPO, data_files=files, split=split, verification_mode="no_checks")
    ds = ds.cast_column("image", HFImage(decode=False))
    idx = list(range(len(ds)))
    if n is not None and n < len(ds):
        idx = sorted(random.Random(SEED).sample(idx, n))

    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    tmp = out / "questions.jsonl.tmp"  # renamed at the end, so an interrupted run leaves no partial file
    with tmp.open("w") as f:
        for i in idx:
            ex = ds[i]
            path = out / "images" / f"{ex['image_id']}.jpg"
            if not path.exists():
                _save_image(ex["image"], path)
            f.write(json.dumps({
                "question_id": ex["question_id"],
                "image_id": ex["image_id"],
                "question": ex["question"],
                "answers": ex["answers"],
                "ocr_tokens": ex["ocr_tokens"],
                "image_width": ex["image_width"],
                "image_height": ex["image_height"],
            }, ensure_ascii=False) + "\n")
    tmp.rename(out / "questions.jsonl")
    n_img = len(list((out / "images").glob("*.jpg")))
    print(f"Wrote {len(idx)} {split} questions ({n_img} images) to {out}")
    return len(idx)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["validation", "train"], required=True)
    ap.add_argument("--n", type=int, default=None, help="random sample size (seed 42); default = all")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    export(args.split, args.out_dir, args.n)
