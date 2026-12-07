"""Build the complete, frozen evaluation data package (ScienceQA + TextVQA) in one folder.

Run it once (e.g. in a Kaggle notebook, see data_prep/README.md), publish the folder as a
Kaggle Dataset, and every Colab run downloads that one package instead of fetching from 4 sources.
Everyone then evaluates on byte-identical files, and the package doubles as the dataset link for
the submission.

Output layout (--out):
  scienceqa/
    problems.json, pid_splits.json            official ScienceQA files (lupantech/ScienceQA)
    llava_test_QCM-LEA.json                   4,241 test questions in LLaVA format (authors' converter)
    subsets/images_only.json                  2,017 test questions that have an image
    subsets/smoke20.json                      20 image questions (seed 42) for the smoke test
    images/test/<pid>/image.png               test images (ScienceQA S3 test.zip)
    authors_predictions/*.json                authors' published predictions: v0 (paper, 90.92%)
                                              and the lcs558k v1.3 re-release (91.09%)
  textvqa/
    val/questions.jsonl, val/images/          the whole validation split: 5,000 q, 3,166 images
    val/questions_2000.jsonl                  seed-42 sample of 2,000 val questions (budget fallback)
    train50/questions.jsonl, train50/images/  50 train questions (seed 42) for the smoke test / tuning
  MANIFEST.json                               counts, sources, licenses, sha256 of every json/jsonl
  README.md                                   dataset card (sources, licenses, citations)
  dataset-metadata.json                       for `kaggle datasets create` (only with --kaggle-id)

Usage:
  python data_prep/prepare_eval_data.py --out /kaggle/working/llava-lab3-eval

Re-running is safe: finished steps are skipped.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import random
import shutil
import subprocess
import sys
import types
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

SQA_RAW = "https://raw.githubusercontent.com/lupantech/ScienceQA/main/data/scienceqa/"
LLAVA_RAW = "https://raw.githubusercontent.com/haotian-liu/LLaVA/main/"
SQA_IMAGES = "https://scienceqa.s3.us-west-1.amazonaws.com/images/test.zip"
AUTHORS_PREDICTIONS = {
    "test_sqa_llava_13b_v0.json": "paper model (Vicuna-13B v0, CC-595K): 90.92%, Table 7",
    "test_sqa_llava_lcs_558k_sqa_12e_vicuna_v1_3_13b.json": "llava-lcs558k-scienceqa-vicuna-13b-v1.3: 91.09%",
}
SEED = 42
EXPECTED = {"sqa_test": 4241, "sqa_test_images": 2017, "tvqa_val": 5000, "tvqa_val_images": 3166}


def download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}", flush=True)
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def check(name: str, got: int, expected: int) -> None:
    if got != expected:
        raise SystemExit(f"CHECK FAILED: {name} = {got}, expected {expected}")
    print(f"  ok: {name} = {got}")


# ----------------------------------------------------------------------------- ScienceQA
def prepare_scienceqa(root: Path) -> dict:
    print("[ScienceQA]", flush=True)
    sqa = root / "scienceqa"
    for f in ["problems.json", "pid_splits.json"]:
        download(SQA_RAW + f, sqa / f)
    for f in AUTHORS_PREDICTIONS:
        download(LLAVA_RAW + "llava/eval/table/results/" + f, sqa / "authors_predictions" / f)

    img_dir = sqa / "images" / "test"
    if not img_dir.exists():
        zpath = sqa / "images" / "test.zip"
        download(SQA_IMAGES, zpath)
        with zipfile.ZipFile(zpath) as z:
            z.extractall(sqa / "images")
        zpath.unlink()

    out = sqa / "llava_test_QCM-LEA.json"
    if not out.exists():
        # the authors' own converter (scripts/convert_sqa_to_llava.py), unchanged
        conv_dir = root / ".converter"
        for f in ["convert_sqa_to_llava.py", "convert_sqa_to_llava_base_prompt.py"]:
            download(LLAVA_RAW + "scripts/" + f, conv_dir / f)
        sys.modules.setdefault("fire", types.ModuleType("fire"))  # only used by its CLI entry point
        sys.path.insert(0, str(conv_dir))
        spec = importlib.util.spec_from_file_location("convert_sqa_to_llava", conv_dir / "convert_sqa_to_llava.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.convert_to_llava(str(sqa), "test", "QCM-LEA")
        shutil.rmtree(conv_dir)

    qs = json.load(open(out))
    img_qs = [q for q in qs if "image" in q]
    check("ScienceQA test questions", len(qs), EXPECTED["sqa_test"])
    check("ScienceQA test questions with an image", len(img_qs), EXPECTED["sqa_test_images"])
    missing = [q["image"] for q in img_qs if not (img_dir / q["image"]).exists()]
    check("ScienceQA missing image files", len(missing), 0)

    sub = sqa / "subsets"
    sub.mkdir(exist_ok=True)
    json.dump(img_qs, open(sub / "images_only.json", "w"), indent=1)
    # same rule as scienceqa/make_subset.py --images-only --n 20 (seed 42, original order)
    keep = set(random.Random(SEED).sample(range(len(img_qs)), 20))
    json.dump([q for i, q in enumerate(img_qs) if i in keep], open(sub / "smoke20.json", "w"), indent=1)
    return {"test_questions": len(qs), "test_questions_with_image": len(img_qs), "smoke": 20}


# ----------------------------------------------------------------------------- TextVQA
def prepare_textvqa(root: Path, n_train: int) -> dict:
    from textvqa.make_textvqa import export

    print("[TextVQA]", flush=True)
    tv = root / "textvqa"
    val, train = tv / "val", tv / f"train{n_train}"
    if not (val / "questions.jsonl").exists():
        export("validation", val)
    if not (train / "questions.jsonl").exists():
        export("train", train, n_train)

    rows = (val / "questions.jsonl").read_text().splitlines()
    check("TextVQA val questions", len(rows), EXPECTED["tvqa_val"])
    check("TextVQA val images", len(list((val / "images").glob("*.jpg"))), EXPECTED["tvqa_val_images"])
    keep = set(random.Random(SEED).sample(range(len(rows)), 2000))
    (val / "questions_2000.jsonl").write_text("\n".join(r for i, r in enumerate(rows) if i in keep) + "\n")
    n_tr = len((train / "questions.jsonl").read_text().splitlines())
    return {"val_questions": len(rows), "val_images": EXPECTED["tvqa_val_images"],
            "val_2000_subset": 2000, "train_questions": n_tr, "train_dir": train.name}


# ----------------------------------------------------------------------------- package files
DATASET_CARD = """# LLaVA Lab 03: evaluation data (ScienceQA test + TextVQA val)

Frozen copy of the evaluation data used in our ML Lab 03 reproduction of *Visual Instruction Tuning*
(LLaVA, NeurIPS 2023). Built by `data_prep/prepare_eval_data.py` in our repository. Nothing here is new
data: it is a repackaging of the public datasets below.

| Folder | Content | Source | License |
| --- | --- | --- | --- |
| `scienceqa/` | test split (4,241 q), images, LLaVA-format prompts, authors' predictions | ScienceQA (Lu et al., NeurIPS 2022), github.com/lupantech/ScienceQA; LLaVA repo (github.com/haotian-liu/LLaVA) for the converter and prediction files | CC BY-NC-SA 4.0 (ScienceQA); Apache-2.0 (LLaVA code/outputs) |
| `textvqa/val`, `textvqa/train50` | questions, 10 answers, images (plus the dataset's own Rosetta OCR tokens field) | TextVQA (Singh et al., CVPR 2019) via huggingface.co/datasets/lmms-lab-encoder/textvqa | annotations CC BY 4.0; images from OpenImages (CC BY 2.0) |

`MANIFEST.json` lists counts, the build date and the sha256 of every json/jsonl file.
Non-commercial, educational use. Please cite the original datasets.
"""


def write_package_files(root: Path, info: dict, kaggle_id: str | None) -> None:
    hashes = {}
    for p in sorted(root.rglob("*.json*")):
        if p.name in ("MANIFEST.json", "dataset-metadata.json") or "images" in p.parts:
            continue
        hashes[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    try:
        commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    manifest = {
        "built": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "builder": "data_prep/prepare_eval_data.py", "repo_commit": commit, "seed": SEED,
        "sources": {"scienceqa": SQA_RAW, "scienceqa_images": SQA_IMAGES,
                    "converter_and_predictions": LLAVA_RAW, "textvqa": "hf://datasets/lmms-lab-encoder/textvqa"},
        "authors_predictions": AUTHORS_PREDICTIONS, **info, "sha256": hashes,
    }
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    (root / "README.md").write_text(DATASET_CARD)
    if kaggle_id:
        (root / "dataset-metadata.json").write_text(json.dumps({
            "title": "LLaVA Lab3 eval data (ScienceQA + TextVQA)", "id": kaggle_id,
            "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}, indent=1))
    print(f"\nPackage ready: {root}")
    print(json.dumps({k: v for k, v in manifest.items() if k != "sha256"}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output folder (the future Kaggle Dataset)")
    ap.add_argument("--n-train", type=int, default=50, help="TextVQA train questions for the smoke test")
    ap.add_argument("--kaggle-id", default=None, help="<kaggle-username>/<dataset-slug>, writes dataset-metadata.json")
    args = ap.parse_args()

    root = Path(args.out).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    info = {"scienceqa": prepare_scienceqa(root)}
    info["textvqa"] = prepare_textvqa(root, args.n_train)
    write_package_files(root, info, args.kaggle_id)


if __name__ == "__main__":
    main()
