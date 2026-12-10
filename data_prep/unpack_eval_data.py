"""Turn the downloaded evaluation package back into the working layout (images as folders).

The package (data_prep/prepare_eval_data.py) stores each `images/` folder as one `images.zip`.
This copies the package to --out and extracts every images.zip next to itself, so the paths
match what the notebook and scripts expect (e.g. scienceqa/images/test/<pid>/image.png).
Kaggle extracts images.zip itself, into images/images/; that extra level is removed here. Then it
checks the counts in MANIFEST.json and that every question's image exists. Safe to re-run.

Usage:
  python data_prep/unpack_eval_data.py --package <downloaded folder> --out /content/data
"""
import argparse
import json
import shutil
import zipfile
from pathlib import Path


def count(folder: Path) -> int:
    return sum(1 for f in folder.rglob("*") if f.is_file()) if folder.exists() else 0


def missing_images(out: Path) -> list[str]:
    """Image paths the run scripts will open that do not exist."""
    sqa = json.loads((out / "scienceqa/llava_test_QCM-LEA.json").read_text())
    paths = [out / "scienceqa/images/test" / q["image"] for q in sqa if "image" in q]
    for split in ["val", "train50"]:
        for line in (out / "textvqa" / split / "questions.jsonl").read_text().splitlines():
            paths.append(out / "textvqa" / split / "images" / f"{json.loads(line)['image_id']}.jpg")
    return [str(p) for p in paths if not p.is_file()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True, help="folder that contains MANIFEST.json (or a parent of it)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    manifests = sorted(Path(args.package).rglob("MANIFEST.json"))
    if not manifests:
        raise SystemExit(f"No MANIFEST.json under {args.package}: wrong dataset or incomplete download")
    pkg = manifests[0].parent
    out = Path(args.out)
    manifest = json.loads((pkg / "MANIFEST.json").read_text())

    shutil.copytree(pkg, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns("images.zip"))
    expected = manifest.get("image_zips", {})
    for z in sorted(pkg.rglob("images.zip")):
        rel = z.parent.relative_to(pkg)
        folder = out / rel / "images"
        if count(folder) == expected.get(str(rel / "images.zip")):
            continue  # already extracted (or Kaggle extracted it and copytree copied it)
        print(f"extracting {rel / 'images.zip'}", flush=True)
        shutil.rmtree(folder, ignore_errors=True)
        tmp = out / rel / ".extracting"
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(z) as f:
            f.extractall(tmp)
        (tmp / "images").rename(folder)  # only a complete extraction gets the real name
        tmp.rmdir()

    for rel in expected:
        folder = out / Path(rel).parent / "images"
        if (folder / "images").is_dir():  # Kaggle's extraction: images/images/...
            for item in list((folder / "images").iterdir()):
                target = folder / item.name
                if target.exists():  # leftover of an interrupted earlier run
                    shutil.rmtree(target) if target.is_dir() else target.unlink()
                item.rename(target)
            (folder / "images").rmdir()

    bad = []
    for rel, n in expected.items():
        folder = out / Path(rel).parent / "images"
        got = count(folder)
        print(f"  {folder.relative_to(out)}: {got} files (expected {n})")
        if got != n:
            bad.append(str(folder))
    if bad:
        raise SystemExit(f"CHECK FAILED: wrong number of images in {bad}")
    missing = missing_images(out)
    if missing:
        raise SystemExit(f"CHECK FAILED: {len(missing)} question images not found, e.g. {missing[:3]}")
    print(f"Data ready in {out} (package built {manifest['built']})")


if __name__ == "__main__":
    main()
