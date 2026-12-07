"""Turn the downloaded evaluation package back into the working layout (images as folders).

The package (data_prep/prepare_eval_data.py) stores each `images/` folder as one `images.zip`.
This copies the package to --out and extracts every images.zip next to itself, so the paths
match what the notebook and scripts expect (e.g. scienceqa/images/test/<pid>/image.png).
If Kaggle already extracted the zips, the folders are copied as they are. Then it checks the
counts in MANIFEST.json. Safe to re-run.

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

    bad = []
    for rel, n in expected.items():
        folder = out / Path(rel).parent / "images"
        got = count(folder)
        print(f"  {folder.relative_to(out)}: {got} files (expected {n})")
        if got != n:
            bad.append(str(folder))
    if bad:
        raise SystemExit(f"CHECK FAILED: wrong number of images in {bad}")
    print(f"Data ready in {out} (package built {manifest['built']})")


if __name__ == "__main__":
    main()
