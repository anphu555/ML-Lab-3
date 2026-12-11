"""Run EasyOCR once on every image of a question file and save the raw words (nothing is filtered).

Resumable: images already in --out are skipped.

  python textvqa/ocr_precompute.py --questions Q.jsonl --image-dir IMAGES --out OUT/ocr_val.jsonl
Output, one row per image:
  {"image_id", "width", "height", "seconds", "words": [{"text", "conf", "x0", "y0", "x1", "y1"}]}
"""
import argparse
import json
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["image_id"] for l in out.open()} if out.exists() else set()
    wanted = dict.fromkeys(json.loads(l)["image_id"] for l in open(args.questions) if l.strip())
    todo = [i for i in wanted if i not in done]
    print(f"OCR: {len(wanted)} images, {len(wanted) - len(todo)} already done, {len(todo)} to go", flush=True)
    if not todo:
        return

    import easyocr
    import numpy as np
    from PIL import Image

    reader = easyocr.Reader(["en"])
    with out.open("a") as f:
        for n, image_id in enumerate(todo, 1):
            # decoded like in run_textvqa_v1.py; positions refer to the full image, before CLIP's center crop
            image = Image.open(Path(args.image_dir) / f"{image_id}.jpg").convert("RGB")
            t0 = time.time()
            words = []
            for box, text, conf in reader.readtext(np.array(image)):
                xs, ys = [float(p[0]) for p in box], [float(p[1]) for p in box]
                words.append({"text": text, "conf": round(float(conf), 4),
                              "x0": min(xs), "y0": min(ys), "x1": max(xs), "y1": max(ys)})
            f.write(json.dumps({"image_id": image_id, "width": image.width, "height": image.height,
                                "seconds": round(time.time() - t0, 3), "words": words},
                               ensure_ascii=False) + "\n")
            f.flush()
            if n % 100 == 0 or n == len(todo):
                print(f"[ocr] {n}/{len(todo)}", flush=True)


if __name__ == "__main__":
    main()
