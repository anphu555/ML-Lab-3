"""Pick which ScienceQA test questions to run (the full test set is too slow on a T4).

Input : llava_test_QCM-LEA.json   (made by the authors' scripts/convert_sqa_to_llava.py)
Output: a smaller JSON with the same format, used by run_sqa.py.

Examples
    # every test question that has an image (2,017 questions)
    python scienceqa/make_subset.py --questions DATA/llava_test_QCM-LEA.json --out DATA/sqa_subset.json --images-only

    # a fixed random sample of 500 image questions (seed 42, same for everyone)
    python scienceqa/make_subset.py --questions DATA/llava_test_QCM-LEA.json --out DATA/sqa_subset.json --images-only --n 500

    # one Table 7 category: NAT SOC LAN TXT IMG NO G1-6 G7-12 (needs problems.json)
    python scienceqa/make_subset.py --questions DATA/llava_test_QCM-LEA.json --out DATA/sqa_subset.json \
        --category SOC --problems DATA/problems.json

    # everything (4,241 questions) - only if you have the GPU time
    python scienceqa/make_subset.py --questions DATA/llava_test_QCM-LEA.json --out DATA/sqa_subset.json
"""
import argparse
import json
import random

from score_sqa import CATS, categories

SEED = 42


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--images-only", action="store_true", help="keep only questions that have an image")
    ap.add_argument("--category", choices=[c for c in CATS if c != "Avg"], help="keep only this Table 7 category")
    ap.add_argument("--problems", help="path to problems.json (needed with --category)")
    ap.add_argument("--n", type=int, default=None, help="random sample size (seed 42); default = keep all")
    args = ap.parse_args()
    if args.category and not args.problems:
        ap.error("--category needs --problems")

    qs = json.load(open(args.questions))
    if args.images_only:
        qs = [q for q in qs if "image" in q]
    if args.category:
        problems = json.load(open(args.problems))
        qs = [q for q in qs if args.category in categories(problems[q["id"]])]
    if args.n is not None and args.n < len(qs):
        keep = set(random.Random(SEED).sample(range(len(qs)), args.n))
        qs = [q for i, q in enumerate(qs) if i in keep]  # keep original order

    json.dump(qs, open(args.out, "w"), indent=1)
    n_img = sum("image" in q for q in qs)
    print(f"Wrote {len(qs)} questions ({n_img} with image) to {args.out}")


if __name__ == "__main__":
    main()
