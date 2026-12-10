"""Compare TextVQA conditions on the same questions (runs on any computer, no GPU).

Prints VQA accuracy with a bootstrap 95% confidence interval, then the paired difference between every
two files. A difference whose interval excludes 0 is significant. Whole images are resampled, because
several questions can share one image.

  python textvqa/compare_textvqa.py --questions questions_2000.jsonl --rule none \
      baseline=outputs/v1/textvqa_v1_val.jsonl layout_ocr=outputs/v1/textvqa_v1_val_layout_ocr.jsonl
"""
import argparse
import itertools
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from src.old.vqa_metric import vqa_accuracy  # noqa: E402
from textvqa.score_textvqa import RULES, apply_rule, contains_accuracy  # noqa: E402


def interval(values: list[float], images: list[str], samples: int) -> tuple[float, float]:
    """95% bootstrap interval of the mean, resampling images."""
    groups = defaultdict(lambda: [0.0, 0])
    for v, image in zip(values, images):
        groups[image][0] += v
        groups[image][1] += 1
    groups = list(groups.values())
    rng = random.Random(42)
    means = []
    for _ in range(samples):
        drawn = rng.choices(groups, k=len(groups))
        means.append(sum(g[0] for g in drawn) / sum(g[1] for g in drawn))
    means.sort()
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="name=answers.jsonl")
    ap.add_argument("--questions", required=True, help="score exactly the questions in this file")
    ap.add_argument("--rule", choices=RULES, required=True)
    ap.add_argument("--samples", type=int, default=2000)
    args = ap.parse_args()

    questions = [json.loads(l) for l in open(args.questions) if l.strip()]
    images = [q["image_id"] for q in questions]
    acc = {}
    print(f"{len(questions)} questions, rule = {args.rule}\n")
    print(f"{'condition':<16}{'VQA acc':>8}   {'95% interval':<16}{'contains':>9}{'words':>7}{'s/q':>6}")
    for item in args.files:
        name, _, path = item.partition("=")
        rows = {r["question_id"]: r for r in map(json.loads, filter(str.strip, open(path)))}
        missing = [q["question_id"] for q in questions if q["question_id"] not in rows]
        if missing:
            raise SystemExit(f"{name}: {len(missing)} of the {len(questions)} questions have no answer yet")
        rows = [rows[q["question_id"]] for q in questions]
        preds = [apply_rule(r["prediction"], args.rule) for r in rows]
        acc[name] = [100 * vqa_accuracy(p, r["answers"]) for p, r in zip(preds, rows)]
        low, high = interval(acc[name], images, args.samples)
        n = len(rows)
        print(f"{name:<16}{sum(acc[name]) / n:>8.2f}   [{low:.2f}, {high:.2f}]  "
              f"{100 * sum(contains_accuracy(p, r['answers']) for p, r in zip(preds, rows)) / n:>9.2f}"
              f"{sum(len(p.split()) for p in preds) / n:>7.1f}{sum(r['seconds'] for r in rows) / n:>6.2f}")

    print(f"\n{'difference':<32}{'points':>7}   {'95% interval':<18}{'better':>7}{'worse':>7}")
    for a, b in itertools.combinations(acc, 2):
        diff = [y - x for x, y in zip(acc[a], acc[b])]
        low, high = interval(diff, images, args.samples)
        print(f"{b + ' - ' + a:<32}{sum(diff) / len(diff):>+7.2f}   {f'[{low:+.2f}, {high:+.2f}]':<18}"
              f"{sum(d > 0 for d in diff):>7}{sum(d < 0 for d in diff):>7}")


if __name__ == "__main__":
    main()
