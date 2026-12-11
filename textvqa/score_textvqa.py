"""Score TextVQA answer files from run_textvqa_v1.py (runs on any computer, no GPU).

For every answers file it prints:
  VQA acc        official VQA accuracy (src/old/vqa_metric.py) of the answer after --rule
  contains acc   relaxed check: an annotator answer counts as matched if it appears as whole
                 words inside our answer (same min(1, matches/3) formula). Useful when v1 answers
                 in a sentence ("The brand is Dakota."). Caveat: it rewards long answers, so it is
                 reported NEXT TO the official metric, never instead of it.
  words          average answer length and % of answers longer than 3 words
  s/q, tokens    average generation seconds and prompt length

--rule is the post-processing applied to the raw text before scoring. Choose it on the TRAIN
smoke test, then keep it fixed for validation:
  none             raw text
  first_sentence   keep text up to the first newline or ". ", drop a trailing period
  short_answer     pull the answer out of a full sentence: yes/no, else the quoted text, else what
                   follows the verb ("The plane is numbered 34." -> "34")

Example:
  python textvqa/score_textvqa.py OUT/textvqa_v1_*.jsonl --rule none
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from src.old.vqa_metric import normalize, vqa_accuracy  # noqa: E402

RULES = ["none", "first_sentence", "short_answer"]
VERB = re.compile(r"^.*?\b(?:is|are|was|were|says?|reads?|sells?)\s+", re.IGNORECASE)
LEAD_IN = re.compile(r"^(?:called|named|numbered|labeled|marked|written|associated|located|made|from|for|by|in|on|at|to"
                     r"|with|as|of|a|an|the)\s+", re.IGNORECASE)


def short_answer(text: str) -> str:
    text = text.strip().split("\n")[0].strip()
    if m := re.match(r"(yes|no)\b", text, re.IGNORECASE):
        return m[1]
    if m := re.search(r'["\u201c](.+?)["\u201d]', text):
        return m[1].strip().rstrip(".,")
    text = text[:-1] if text.endswith(".") else text
    answer = VERB.sub("", text, count=1)
    if answer != text:
        while (shorter := LEAD_IN.sub("", answer)) != answer:
            answer = shorter
    return answer.strip()


def apply_rule(text: str, rule: str) -> str:
    text = text.strip()
    if rule == "short_answer":
        return short_answer(text)
    if rule == "first_sentence":
        text = re.split(r"\n|(?<=[^\d])\.\s", text, maxsplit=1)[0].strip()
        text = text[:-1] if text.endswith(".") else text
    return text


def contains_accuracy(prediction: str, gt_answers: list[str]) -> float:
    pred = f" {normalize(prediction)} "
    hits = [f" {normalize(a)} " in pred if normalize(a) else False for a in gt_answers]
    scores = [min(1.0, sum(hits[:i] + hits[i + 1:]) / 3) for i in range(len(hits))]
    return sum(scores) / len(scores)


def score_file(path: Path, rule: str) -> dict:
    rows = [json.loads(l) for l in path.open() if l.strip()]
    preds = [apply_rule(r["prediction"], rule) for r in rows]
    words = [len(p.split()) for p in preds]
    return {
        "file": path.name,
        "n": len(rows),
        "vqa_acc": 100 * statistics.mean(vqa_accuracy(p, r["answers"]) for p, r in zip(preds, rows)),
        "contains_acc": 100 * statistics.mean(contains_accuracy(p, r["answers"]) for p, r in zip(preds, rows)),
        "avg_words": statistics.mean(words),
        "pct_long": 100 * sum(w > 3 for w in words) / len(words),
        "sec": statistics.mean(r["seconds"] for r in rows),
        "prompt_tokens": statistics.mean(r.get("prompt_tokens", 0) for r in rows),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--rule", choices=RULES, default="none")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--examples", type=int, default=0, help="also print N raw -> processed examples per file")
    args = ap.parse_args()

    results = [score_file(Path(f), args.rule) for f in args.files]
    print(f"rule = {args.rule}\n")
    print(f"{'file':<40}{'n':>6}{'VQA acc':>9}{'contains':>10}{'words':>7}{'>3w %':>7}{'s/q':>6}{'tokens':>8}")
    for r in results:
        print(f"{r['file']:<40}{r['n']:>6}{r['vqa_acc']:>9.2f}{r['contains_acc']:>10.2f}"
              f"{r['avg_words']:>7.1f}{r['pct_long']:>7.1f}{r['sec']:>6.2f}{r['prompt_tokens']:>8.0f}")
    if len({r["n"] for r in results}) > 1:
        print("\nWARNING: files have different numbers of questions - finish all runs before comparing.")

    for f in args.files[:] if args.examples else []:
        print(f"\n--- {Path(f).name}")
        for r in [json.loads(l) for l in open(f) if l.strip()][:args.examples]:
            print(f"  Q: {r['prompt'].splitlines()[0]}\n     raw: {r['prediction']!r}\n"
                  f"     -> {apply_rule(r['prediction'], args.rule)!r}   gt: {r['answers'][:3]}")

    if args.out_csv:
        import csv
        with open(args.out_csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(results[0]) + ["rule"])
            w.writeheader()
            for r in results:
                w.writerow({**r, "rule": args.rule})
        print(f"\nSaved {args.out_csv}")


if __name__ == "__main__":
    main()
