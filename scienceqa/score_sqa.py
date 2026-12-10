"""Score ScienceQA answers and print a table in the same layout as Table 7 of the paper.

Differences from the authors' eval_science_qa.py:
  * Only the questions we actually ran are scored. (The authors' script counts every test
    question that is missing from the answers file as wrong, so a subset run would look terrible.)
  * Accuracy per category: subject (NAT/SOC/LAN), context (TXT/IMG/NO), grade (G1-6/G7-12),
    using the same definitions as the official ScienceQA scorer.
  * Optional --authors-file: the authors' published predictions for the same checkpoint,
    scored on exactly the same question ids, so we can compare like with like.

The answer is read from the model's text exactly like the authors do:
"A" / "A. ..." / "... The answer is A." -> option A; anything else counts as wrong.

Usage:
    python scienceqa/score_sqa.py --base-dir DATA \
        --result-file outputs/scienceqa_answers.jsonl \
        --authors-file DATA/test_sqa_llava_lcs_558k_sqa_12e_vicuna_v1_3_13b.json \
        --out-csv outputs/scienceqa_results.csv
"""
import argparse
import csv
import json
import os
import re
import statistics

OPTIONS = ["A", "B", "C", "D", "E"]
CATS = ["NAT", "SOC", "LAN", "TXT", "IMG", "NO", "G1-6", "G7-12", "Avg"]
# Table 7, row "LLaVA" (Liu et al., NeurIPS 2023)
PAPER = {"NAT": 90.36, "SOC": 95.95, "LAN": 88.00, "TXT": 89.49, "IMG": 88.00, "NO": 90.66,
         "G1-6": 90.93, "G7-12": 90.90, "Avg": 90.92}
SUBJECT = {"natural science": "NAT", "social science": "SOC", "language science": "LAN"}


def parse_answer(text: str) -> int:
    """Model text -> option index (0 = A), or -1 if no answer can be found."""
    if text in OPTIONS:
        letter = text
    elif len(text) >= 3 and text[0] in OPTIONS and text[1:3] == ". ":
        letter = text[0]
    else:
        found = re.findall(r"The answer is ([A-Z]).", text)
        letter = found[0] if len(found) == 1 else None
    return OPTIONS.index(letter) if letter in OPTIONS else -1


def categories(p: dict) -> list[str]:
    """Which Table 7 columns a problem belongs to (TXT and IMG can both apply)."""
    cats = [SUBJECT[p["subject"]], "Avg"]
    if p["hint"]:
        cats.append("TXT")
    if p["image"]:
        cats.append("IMG")
    if not p["hint"] and not p["image"]:
        cats.append("NO")
    grade = int(p["grade"].replace("grade", ""))
    cats.append("G1-6" if grade <= 6 else "G7-12")
    return cats


def table(correct: dict[str, bool], problems: dict) -> dict[str, tuple[float, int]]:
    hits = {c: [] for c in CATS}
    for pid, ok in correct.items():
        for c in categories(problems[pid]):
            hits[c].append(ok)
    return {c: (100 * statistics.mean(v) if v else float("nan"), len(v)) for c, v in hits.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", required=True, help="folder with problems.json")
    ap.add_argument("--result-file", required=True, help="jsonl from run_sqa.py")
    ap.add_argument("--authors-file", default=None, help="authors' published prediction json (optional)")
    ap.add_argument("--out-csv", default=None)
    ap.add_argument("--expect", choices=["all", "images"] + CATS[:-1], default=None,
                    help="check that every test question (or every one in this category; images = IMG) is answered")
    args = ap.parse_args()

    problems = json.load(open(os.path.join(args.base_dir, "problems.json")))
    test_ids = json.load(open(os.path.join(args.base_dir, "pid_splits.json")))["test"]
    preds, precisions = {}, set()
    for line in open(args.result_file):
        if line.strip():
            r = json.loads(line)
            preds[r["question_id"]] = r["text"]
            precisions.add(r.get("precision", "4bit"))
    ours_name = f"Ours ({'/'.join(sorted(precisions))}, greedy)"
    if len(precisions) > 1:
        print(f"WARNING: answers mix precisions {sorted(precisions)} - don't mix runs.\n")

    if args.expect:
        column = {"all": "Avg", "images": "IMG"}.get(args.expect, args.expect)
        expected = {pid for pid in test_ids if column in categories(problems[pid])}
        missing = expected - preds.keys()
        if missing:
            print(f"WARNING: {len(missing)} of {len(expected)} expected questions are MISSING "
                  f"(a chunk file is missing or unfinished). Example ids: {sorted(missing)[:5]}\n")
        else:
            print(f"Complete: all {len(expected)} expected questions answered.\n")

    ours = {pid: parse_answer(t) == problems[pid]["answer"] for pid, t in preds.items()}
    n_failed = sum(parse_answer(t) == -1 for t in preds.values())
    rows = {ours_name: table(ours, problems)}

    if args.authors_file:
        authors = json.load(open(args.authors_file))["results"]  # {pid: predicted option index}
        same_ids = {pid: authors.get(pid, -1) == problems[pid]["answer"] for pid in preds}
        rows["Authors' predictions, same ids"] = table(same_ids, problems)

    print(f"Scored {len(preds)} questions ({n_failed} with no parseable answer, counted wrong)\n")
    header = f"{'':<32}" + "".join(f"{c:>8}" for c in CATS)
    print(header)
    print(f"{'n (our questions)':<32}" + "".join(f"{rows[ours_name][c][1]:>8}" for c in CATS))
    # A column may be compared with the paper only when every test question in it was answered
    full = {c: sum(c in categories(problems[pid]) for pid in test_ids) for c in CATS}
    complete = {c: rows[ours_name][c][1] == full[c] for c in CATS}
    print(f"{'n (full test set)':<32}" + "".join(f"{full[c]:>8}" for c in CATS))
    print(f"{'comparable with the paper?':<32}" + "".join(f"{'yes' if complete[c] else 'no':>8}" for c in CATS))
    for name, t in rows.items():
        print(f"{name:<32}" + "".join(f"{t[c][0]:>8.2f}" for c in CATS))
    print(f"{'Paper Table 7 (full test set)':<32}" + "".join(f"{PAPER[c]:>8.2f}" for c in CATS))

    secs = [json.loads(l).get("seconds") for l in open(args.result_file) if l.strip()]
    secs = [s for s in secs if s is not None]
    if secs:
        print(f"\nAverage {statistics.mean(secs):.1f} s/question")

    if args.out_csv:
        with open(args.out_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["row"] + CATS)
            w.writerow(["n"] + [rows[ours_name][c][1] for c in CATS])
            w.writerow(["n full test set"] + [full[c] for c in CATS])
            w.writerow(["comparable with the paper"] + ["yes" if complete[c] else "no" for c in CATS])
            for name, t in rows.items():
                w.writerow([name] + [round(t[c][0], 2) for c in CATS])
            w.writerow(["Paper Table 7 (full test set)"] + [PAPER[c] for c in CATS])
        print(f"Saved {args.out_csv}")


if __name__ == "__main__":
    main()
