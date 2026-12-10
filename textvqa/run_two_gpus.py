"""Run run_textvqa_v1.py on Kaggle's two T4 GPUs: one process and one chunk per GPU.

GPU 1 starts after GPU 0 has loaded its model, because two 13B models loading together can
exhaust Kaggle's CPU RAM. Stops with an error if either process fails. Resumable: rerun it.

With several people, everyone uses the same --people and a different --me (0, 1, ...).

  python textvqa/run_two_gpus.py --questions Q.jsonl --image-dir IMAGES --out-dir OUT --name val
Output: OUT/<name>_chunk<i>of<n>.jsonl and OUT/<name>_chunk<i>of<n>.log
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

RUNNER = Path(__file__).with_name("run_textvqa_v1.py")
GPUS = 2


def last_line(path: Path) -> str:
    lines = path.read_text(errors="replace").splitlines()
    return lines[-1] if lines else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True, help="prefix of the output files")
    ap.add_argument("--condition", default="baseline", help="a prompt of textvqa/prompts.py")
    ap.add_argument("--ocr-file", default=None)
    ap.add_argument("--people", type=int, default=1, help="how many people share the run")
    ap.add_argument("--me", type=int, default=0, help="your number: 0 .. people-1")
    ap.add_argument("--poll", type=float, default=10, help="seconds between checks")
    ap.add_argument("--report", type=float, default=300, help="seconds between progress lines")
    args = ap.parse_args()
    if not 0 <= args.me < args.people:
        raise SystemExit(f"--me must be between 0 and {args.people - 1}")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chunks = GPUS * args.people
    procs: dict[int, subprocess.Popen] = {}
    logs: dict[int, Path] = {}

    def start(gpu: int) -> None:
        idx = GPUS * args.me + gpu
        base = out / f"{args.name}_chunk{idx}of{chunks}"
        logs[gpu] = base.with_suffix(".log")
        cmd = [sys.executable, "-u", str(RUNNER), "--precision", "4bit",
               "--questions", args.questions, "--image-dir", args.image_dir,
               "--answers-file", str(base.with_suffix(".jsonl")),
               "--num-chunks", str(chunks), "--chunk-idx", str(idx),
               "--condition", args.condition]
        if args.ocr_file:
            cmd += ["--ocr-file", args.ocr_file]
        with logs[gpu].open("w") as log:
            procs[gpu] = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                          env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
        print(f"GPU {gpu}: chunk {idx} of {chunks}", flush=True)

    try:
        start(0)
        next_report = time.time() + args.report
        while True:
            if 1 not in procs and (procs[0].poll() is not None or
                                   "model loaded" in logs[0].read_text(errors="replace")):
                if not procs[0].poll():  # still running, or chunk already complete
                    start(1)
            for gpu, p in procs.items():
                if p.poll():
                    raise SystemExit(f"GPU {gpu} FAILED (exit {p.returncode}). End of its log:\n"
                                     + "\n".join(logs[gpu].read_text(errors="replace").splitlines()[-30:]))
            if len(procs) == GPUS and all(p.poll() == 0 for p in procs.values()):
                break
            if time.time() >= next_report:
                for gpu in procs:
                    print(f"GPU {gpu}: {last_line(logs[gpu])}", flush=True)
                next_report = time.time() + args.report
            time.sleep(args.poll)
    finally:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
    print("Both GPUs finished.", flush=True)


if __name__ == "__main__":
    main()
