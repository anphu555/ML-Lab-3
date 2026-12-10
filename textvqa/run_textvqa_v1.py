"""Run LLaVA v1 (the paper's architecture) on TextVQA with one of the prompts in textvqa/prompts.py.

Model: liuhaotian/llava-v1-0719-336px-lora-merge-vicuna-13b-v1.3, the authors' general-purpose
LLaVA v1 checkpoint (linear projector, CLIP ViT-L/14-336px, Vicuna-13B v1.3, LoRA already
merged). Loaded with the authors' own code (haotian-liu/LLaVA), exactly like
scienceqa/run_sqa.py: same conversation template (llava_v1), same <image> handling.

Differences from the paper's model to state in the report: 336px vision encoder (paper 224px),
Vicuna v1.3 (paper v0), LoRA fine-tuning (paper full fine-tuning).

The RAW generated text is stored. Post-processing (if v1 answers in full sentences) is
decided on the TRAIN smoke test and applied by score_textvqa.py, without rerunning the GPU.

--condition baseline (the default) is the reproduction's "new dataset" evaluation: the question +
"Answer the question using a single word or phrase.". The other conditions add OCR text.
The image goes in at <image>.

Resumable. Example:
  python textvqa/run_textvqa_v1.py --questions DIR/questions.jsonl --image-dir DIR/images \
      --answers-file OUT/textvqa_v1_baseline.jsonl
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from textvqa.prompts import CONDITIONS, NEEDS_OCR_FILE, build_prompt  # noqa: E402

MODEL = "liuhaotian/llava-v1-0719-336px-lora-merge-vicuna-13b-v1.3"


def main(args) -> None:
    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import process_images, tokenizer_image_token

    from scienceqa.run_sqa import get_chunk, load_on_gpu

    questions = [json.loads(l) for l in open(args.questions) if l.strip()]
    if args.limit:
        questions = questions[:args.limit]
    questions = get_chunk(questions, args.num_chunks, args.chunk_idx)

    os.makedirs(os.path.dirname(os.path.abspath(args.answers_file)), exist_ok=True)
    ocr = {}
    if args.condition in NEEDS_OCR_FILE:
        if not args.ocr_file:
            raise SystemExit(f"--condition {args.condition} needs --ocr-file (made by textvqa/ocr_precompute.py)")
        ocr = {r["image_id"]: r for r in map(json.loads, open(args.ocr_file))}
        missing = {q["image_id"] for q in questions} - ocr.keys()
        if missing:
            raise SystemExit(f"{args.ocr_file}: no OCR for {len(missing)} images, e.g. {sorted(missing)[:3]}")
    prompts = {q["question_id"]: build_prompt(args.condition, q, ocr.get(q["image_id"])) for q in questions}

    done = set()
    if os.path.exists(args.answers_file):
        for r in (json.loads(l) for l in open(args.answers_file) if l.strip()):
            if prompts.get(r["question_id"], r["prompt"]) != r["prompt"]:
                raise SystemExit(f"{args.answers_file} was made with a different prompt: use a new --answers-file")
            done.add(r["question_id"])
    todo = [q for q in questions if q["question_id"] not in done]
    print(f"textvqa {args.condition} chunk {args.chunk_idx}/{args.num_chunks}: {len(questions)} questions, {len(done)} already done, {len(todo)} to go",
          flush=True)
    if not todo:
        return

    tokenizer, model, image_processor, name = load_on_gpu(args.model_path, args.precision)
    print(f"vision tower {model.config.mm_vision_tower}", flush=True)

    with open(args.answers_file, "a") as f:
        for i, q in enumerate(todo, 1):
            prompt = prompts[q["question_id"]]
            image = Image.open(os.path.join(args.image_dir, f"{q['image_id']}.jpg")).convert("RGB")
            images = process_images([image], image_processor, model.config)[0].unsqueeze(0).half().cuda()

            conv = conv_templates[args.conv_mode].copy()
            conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + prompt)
            conv.append_message(conv.roles[1], None)
            input_ids = tokenizer_image_token(
                conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).cuda()

            t0 = time.time()
            with torch.inference_mode():
                out = model.generate(input_ids, images=images, image_sizes=[image.size],
                                     do_sample=False, max_new_tokens=args.max_new_tokens, use_cache=True)
            text = tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()
            sec = round(time.time() - t0, 3)

            f.write(json.dumps({
                "question_id": q["question_id"], "image_id": q["image_id"], "condition": args.condition,
                "prompt": prompt, "prediction": text, "answers": q["answers"],
                "model_id": name, "precision": args.precision, "seconds": sec,
                "prompt_tokens": int(input_ids.shape[1]),
            }, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0 or i == len(todo):
                print(f"[textvqa] {i}/{len(todo)}  last {sec}s  -> {text[:60]!r}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--image-dir", required=True)
    ap.add_argument("--answers-file", required=True)
    ap.add_argument("--condition", choices=CONDITIONS, default="baseline")
    ap.add_argument("--ocr-file", default=None, help="OCR words, for " + " and ".join(NEEDS_OCR_FILE))
    ap.add_argument("--model-path", default=MODEL)
    ap.add_argument("--conv-mode", default="llava_v1")
    ap.add_argument("--max-new-tokens", type=int, default=64,
                    help="room for a full-sentence answer; the raw text is kept and post-processed later")
    ap.add_argument("--precision", choices=["4bit", "fp16"], default="fp16")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    ap.add_argument("--num-chunks", type=int, default=1, help="split the questions into N parts")
    ap.add_argument("--chunk-idx", type=int, default=0, help="which part to run: 0 .. N-1")
    main(ap.parse_args())
