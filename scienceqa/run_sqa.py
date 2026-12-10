"""Run the authors' ScienceQA checkpoint on a set of ScienceQA questions.

This is the authors' llava/eval/model_vqa_science.py (haotian-liu/LLaVA) with these changes
(list them in the report):

  1. Precision option: --precision 4bit (NF4, for 16 GB GPUs such as the T4, where the 13B
     model does not fit in fp16) or --precision fp16 (needs ~27 GB, e.g. an A100; this is
     the paper's precision). 4-bit may change scores slightly.
  2. Greedy decoding (temperature 0). The authors' script defaults to temperature 0.2
     (random sampling); greedy makes our run repeatable.
  3. Resume: question ids already in the answers file are skipped, so a Kaggle session that
     times out can be restarted with the same command. (The original overwrites the file.)
  4. Prints seconds per question so we can report the runtime.
  5. A compatibility fix (load_on_gpu) because the newer `accelerate` on Kaggle and Colab
     clashes with the repo's transformers 4.37.2 when loading 4-bit models.

The prompt, conversation template and output format are unchanged, so the authors'
eval_science_qa.py and our score_sqa.py can read the answers file.

Must be run with the authors' repo installed (`pip install -e LLaVA --no-deps`), e.g.:
    CUDA_VISIBLE_DEVICES=0 python scienceqa/run_sqa.py \
        --question-file DATA/sqa_subset.json --image-folder DATA/images/test \
        --answers-file outputs/scienceqa_chunk0.jsonl --num-chunks 2 --chunk-idx 0
"""
import argparse
import json
import math
import os
import time

os.environ.setdefault("USE_TF", "0")  # don't let transformers load Kaggle's TensorFlow (noisy, unused)

import torch
from PIL import Image

from llava.constants import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import get_model_name_from_path, process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init

MODEL = "liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3"


def allow_noop_to_on_4bit_models() -> None:
    """Version-mismatch fix (Kaggle 2026: transformers 4.37.2 + accelerate 1.x).

    With the whole model on one GPU, new accelerate finishes loading by calling
    model.to(device). transformers 4.37 refuses .to() on bitsandbytes 4-bit models
    ("`.to` is not supported for `4-bit` or `8-bit` bitsandbytes models"). Loading with
    device_map has already put every weight on that GPU, so we skip the call for bitsandbytes
    models only. Skipping it leaves the buffers behind: load_on_gpu() moves those.
    """
    from transformers import PreTrainedModel
    original_to = PreTrainedModel.to

    def to(self, *args, **kwargs):
        if getattr(self, "quantization_method", None) == "bitsandbytes":
            return self
        return original_to(self, *args, **kwargs)

    PreTrainedModel.to = to


def move_buffers(model) -> None:
    """Put every buffer on the device of the weights.

    Non-persistent buffers (Llama's rotary position tables) are not in the checkpoint, so
    device_map does not place them; they stay on the CPU and the first forward pass fails.
    """
    for module in model.modules():
        for name, buf in module._buffers.items():
            if buf is not None:
                module._buffers[name] = buf.to(model.device)


def load_on_gpu(model_path: str, precision: str):
    """Load a LLaVA checkpoint completely on the GPU: (tokenizer, model, image_processor, name)."""
    disable_torch_init()
    allow_noop_to_on_4bit_models()
    name = get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path, None, name, load_4bit=(precision == "4bit"))  # change 1
    move_buffers(model)
    devices = sorted({str(t.device) for t in [*model.parameters(), *model.buffers()]})
    print(f"model loaded ({precision}): parameters on {devices}, "
          f"GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GB", flush=True)
    if any(not d.startswith("cuda") for d in devices):
        raise SystemExit("Part of the model is not on the GPU - stop and ask before continuing.")
    return tokenizer, model, image_processor, name


def get_chunk(lst, n, k):
    size = math.ceil(len(lst) / n)
    return lst[k * size:(k + 1) * size]


def main(args) -> None:
    questions = get_chunk(json.load(open(args.question_file)), args.num_chunks, args.chunk_idx)
    os.makedirs(os.path.dirname(os.path.abspath(args.answers_file)), exist_ok=True)
    done = set()
    if os.path.exists(args.answers_file):
        done = {json.loads(l)["question_id"] for l in open(args.answers_file) if l.strip()}
    todo = [q for q in questions if q["id"] not in done]
    print(f"chunk {args.chunk_idx}/{args.num_chunks}: {len(questions)} questions, "
          f"{len(done)} already done, {len(todo)} to go", flush=True)
    if not todo:
        return

    tokenizer, model, image_processor, name = load_on_gpu(args.model_path, args.precision)

    with open(args.answers_file, "a") as f:
        for i, line in enumerate(todo, 1):
            qs = line["conversations"][0]["value"].replace("<image>", "").strip()
            cur_prompt = qs
            if "image" in line:
                image = Image.open(os.path.join(args.image_folder, line["image"])).convert("RGB")
                images = process_images([image], image_processor, model.config)[0].unsqueeze(0).half().cuda()
                image_sizes = [image.size]
                if getattr(model.config, "mm_use_im_start_end", False):
                    qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + "\n" + qs
                else:
                    qs = DEFAULT_IMAGE_TOKEN + "\n" + qs
                cur_prompt = "<image>\n" + cur_prompt
            else:
                images, image_sizes = None, None

            conv = conv_templates[args.conv_mode].copy()
            conv.append_message(conv.roles[0], qs)
            conv.append_message(conv.roles[1], None)
            input_ids = tokenizer_image_token(
                conv.get_prompt(), tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).cuda()

            t0 = time.time()
            with torch.inference_mode():
                out = model.generate(
                    input_ids, images=images, image_sizes=image_sizes,
                    do_sample=False,  # change 2: greedy
                    max_new_tokens=args.max_new_tokens, use_cache=True)
            text = tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()
            sec = round(time.time() - t0, 2)

            f.write(json.dumps({"question_id": line["id"], "prompt": cur_prompt, "text": text,
                                "model_id": name, "precision": args.precision, "seconds": sec}) + "\n")
            f.flush()  # change 3: every answer is saved immediately -> resumable
            if i % 10 == 0 or i == len(todo):
                print(f"[chunk {args.chunk_idx}] {i}/{len(todo)}  last {sec}s", flush=True)  # change 4


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=MODEL)
    ap.add_argument("--question-file", required=True)
    ap.add_argument("--image-folder", required=True)
    ap.add_argument("--answers-file", required=True)
    ap.add_argument("--conv-mode", default="llava_v1")
    ap.add_argument("--num-chunks", type=int, default=1)
    ap.add_argument("--chunk-idx", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)  # same as the authors
    ap.add_argument("--precision", choices=["4bit", "fp16"], default="4bit",
                    help="4bit for 16 GB GPUs (T4); fp16 (paper's precision) needs ~27 GB, e.g. A100")
    main(ap.parse_args())
