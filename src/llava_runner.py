"""Load LLaVA-1.5-7B in 4-bit and answer one (image, prompt) pair.

Model: llava-hf/llava-1.5-7b-hf (Liu et al., "Improved Baselines with Visual
Instruction Tuning", CVPR 2024) — the HF-transformers port of the authors' follow-up
to the NeurIPS 2023 paper. Same design: CLIP ViT-L/14 encoder -> projector -> Vicuna LLM.
Differences from the paper's v1 model (MLP projector, 336px input, Vicuna-1.5,
more training data) must be listed in the report.

Fits a 16 GB T4 with 4-bit NF4 quantisation (~5 GB VRAM).

TODO (L3-repro): explain every step below in the "Code understanding" section:
processor (image resize/normalise + chat template), the <image> token expansion
into 576 patch embeddings, greedy decoding, and why quantisation may change scores.
"""
import torch
from PIL import Image
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaForConditionalGeneration

MODEL_ID = "llava-hf/llava-1.5-7b-hf"


class LlavaRunner:
    def __init__(self, model_id: str = MODEL_ID, load_in_4bit: bool = True):
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
        ) if load_in_4bit else None
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            model_id, quantization_config=quant, torch_dtype=torch.float16, device_map="auto",
        )
        self.model.eval()

    @torch.inference_mode()
    def answer(self, image: Image.Image, prompt: str, max_new_tokens: int = 16) -> str:
        conversation = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True)
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.model.device, torch.float16)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(new_tokens, skip_special_tokens=True).strip()
