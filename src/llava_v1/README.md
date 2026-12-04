# `llava_v1`

Core LLaVA v1 (Liu et al., NeurIPS 2023) extracted from `haotian-liu/LLaVA` (`v1.0.2`), stripped of v1.5/NeXT additions (`mlp2x_gelu`, `anyres`, `S2`) and non-LLaMA backbones.

Architecture: frozen `CLIP ViT-L/14` (224px, penultimate layer `-2`, patch tokens) → single linear projector `W` → `LLaMA/Vicuna` causal LM, with visual tokens spliced at `<image>` (`-200`).

## Files

- `constants.py` — token IDs (`IGNORE_INDEX = -100`, `IMAGE_TOKEN_INDEX = -200`) and special image tags.
- `vision_encoder.py` — frozen `CLIPVisionTower` wrapper.
- `llava_arch.py` — multimodal mixins (`LlavaMetaModel`, `LlavaMetaForCausalLM`): linear projector `W`, `<image>` splicing, label masking, and batch padding.
- `llava_llama.py` — `LlavaLlamaForCausalLM` (`model_type = "llava"`), binding the mixins to Hugging Face's `LlamaForCausalLM` (Vicuna uses the LLaMA architecture).
- `conversation.py` — v1 prompt templates (`plain`, `llava_v0`, `llava_v1`).
- `mm_utils.py` — `process_images`, `tokenizer_image_token`, and stopping criteria.
- `builder.py` — `load_pretrained_model` for official v1 checkpoints (FP16 / 8-bit / 4-bit).
- `training.py` — Stage 1 (projector-only) and Stage 2 (projector + LLM) freezing helpers.

## Quick usage

```python
from PIL import Image
from src.llava_v1 import conv_templates, load_pretrained_model, process_images, tokenizer_image_token

tok, model, img_proc, _ = load_pretrained_model(
    "liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3", load_4bit=True
)
conv = conv_templates["llava_v1"].copy()
conv.append_message(conv.roles[0], "<image>\nDescribe this image.")
conv.append_message(conv.roles[1], None)

input_ids = tokenizer_image_token(conv.get_prompt(), tok, return_tensors="pt").unsqueeze(0).to(model.device)
images = process_images([Image.open("example.jpg").convert("RGB")], img_proc).to(model.device, dtype=model.dtype)
out = model.generate(inputs=input_ids, images=images, max_new_tokens=64, do_sample=False)
print(tok.decode(out[0], skip_special_tokens=True))
```

Tests: `python -m unittest discover -s tests -v`.
