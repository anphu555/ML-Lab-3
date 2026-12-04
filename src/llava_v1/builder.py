"""Model loader for official LLaVA v1 checkpoints (NeurIPS 2023).

Adapted from official haotian-liu/LLaVA (tag v1.0.2, llava/model/builder.py),
supporting:
  1. Full fine-tuned LLaVA v1 checkpoints (e.g. liuhaotian/llava-lcs558k-scienceqa-vicuna-13b-v1.3)
  2. Base LLaMA/Vicuna + Stage-1 projector weights (`mm_projector.bin`)
  3. Base LLaMA/Vicuna + LoRA LLaVA v1 checkpoints (`non_lora_trainables.bin` + PEFT adapter)

Supports FP16, 8-bit, and 4-bit NF4 quantization (for 16 GB Kaggle/Colab T4 GPUs).
"""
from __future__ import annotations

import os
import warnings

import torch
from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig

from .constants import DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IMAGE_PATCH_TOKEN
from .llava_llama import LlavaConfig, LlavaLlamaForCausalLM


def _load_checkpoint_file(model_path: str, filename: str) -> dict:
    local_path = os.path.join(model_path, filename)
    if os.path.exists(local_path):
        return torch.load(local_path, map_location="cpu")
    from huggingface_hub import hf_hub_download

    cache_file = hf_hub_download(repo_id=model_path, filename=filename)
    return torch.load(cache_file, map_location="cpu")


def load_pretrained_model(
    model_path: str,
    model_base: str | None = None,
    model_name: str | None = None,
    load_8bit: bool = False,
    load_4bit: bool = False,
    device_map: str | dict = "auto",
    device: str = "cuda",
):
    """Load an official LLaVA v1 (LLaMA/Vicuna) model, tokenizer, and CLIP image processor."""
    if model_name is None:
        model_name = model_path.rstrip("/").split("/")[-1]

    kwargs: dict = {"device_map": device_map}
    if device != "cuda":
        kwargs["device_map"] = {"": device}

    if load_8bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif load_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
    else:
        kwargs["torch_dtype"] = torch.float16

    is_lora = "lora" in model_name.lower()
    if is_lora and model_base is None:
        warnings.warn(
            "`lora` appears in model_name but `model_base` was not provided. "
            "Pass `model_base` when loading unmerged LLaVA v1 LoRA weights."
        )

    if is_lora and model_base is not None:
        lora_cfg = LlavaConfig.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
        model = LlavaLlamaForCausalLM.from_pretrained(
            model_base, low_cpu_mem_usage=True, config=lora_cfg, **kwargs
        )
        non_lora_trainables = _load_checkpoint_file(model_path, "non_lora_trainables.bin")
        non_lora_trainables = {
            (k[11:] if k.startswith("base_model.") else k): v
            for k, v in non_lora_trainables.items()
        }
        if any(k.startswith("model.model.") for k in non_lora_trainables):
            non_lora_trainables = {
                (k[6:] if k.startswith("model.") else k): v
                for k, v in non_lora_trainables.items()
            }
        model.load_state_dict(non_lora_trainables, strict=False)

        from peft import PeftModel

        model = PeftModel.from_pretrained(model, model_path)
        model = model.merge_and_unload()
    elif model_base is not None:
        # Stage-1 projector-only checkpoint on top of a base LLM
        tokenizer = AutoTokenizer.from_pretrained(model_base, use_fast=False)
        cfg_pretrained = AutoConfig.from_pretrained(model_path)
        model = LlavaLlamaForCausalLM.from_pretrained(
            model_base, low_cpu_mem_usage=True, config=cfg_pretrained, **kwargs
        )
        mm_projector_weights = _load_checkpoint_file(model_path, "mm_projector.bin")
        mm_projector_weights = {k: v.to(torch.float16) for k, v in mm_projector_weights.items()}
        model.load_state_dict(mm_projector_weights, strict=False)
    else:
        # Full fine-tuned LLaVA v1 checkpoint
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
        model = LlavaLlamaForCausalLM.from_pretrained(
            model_path, low_cpu_mem_usage=True, **kwargs
        )

    # Register optional v1 special vision tokens if present in the checkpoint config
    mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
    mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
    if mm_use_im_patch_token:
        tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
    if mm_use_im_start_end:
        tokenizer.add_tokens([DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True)
    model.resize_token_embeddings(len(tokenizer))

    vision_tower = model.get_vision_tower()
    if not vision_tower.is_loaded:
        vision_tower.load_model(device_map=device_map if device == "cuda" else None)
    if device_map != "auto":
        vision_tower.to(device=device, dtype=torch.float16)
    image_processor = vision_tower.image_processor

    context_len = getattr(model.config, "max_sequence_length", 2048)
    return tokenizer, model, image_processor, context_len
