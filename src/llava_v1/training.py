"""Two-stage training helpers for LLaVA v1 (NeurIPS 2023, Section 4.2).

Stage 1 (Pre-training for Feature Alignment):
    Freeze both CLIP vision encoder and LLM weights; optimize only linear projector W.
Stage 2 (Fine-tuning End-to-End):
    Keep CLIP vision encoder frozen; optimize both linear projector W and LLM weights phi.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from transformers import AutoTokenizer

from .llava_llama import LlavaConfig, LlavaLlamaForCausalLM
from .vision_encoder import DEFAULT_VISION_TOWER


@dataclass
class LlavaV1ModelArgs:
    """Minimal configuration matching official LLaVA v1 (v1.0.2) training arguments."""

    vision_tower: str = DEFAULT_VISION_TOWER
    mm_vision_select_layer: int = -2
    mm_vision_select_feature: str = "patch"
    pretrain_mm_mlp_adapter: str | None = None
    mm_use_im_start_end: bool = False
    mm_use_im_patch_token: bool = False
    tune_mm_mlp_adapter: bool = False


def configure_stage1_pretraining(model: LlavaLlamaForCausalLM) -> None:
    """LLaVA v1 Stage 1: freeze CLIP & LLM; train only the linear projection matrix W."""
    model.requires_grad_(False)
    for p in model.get_model().mm_projector.parameters():
        p.requires_grad = True
    vision_tower = model.get_vision_tower()
    if vision_tower is not None:
        vision_tower.requires_grad_(False)
        vision_tower.eval()
    model.config.tune_mm_mlp_adapter = True


def configure_stage2_finetuning(model: LlavaLlamaForCausalLM) -> None:
    """LLaVA v1 Stage 2: keep CLIP frozen; train both linear projection W and LLM weights."""
    model.requires_grad_(True)
    vision_tower = model.get_vision_tower()
    if vision_tower is not None:
        vision_tower.requires_grad_(False)
        vision_tower.eval()
    model.config.tune_mm_mlp_adapter = False


def build_llava_v1_from_base(
    llm_model_name: str = "lmsys/vicuna-7b-v1.3",
    model_args: LlavaV1ModelArgs | None = None,
    torch_dtype: torch.dtype = torch.float16,
    device_map: str | dict | None = "auto",
):
    """Initialize a fresh LLaVA v1 model from a pretrained LLaMA/Vicuna LLM and CLIP ViT-L/14."""
    args = model_args or LlavaV1ModelArgs()
    tokenizer = AutoTokenizer.from_pretrained(llm_model_name, use_fast=False)
    cfg = LlavaConfig.from_pretrained(llm_model_name)
    load_kwargs = {"torch_dtype": torch_dtype}
    if device_map is not None:
        load_kwargs["device_map"] = device_map

    model = LlavaLlamaForCausalLM.from_pretrained(llm_model_name, config=cfg, **load_kwargs)
    model.get_model().initialize_vision_modules(args)
    model.initialize_vision_tokenizer(args, tokenizer)

    vision_tower = model.get_vision_tower()
    vision_tower.to(dtype=torch_dtype, device=model.device)
    model.get_model().mm_projector.to(dtype=torch_dtype, device=model.device)

    if args.tune_mm_mlp_adapter:
        configure_stage1_pretraining(model)
    else:
        configure_stage2_finetuning(model)

    return tokenizer, model, vision_tower.image_processor
