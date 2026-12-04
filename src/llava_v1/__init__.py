"""Core LLaVA v1 (NeurIPS 2023) implementation extracted from official haotian-liu/LLaVA (v1.0.2)."""
from __future__ import annotations

from importlib import import_module

from .constants import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_PATCH_TOKEN,
    DEFAULT_IMAGE_TOKEN,
    IGNORE_INDEX,
    IMAGE_TOKEN_INDEX,
)
from .conversation import Conversation, SeparatorStyle, conv_templates, default_conversation

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "load_pretrained_model": (".builder", "load_pretrained_model"),
    "LlavaMetaForCausalLM": (".llava_arch", "LlavaMetaForCausalLM"),
    "LlavaMetaModel": (".llava_arch", "LlavaMetaModel"),
    "LlavaConfig": (".llava_llama", "LlavaConfig"),
    "LlavaLlamaForCausalLM": (".llava_llama", "LlavaLlamaForCausalLM"),
    "LlavaLlamaModel": (".llava_llama", "LlavaLlamaModel"),
    "KeywordsStoppingCriteria": (".mm_utils", "KeywordsStoppingCriteria"),
    "get_model_name_from_path": (".mm_utils", "get_model_name_from_path"),
    "load_image_from_base64": (".mm_utils", "load_image_from_base64"),
    "process_images": (".mm_utils", "process_images"),
    "tokenizer_image_token": (".mm_utils", "tokenizer_image_token"),
    "LlavaV1ModelArgs": (".training", "LlavaV1ModelArgs"),
    "build_llava_v1_from_base": (".training", "build_llava_v1_from_base"),
    "configure_stage1_pretraining": (".training", "configure_stage1_pretraining"),
    "configure_stage2_finetuning": (".training", "configure_stage2_finetuning"),
    "CLIPVisionTower": (".vision_encoder", "CLIPVisionTower"),
    "DEFAULT_VISION_TOWER": (".vision_encoder", "DEFAULT_VISION_TOWER"),
    "build_vision_tower": (".vision_encoder", "build_vision_tower"),
}

__all__ = [
    "DEFAULT_IMAGE_PATCH_TOKEN",
    "DEFAULT_IMAGE_TOKEN",
    "DEFAULT_IM_END_TOKEN",
    "DEFAULT_IM_START_TOKEN",
    "IGNORE_INDEX",
    "IMAGE_TOKEN_INDEX",
    "Conversation",
    "SeparatorStyle",
    "conv_templates",
    "default_conversation",
    *_LAZY_EXPORTS.keys(),
]


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        module = import_module(mod_name, __name__)
        value = getattr(module, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
