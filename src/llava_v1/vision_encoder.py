"""Frozen CLIP visual encoder for LLaVA v1 (NeurIPS 2023).

Adapted from official haotian-liu/LLaVA (tag v1.0.2,
llava/model/multimodal_encoder/clip_encoder.py).

LLaVA v1 uses CLIP ViT-L/14 (224x224 -> 16x16 = 256 grid patches) and extracts
hidden states from the penultimate transformer layer (select_layer=-2) without
the [CLS] token (select_feature='patch').
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import CLIPImageProcessor, CLIPVisionConfig, CLIPVisionModel

DEFAULT_VISION_TOWER = "openai/clip-vit-large-patch14"


class CLIPVisionTower(nn.Module):
    """Wrapper around a frozen Hugging Face CLIPVisionModel."""

    def __init__(self, vision_tower: str, args, delay_load: bool = False) -> None:
        super().__init__()
        self.is_loaded = False
        self.vision_tower_name = vision_tower
        self.select_layer: int = getattr(args, "mm_vision_select_layer", -2)
        self.select_feature: str = getattr(args, "mm_vision_select_feature", "patch")

        if not delay_load:
            self.load_model()
        else:
            self.cfg_only = CLIPVisionConfig.from_pretrained(self.vision_tower_name)

    def load_model(self, device_map=None) -> None:
        if self.is_loaded:
            return
        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        load_kwargs = {"device_map": device_map} if device_map is not None else {}
        self.vision_tower = CLIPVisionModel.from_pretrained(
            self.vision_tower_name, **load_kwargs
        )
        self.vision_tower.requires_grad_(False)
        self.vision_tower.eval()
        self.is_loaded = True

    def train(self, mode: bool = True) -> CLIPVisionTower:
        """Keep the frozen CLIP encoder in eval mode even when the parent model calls .train()."""
        super().train(mode)
        if self.is_loaded:
            self.vision_tower.eval()
        return self

    def feature_select(self, image_forward_outs) -> torch.Tensor:
        image_features = image_forward_outs.hidden_states[self.select_layer]
        if self.select_feature == "patch":
            image_features = image_features[:, 1:]
        elif self.select_feature == "cls_patch":
            pass
        else:
            raise ValueError(f"Unexpected select feature: {self.select_feature}")
        return image_features

    @torch.no_grad()
    def forward(self, images: torch.Tensor | list[torch.Tensor]) -> torch.Tensor | list[torch.Tensor]:
        if isinstance(images, list):
            image_features = []
            for image in images:
                image_forward_out = self.vision_tower(
                    image.to(device=self.device, dtype=self.dtype).unsqueeze(0),
                    output_hidden_states=True,
                )
                image_feature = self.feature_select(image_forward_out).to(image.dtype)
                image_features.append(image_feature)
            return image_features

        image_forward_outs = self.vision_tower(
            images.to(device=self.device, dtype=self.dtype),
            output_hidden_states=True,
        )
        return self.feature_select(image_forward_outs).to(images.dtype)

    @property
    def dummy_feature(self) -> torch.Tensor:
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self) -> torch.dtype:
        return self.vision_tower.dtype

    @property
    def device(self) -> torch.device:
        return self.vision_tower.device

    @property
    def config(self) -> CLIPVisionConfig:
        return self.vision_tower.config if self.is_loaded else self.cfg_only

    @property
    def hidden_size(self) -> int:
        return self.config.hidden_size

    @property
    def num_patches(self) -> int:
        return (self.config.image_size // self.config.patch_size) ** 2


def build_vision_tower(vision_tower_cfg, **kwargs) -> CLIPVisionTower:
    vision_tower = getattr(
        vision_tower_cfg,
        "mm_vision_tower",
        getattr(vision_tower_cfg, "vision_tower", DEFAULT_VISION_TOWER),
    )
    return CLIPVisionTower(vision_tower, args=vision_tower_cfg, **kwargs)
