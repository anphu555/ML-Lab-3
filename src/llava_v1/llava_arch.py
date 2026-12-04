"""Core LLaVA v1 multimodal mixins (NeurIPS 2023).

Adapted from official haotian-liu/LLaVA (tag v1.0.2, llava/model/llava_arch.py),
strictly preserving the LLaVA v1 architecture:
  - Frozen CLIP ViT vision tower (Z_v = g(X_v))
  - Single linear projection matrix W: nn.Linear(mm_hidden_size, hidden_size) (H_v = W * Z_v)
  - Splicing projected visual tokens into text embeddings at every IMAGE_TOKEN_INDEX (-200)
  - Optional <im_start>/<im_end> boundary tokens used by certain v1 checkpoints
  - Masking visual positions with IGNORE_INDEX (-100) for autoregressive LM loss

No LLaVA-1.5 (mlp2x_gelu, pad) or LLaVA-NeXT (anyres, unpad, image_newline, S2) extensions
are included. Variable-length batch padding and position_ids handling are cleaned up so
inference (labels=None) and modern transformers versions work without errors.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from .constants import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_PATCH_TOKEN,
    IGNORE_INDEX,
    IMAGE_TOKEN_INDEX,
)
from .vision_encoder import build_vision_tower


class LlavaMetaModel:
    """Mixin that attaches the frozen CLIP vision tower and v1 linear projector to an LLM."""

    def __init__(self, config) -> None:
        super().__init__(config)
        if hasattr(config, "mm_vision_tower"):
            self.vision_tower = build_vision_tower(config, delay_load=True)
            # LLaVA v1 uses a single linear projection matrix W (no 2-layer MLP).
            self.mm_projector = nn.Linear(config.mm_hidden_size, config.hidden_size)

    def get_vision_tower(self):
        vision_tower = getattr(self, "vision_tower", None)
        if isinstance(vision_tower, list):
            vision_tower = vision_tower[0]
        return vision_tower

    def initialize_vision_modules(self, model_args, fsdp=None) -> None:
        """Attach/load CLIP vision tower, initialize linear W, and optionally load Stage-1 weights."""
        vision_tower_name = model_args.vision_tower
        mm_vision_select_layer = getattr(model_args, "mm_vision_select_layer", -2)
        mm_vision_select_feature = getattr(model_args, "mm_vision_select_feature", "patch")
        pretrain_mm_mlp_adapter = getattr(model_args, "pretrain_mm_mlp_adapter", None)

        self.config.mm_vision_tower = vision_tower_name
        vision_tower = build_vision_tower(model_args)

        if fsdp is not None and len(fsdp) > 0:
            self.vision_tower = [vision_tower]
        else:
            self.vision_tower = vision_tower

        self.config.use_mm_proj = True
        self.config.mm_hidden_size = vision_tower.hidden_size
        self.config.mm_vision_select_layer = mm_vision_select_layer
        self.config.mm_vision_select_feature = mm_vision_select_feature

        if not hasattr(self, "mm_projector"):
            self.mm_projector = nn.Linear(self.config.mm_hidden_size, self.config.hidden_size)

        if pretrain_mm_mlp_adapter is not None:
            mm_projector_weights = torch.load(pretrain_mm_mlp_adapter, map_location="cpu")

            def get_w(weights: dict, keyword: str) -> dict:
                return {k.split(keyword + ".")[1]: v for k, v in weights.items() if keyword in k}

            self.mm_projector.load_state_dict(get_w(mm_projector_weights, "mm_projector"))


class LlavaMetaForCausalLM(ABC):
    """Mixin providing image encoding, multimodal sequence fusion, and v1 tokenizer setup."""

    @abstractmethod
    def get_model(self):
        pass

    def get_vision_tower(self):
        return self.get_model().get_vision_tower()

    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Compute H_v = W * g(X_v) using the frozen CLIP encoder and linear projector."""
        image_features = self.get_model().get_vision_tower()(images)
        projector = self.get_model().mm_projector
        image_features = image_features.to(dtype=projector.weight.dtype, device=projector.weight.device)
        return projector(image_features)

    def prepare_inputs_labels_for_multimodal(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor | None,
        attention_mask: torch.Tensor | None,
        past_key_values,
        labels: torch.LongTensor | None,
        images: torch.Tensor | list[torch.Tensor] | None,
    ):
        """Splice projected visual tokens H_v into text token embeddings at IMAGE_TOKEN_INDEX."""
        vision_tower = self.get_vision_tower()
        if vision_tower is None or images is None or input_ids.shape[1] == 1:
            if (
                past_key_values is not None
                and vision_tower is not None
                and images is not None
                and input_ids.shape[1] == 1
                and attention_mask is not None
            ):
                past_len = (
                    past_key_values.get_seq_length()
                    if hasattr(past_key_values, "get_seq_length")
                    else past_key_values[-1][-1].shape[-2]
                )
                attention_mask = torch.ones(
                    (attention_mask.shape[0], past_len + 1),
                    dtype=attention_mask.dtype,
                    device=attention_mask.device,
                )
            return input_ids, position_ids, attention_mask, past_key_values, None, labels

        if isinstance(images, list) or images.ndim == 5:
            concat_images = torch.cat([img.unsqueeze(0) if img.ndim == 3 else img for img in images], dim=0)
            image_features = self.encode_images(concat_images)
            split_sizes = [1 if img.ndim == 3 else img.shape[0] for img in images]
            image_features = torch.split(image_features, split_sizes, dim=0)
            image_features = [x.flatten(0, 1) for x in image_features]
        else:
            image_features = self.encode_images(images)

        _labels = labels
        _position_ids = position_ids
        _attention_mask = attention_mask

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            attention_mask = attention_mask.bool()
        if labels is None:
            labels = torch.full_like(input_ids, IGNORE_INDEX)

        # Strip existing padding before splicing visual embeddings so pad tokens never land
        # in the middle of a sequence.
        unpadded_input_ids = [ids[mask] for ids, mask in zip(input_ids, attention_mask)]
        unpadded_labels = [lab[mask] for lab, mask in zip(labels, attention_mask)]

        tune_adapter_with_im_tags = getattr(self.config, "tune_mm_mlp_adapter", False) and getattr(
            self.config, "mm_use_im_start_end", False
        )
        embed_tokens = self.get_model().embed_tokens

        new_input_embeds: list[torch.Tensor] = []
        new_labels: list[torch.Tensor] = []
        cur_image_idx = 0

        for batch_idx, cur_input_ids in enumerate(unpadded_input_ids):
            cur_labels = unpadded_labels[batch_idx]
            image_token_indices = torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0]

            if image_token_indices.numel() == 0:
                # Text-only sample in a multimodal batch: keep projector in autograd graph for DDP.
                cur_embeds = embed_tokens(cur_input_ids)
                dummy = self.get_model().mm_projector(
                    vision_tower.dummy_feature.to(
                        dtype=self.get_model().mm_projector.weight.dtype,
                        device=self.get_model().mm_projector.weight.device,
                    )
                )
                cur_embeds = cur_embeds + (0.0 * dummy).sum()
                new_input_embeds.append(cur_embeds)
                new_labels.append(cur_labels)
                cur_image_idx += 1
                continue

            cur_new_embeds: list[torch.Tensor] = []
            cur_new_labels: list[torch.Tensor] = []

            while image_token_indices.numel() > 0:
                cur_image_features = image_features[cur_image_idx]
                image_token_start = int(image_token_indices[0].item())

                if tune_adapter_with_im_tags:
                    # During Stage-1 with <im_start>/<im_end>, detach normal text embeddings
                    # while keeping <im_start> and <im_end> trainable.
                    cur_new_embeds.append(embed_tokens(cur_input_ids[: image_token_start - 1]).detach())
                    cur_new_embeds.append(embed_tokens(cur_input_ids[image_token_start - 1 : image_token_start]))
                    cur_new_embeds.append(cur_image_features)
                    cur_new_embeds.append(embed_tokens(cur_input_ids[image_token_start + 1 : image_token_start + 2]))
                    cur_new_labels.append(cur_labels[:image_token_start])
                    cur_new_labels.append(
                        torch.full(
                            (cur_image_features.shape[0],),
                            IGNORE_INDEX,
                            device=cur_labels.device,
                            dtype=cur_labels.dtype,
                        )
                    )
                    cur_new_labels.append(cur_labels[image_token_start + 1 : image_token_start + 2])
                    cur_input_ids = cur_input_ids[image_token_start + 2 :]
                    cur_labels = cur_labels[image_token_start + 2 :]
                else:
                    cur_new_embeds.append(embed_tokens(cur_input_ids[:image_token_start]))
                    cur_new_embeds.append(cur_image_features)
                    cur_new_labels.append(cur_labels[:image_token_start])
                    cur_new_labels.append(
                        torch.full(
                            (cur_image_features.shape[0],),
                            IGNORE_INDEX,
                            device=cur_labels.device,
                            dtype=cur_labels.dtype,
                        )
                    )
                    cur_input_ids = cur_input_ids[image_token_start + 1 :]
                    cur_labels = cur_labels[image_token_start + 1 :]

                cur_image_idx += 1
                image_token_indices = torch.where(cur_input_ids == IMAGE_TOKEN_INDEX)[0]

            if cur_input_ids.numel() > 0:
                tail_embeds = embed_tokens(cur_input_ids)
                if tune_adapter_with_im_tags:
                    tail_embeds = tail_embeds.detach()
                cur_new_embeds.append(tail_embeds)
                cur_new_labels.append(cur_labels)

            target_device = embed_tokens.weight.device
            target_dtype = embed_tokens.weight.dtype
            cur_new_embeds = [x.to(device=target_device, dtype=target_dtype) for x in cur_new_embeds]
            new_input_embeds.append(torch.cat(cur_new_embeds, dim=0))
            new_labels.append(torch.cat(cur_new_labels, dim=0))

        # Optional truncation to model max length.
        max_length = getattr(self.config, "tokenizer_model_max_length", None)
        if max_length is not None:
            new_input_embeds = [x[:max_length] for x in new_input_embeds]
            new_labels = [x[:max_length] for x in new_labels]

        # Re-pad batch cleanly (respecting left or right padding side) and rebuild masks/positions.
        max_len = max(x.shape[0] for x in new_input_embeds)
        batch_size = len(new_input_embeds)
        padding_side = getattr(self.config, "tokenizer_padding_side", "right")

        embed_dtype = new_input_embeds[0].dtype
        embed_device = new_input_embeds[0].device
        hidden_size = new_input_embeds[0].shape[1]

        padded_embeds = []
        padded_labels = torch.full(
            (batch_size, max_len), IGNORE_INDEX, dtype=new_labels[0].dtype, device=new_labels[0].device
        )
        new_attention_mask = torch.zeros((batch_size, max_len), dtype=torch.bool, device=embed_device)
        new_position_ids = torch.zeros((batch_size, max_len), dtype=torch.long, device=embed_device)

        for i, (cur_embed, cur_label) in enumerate(zip(new_input_embeds, new_labels)):
            cur_len = cur_embed.shape[0]
            pad_len = max_len - cur_len
            pad_tensor = torch.zeros((pad_len, hidden_size), dtype=embed_dtype, device=embed_device)

            if padding_side == "left":
                padded_embeds.append(torch.cat((pad_tensor, cur_embed), dim=0))
                if cur_len > 0:
                    padded_labels[i, -cur_len:] = cur_label
                    new_attention_mask[i, -cur_len:] = True
                    new_position_ids[i, -cur_len:] = torch.arange(cur_len, dtype=torch.long, device=embed_device)
            else:
                padded_embeds.append(torch.cat((cur_embed, pad_tensor), dim=0))
                if cur_len > 0:
                    padded_labels[i, :cur_len] = cur_label
                    new_attention_mask[i, :cur_len] = True
                    new_position_ids[i, :cur_len] = torch.arange(cur_len, dtype=torch.long, device=embed_device)

        stacked_embeds = torch.stack(padded_embeds, dim=0)

        out_labels = None if _labels is None else padded_labels
        out_attention_mask = (
            None if _attention_mask is None else new_attention_mask.to(dtype=_attention_mask.dtype)
        )
        out_position_ids = None if _position_ids is None else new_position_ids

        return None, out_position_ids, out_attention_mask, past_key_values, stacked_embeds, out_labels

    def initialize_vision_tokenizer(self, model_args, tokenizer) -> None:
        """Add optional LLaVA v1 vision special tokens (<im_patch>, <im_start>, <im_end>)."""
        if getattr(model_args, "mm_use_im_patch_token", False):
            tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
            self.resize_token_embeddings(len(tokenizer))

        if getattr(model_args, "mm_use_im_start_end", False):
            num_new_tokens = tokenizer.add_tokens(
                [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True
            )
            self.resize_token_embeddings(len(tokenizer))

            if num_new_tokens > 0:
                input_embeddings = self.get_input_embeddings().weight.data
                output_embeddings = self.get_output_embeddings().weight.data

                input_embeddings[-num_new_tokens:] = input_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True
                )
                output_embeddings[-num_new_tokens:] = output_embeddings[:-num_new_tokens].mean(
                    dim=0, keepdim=True
                )

            if getattr(model_args, "tune_mm_mlp_adapter", False):
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = True
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False

            pretrain_adapter = getattr(model_args, "pretrain_mm_mlp_adapter", None)
            if pretrain_adapter:
                mm_projector_weights = torch.load(pretrain_adapter, map_location="cpu")
                embed_tokens_weight = mm_projector_weights["model.embed_tokens.weight"]
                input_embeddings = self.get_input_embeddings().weight.data
                assert num_new_tokens == 2
                if input_embeddings.shape == embed_tokens_weight.shape:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight[-num_new_tokens:]
                elif embed_tokens_weight.shape[0] == num_new_tokens:
                    input_embeddings[-num_new_tokens:] = embed_tokens_weight
                else:
                    raise ValueError(
                        f"Unexpected embed_tokens_weight shape: {embed_tokens_weight.shape} "
                        f"vs current {input_embeddings.shape}."
                    )
        elif getattr(model_args, "mm_use_im_patch_token", False):
            if getattr(model_args, "tune_mm_mlp_adapter", False):
                for p in self.get_input_embeddings().parameters():
                    p.requires_grad = False
                for p in self.get_output_embeddings().parameters():
                    p.requires_grad = False
