"""Multimodal utilities for LLaVA v1 (NeurIPS 2023).

Adapted from official haotian-liu/LLaVA (tag v1.0.2, llava/mm_utils.py):
  - Direct CLIP image preprocessing (no v1.5 pad or v1.6 anyres multi-crop)
  - tokenizer_image_token(): splits prompts on <image> and inserts IMAGE_TOKEN_INDEX (-200)
  - KeywordsStoppingCriteria: stops autoregressive generation on conversation separators (e.g. '###')
"""
from __future__ import annotations

import base64
from io import BytesIO

import torch
from PIL import Image
from transformers import StoppingCriteria

from .constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX


def load_image_from_base64(image: str) -> Image.Image:
    return Image.open(BytesIO(base64.b64decode(image)))


def process_images(images, image_processor) -> torch.Tensor:
    """Preprocess PIL image(s) with CLIPImageProcessor (v1 direct resize/center-crop)."""
    return image_processor(images, return_tensors="pt")["pixel_values"]


def tokenizer_image_token(
    prompt: str,
    tokenizer,
    image_token_index: int = IMAGE_TOKEN_INDEX,
    return_tensors: str | None = None,
):
    """Tokenize a text prompt while replacing every `<image>` with `image_token_index` (-200)."""
    prompt_chunks = [tokenizer(chunk).input_ids for chunk in prompt.split(DEFAULT_IMAGE_TOKEN)]

    def insert_separator(chunks: list[list[int]], sep: list[int]) -> list[list[int]]:
        return [ele for sublist in zip(chunks, [sep] * len(chunks)) for ele in sublist][:-1]

    input_ids: list[int] = []
    offset = 0
    if (
        len(prompt_chunks) > 0
        and len(prompt_chunks[0]) > 0
        and prompt_chunks[0][0] == tokenizer.bos_token_id
    ):
        offset = 1
        input_ids.append(prompt_chunks[0][0])

    for chunk in insert_separator(prompt_chunks, [image_token_index] * (offset + 1)):
        input_ids.extend(chunk[offset:])

    if return_tensors is not None:
        if return_tensors == "pt":
            return torch.tensor(input_ids, dtype=torch.long)
        raise ValueError(f"Unsupported tensor type: {return_tensors}")
    return input_ids


def get_model_name_from_path(model_path: str) -> str:
    model_path = model_path.strip("/")
    model_paths = model_path.split("/")
    if model_paths[-1].startswith("checkpoint-"):
        return model_paths[-2] + "_" + model_paths[-1]
    return model_paths[-1]


class KeywordsStoppingCriteria(StoppingCriteria):
    """Stop generation once every sequence in the batch emits one of the stop keywords."""

    def __init__(self, keywords: list[str], tokenizer, input_ids: torch.LongTensor) -> None:
        self.keywords = keywords
        self.keyword_ids: list[torch.LongTensor] = []
        self.max_keyword_len = 0
        for keyword in keywords:
            cur_keyword_ids = tokenizer(keyword).input_ids
            if len(cur_keyword_ids) > 1 and cur_keyword_ids[0] == tokenizer.bos_token_id:
                cur_keyword_ids = cur_keyword_ids[1:]
            self.max_keyword_len = max(self.max_keyword_len, len(cur_keyword_ids))
            self.keyword_ids.append(torch.tensor(cur_keyword_ids, dtype=torch.long))
        self.tokenizer = tokenizer
        self.start_len = input_ids.shape[1]

    def _check_single(self, output_ids: torch.LongTensor) -> bool:
        generated_len = output_ids.shape[1] - self.start_len
        if generated_len <= 0:
            return False
        offset = min(generated_len, max(self.max_keyword_len, 3))
        for keyword_id in self.keyword_ids:
            keyword_id = keyword_id.to(output_ids.device)
            klen = keyword_id.shape[0]
            if generated_len >= klen and torch.equal(output_ids[0, -klen:], keyword_id):
                return True
        decoded = self.tokenizer.batch_decode(output_ids[:, -offset:], skip_special_tokens=True)[0]
        return any(kw in decoded for kw in self.keywords)

    def __call__(self, output_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        return all(self._check_single(output_ids[i : i + 1]) for i in range(output_ids.shape[0]))
