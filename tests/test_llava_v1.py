"""Unit tests for core LLaVA v1 implementation (src/llava_v1).

Runs pure-Python checks everywhere, and runs full tiny-model PyTorch/Transformers
tests (forward, loss, <image> splicing, batch padding, Stage 1/2 freezing, generate)
whenever `torch` and `transformers` are installed.
"""
from __future__ import annotations

import importlib.util
import unittest

from src.llava_v1.constants import (
    DEFAULT_IM_END_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IMAGE_PATCH_TOKEN,
    DEFAULT_IMAGE_TOKEN,
    IGNORE_INDEX,
    IMAGE_TOKEN_INDEX,
)
from src.llava_v1.conversation import conv_templates

HAS_TORCH_HF = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


class TestLlavaV1CorePurePython(unittest.TestCase):
    def test_constants_match_official_v1(self) -> None:
        self.assertEqual(IGNORE_INDEX, -100)
        self.assertEqual(IMAGE_TOKEN_INDEX, -200)
        self.assertEqual(DEFAULT_IMAGE_TOKEN, "<image>")
        self.assertEqual(DEFAULT_IMAGE_PATCH_TOKEN, "<im_patch>")
        self.assertEqual(DEFAULT_IM_START_TOKEN, "<im_start>")
        self.assertEqual(DEFAULT_IM_END_TOKEN, "<im_end>")

    def test_conversation_v0_prompt_format(self) -> None:
        conv = conv_templates["llava_v0"].copy()
        conv.append_message(conv.roles[0], "<image>\nWhat is in this photo?")
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        self.assertIn("###Human: <image>\nWhat is in this photo?###Assistant:", prompt)

    def test_conversation_v1_prompt_format(self) -> None:
        conv = conv_templates["llava_v1"].copy()
        conv.append_message(conv.roles[0], "<image>\nDescribe the image.")
        conv.append_message(conv.roles[1], "A cat on a mat.")
        conv.append_message(conv.roles[0], "What color is it?")
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        self.assertIn("USER: <image>\nDescribe the image. ASSISTANT: A cat on a mat.</s>", prompt)
        self.assertTrue(prompt.endswith("USER: What color is it? ASSISTANT:"))

    def test_conversation_plain_stage1_format(self) -> None:
        conv = conv_templates["plain"].copy()
        conv.append_message(conv.roles[0], "<image>\nDescribe concisely.")
        conv.append_message(conv.roles[1], "A red bus.")
        self.assertEqual(conv.get_prompt(), "<image>\nDescribe concisely.\nA red bus.\n")


@unittest.skipUnless(HAS_TORCH_HF, "Requires torch and transformers")
class TestLlavaV1TinyModel(unittest.TestCase):
    def _build_tiny_model(self):
        import torch
        import torch.nn as nn
        from transformers import CLIPVisionConfig, CLIPVisionModel

        from src.llava_v1.llava_llama import LlavaConfig, LlavaLlamaForCausalLM
        from src.llava_v1.vision_encoder import CLIPVisionTower

        clip_cfg = CLIPVisionConfig(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            image_size=28,
            patch_size=14,  # (28/14)^2 = 4 visual patch tokens
        )
        llm_cfg = LlavaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            mm_hidden_size=16,
            mm_vision_select_layer=-2,
            mm_vision_select_feature="patch",
        )
        model = LlavaLlamaForCausalLM(llm_cfg)

        # Attach an in-memory tiny CLIPVisionTower without network downloads.
        tower = object.__new__(CLIPVisionTower)
        nn.Module.__init__(tower)
        tower.is_loaded = True
        tower.vision_tower_name = "tiny-clip"
        tower.select_layer = -2
        tower.select_feature = "patch"
        tower.vision_tower = CLIPVisionModel(clip_cfg)
        tower.vision_tower.requires_grad_(False)
        tower.vision_tower.eval()

        model.model.vision_tower = tower
        model.model.mm_projector = nn.Linear(16, 32)
        return model, torch

    def test_v1_linear_projector_and_splicing(self) -> None:
        model, torch = self._build_tiny_model()
        self.assertIsInstance(model.model.mm_projector, torch.nn.Linear)

        # Batch of 2 with different lengths and left/right padding; 4 visual tokens replace -200.
        input_ids = torch.tensor(
            [
                [1, 5, IMAGE_TOKEN_INDEX, 8, 9, 0],  # 5 real tokens -> 5 - 1 + 4 = 8
                [1, IMAGE_TOKEN_INDEX, 7, 0, 0, 0],  # 3 real tokens -> 3 - 1 + 4 = 6
            ],
            dtype=torch.long,
        )
        attention_mask = torch.tensor(
            [
                [1, 1, 1, 1, 1, 0],
                [1, 1, 1, 0, 0, 0],
            ],
            dtype=torch.long,
        )
        labels = torch.tensor(
            [
                [IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX, 8, 9, IGNORE_INDEX],
                [IGNORE_INDEX, IGNORE_INDEX, 7, IGNORE_INDEX, IGNORE_INDEX, IGNORE_INDEX],
            ],
            dtype=torch.long,
        )
        images = torch.randn(2, 3, 28, 28)

        out = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            images=images,
        )
        self.assertEqual(tuple(out.logits.shape), (2, 8, 64))
        self.assertIsNotNone(out.loss)
        self.assertTrue(torch.isfinite(out.loss))

    def test_stage1_and_stage2_freezing(self) -> None:
        from src.llava_v1.training import configure_stage1_pretraining, configure_stage2_finetuning

        model, _ = self._build_tiny_model()

        configure_stage1_pretraining(model)
        trainable_s1 = {n for n, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(trainable_s1, {"model.mm_projector.weight", "model.mm_projector.bias"})
        self.assertFalse(any(p.requires_grad for p in model.get_vision_tower().parameters()))

        configure_stage2_finetuning(model)
        self.assertFalse(any(p.requires_grad for p in model.get_vision_tower().parameters()))
        self.assertTrue(all(p.requires_grad for p in model.get_model().mm_projector.parameters()))
        self.assertTrue(any(p.requires_grad for p in model.get_model().layers.parameters()))

    def test_tokenizer_image_token(self) -> None:
        from src.llava_v1.mm_utils import tokenizer_image_token

        class DummyTok:
            bos_token_id = 1

            def __call__(self, text: str):
                tokens = [1] + [10 + i for i, _ in enumerate(text.split())]
                return type("Out", (), {"input_ids": tokens})()

        ids = tokenizer_image_token("Hello <image> world", DummyTok())
        self.assertEqual(ids, [1, 10, IMAGE_TOKEN_INDEX, 10])

    def test_generate_smoke(self) -> None:
        model, torch = self._build_tiny_model()
        model.eval()
        input_ids = torch.tensor([[1, 5, IMAGE_TOKEN_INDEX, 8]], dtype=torch.long)
        images = torch.randn(1, 3, 28, 28)
        gen = model.generate(inputs=input_ids, images=images, max_new_tokens=3, do_sample=False)
        self.assertGreaterEqual(gen.shape[1], 1)


if __name__ == "__main__":
    unittest.main()
