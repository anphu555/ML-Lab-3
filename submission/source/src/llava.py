from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, CLIPVisionModel


class LLaVA(nn.Module):
    """LLaVA (v1, NeurIPS 2023) architecture.

    Data flow:
        Vision path: X_v -> Frozen CLIP ViT -> Z_v -> Linear Projection W -> H_v = W * Z_v
        Text path:   X_q -> LLM Tokenizer & Word Embeddings -> H_q
        LLM:         Concatenate [H_v, H_q] (or [H_q, H_v]) -> auto-regressively generate X_a
    """

    def __init__(
        self,
        vision_model_name: str = "openai/clip-vit-large-patch14",
        llm_model_name: str = "lmsys/vicuna-7b-v1.3",
        vision_feature_layer: int = -2,
        image_first: bool = True,
        torch_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        # Index of the CLIP transformer layer used to extract grid features Z_v.
        # LLaVA (2023) uses -2 (the layer *before* the last transformer block) because
        # the final layer is heavily aligned to global image-text pooling, whereas the
        # penultimate layer preserves richer local/spatial patch features.
        self.vision_feature_layer = vision_feature_layer

        # Controls sequence concatenation order fed to the LLM:
        # True  -> [H_v, H_q] (image tokens before text prompt)
        # False -> [H_q, H_v] (text prompt before image tokens)
        self.image_first = image_first

        # Pass dtype only when explicitly requested so Hugging Face keeps default precision otherwise.
        load_kwargs = {"torch_dtype": torch_dtype} if torch_dtype is not None else {}

        # ---------------------------------------------------------------------
        # 1. Vision Encoder: Frozen CLIP ViT (e.g., ViT-L/14)
        # ---------------------------------------------------------------------
        self.vision_encoder = CLIPVisionModel.from_pretrained(
            vision_model_name, **load_kwargs
        )
        # Freeze all vision parameters (CLIP is never updated in LLaVA Stage 1 or Stage 2).
        self.vision_encoder.requires_grad_(False)
        self.vision_encoder.eval()

        # ---------------------------------------------------------------------
        # 2. Language Model Backbone: Causal LLM (e.g., Vicuna-7B)
        # ---------------------------------------------------------------------
        self.llm = AutoModelForCausalLM.from_pretrained(llm_model_name, **load_kwargs)

        # ---------------------------------------------------------------------
        # 3. Multimodal Projector: Single Linear Projection Matrix W
        # ---------------------------------------------------------------------
        # Maps each visual patch feature from CLIP's hidden space (D_v, e.g. 1024)
        # into the LLM's word embedding space (D_llm, e.g. 4096 for Vicuna-7B).
        # Note: LLaVA v1 uses a single nn.Linear; a 2-layer MLP was introduced in LLaVA-1.5.
        vision_dim = self.vision_encoder.config.hidden_size
        llm_dim = self.llm.get_input_embeddings().embedding_dim
        self.projector = nn.Linear(vision_dim, llm_dim, dtype=torch_dtype)

    def train(self, mode: bool = True) -> LLaVA:
        """Override nn.Module.train() so the frozen CLIP encoder always stays in eval mode."""
        super().train(mode)
        # Keeps dropout / layer statistics deterministic inside the frozen vision backbone.
        self.vision_encoder.eval()
        return self

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Run the vision path: X_v -> Frozen CLIP -> Z_v -> Linear W -> H_v.

        Args:
            pixel_values: Preprocessed image tensor X_v of shape (B, 3, H, W).
                          For CLIP ViT-L/14, H = W = 224 -> (224 / 14)^2 = 256 patches.

        Returns:
            h_v: Projected visual embeddings of shape (B, N_v, D_llm).
        """
        # No gradients are needed through the frozen vision encoder (saves memory & compute).
        with torch.no_grad():
            outputs = self.vision_encoder(
                pixel_values=pixel_values,
                output_hidden_states=True,  # Needed to access intermediate layer (-2)
            )
            # outputs.hidden_states[layer] has shape (B, 1 + N_v, D_v), where index 0 is
            # the global [CLS] token and indices 1..N_v are spatial patch grid tokens.
            # Slice [:, 1:, :] to drop [CLS] and keep only patch features Z_v: (B, N_v, D_v).
            z_v = outputs.hidden_states[self.vision_feature_layer][:, 1:, :]

        # Align dtype with projector weights (avoids fp16/fp32 mismatch under mixed precision).
        z_v = z_v.to(dtype=self.projector.weight.dtype)

        # Apply linear projection H_v = W * Z_v -> shape (B, N_v, D_llm).
        h_v = self.projector(z_v)
        return h_v

    def prepare_inputs(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Convert (X_v, X_q) into a single multimodal embedding sequence for the LLM.

        Args:
            pixel_values:   Image tensor X_v of shape (B, 3, H, W).
            input_ids:      Tokenized text prompt X_q of shape (B, N_q).
            attention_mask: Optional mask for text tokens of shape (B, N_q) (1=real, 0=pad).
            labels:         Optional target token IDs of shape (B, N_q) for loss computation.

        Returns:
            inputs_embeds: Combined sequence [H_v, H_q] or [H_q, H_v], shape (B, N_v + N_q, D_llm).
            full_mask:     Combined attention mask, shape (B, N_v + N_q).
            full_labels:   Combined labels with -100 on visual positions (or None if labels is None).
        """
        # Step 1 (Vision path): encode image patches into LLM embedding space -> (B, N_v, D_llm)
        h_v = self.encode_image(pixel_values)

        # Step 2 (Text path): look up token embeddings using the LLM's embedding table -> (B, N_q, D_llm)
        h_q = self.llm.get_input_embeddings()(input_ids)

        # Ensure H_v lives on the exact same device and dtype as H_q before concatenation.
        h_v = h_v.to(device=h_q.device, dtype=h_q.dtype)

        batch_size, num_vis_tokens, _ = h_v.shape

        # Default to attending to all text tokens if no attention mask was provided.
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long)

        # All visual patch tokens are valid (non-padding), so their mask is all 1s: (B, N_v).
        vis_mask = torch.ones(
            (batch_size, num_vis_tokens),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )

        # Step 3 (Sequence concatenation): join visual and text embeddings along sequence dim=1.
        if self.image_first:
            # Order: [H_v, H_q] -> shape (B, N_v + N_q, D_llm)
            inputs_embeds = torch.cat([h_v, h_q], dim=1)
            full_mask = torch.cat([vis_mask, attention_mask], dim=1)
        else:
            # Order: [H_q, H_v] -> shape (B, N_q + N_v, D_llm)
            inputs_embeds = torch.cat([h_q, h_v], dim=1)
            full_mask = torch.cat([attention_mask, vis_mask], dim=1)

        # Optional: if training labels are supplied, pad visual token positions with -100
        # (PyTorch's CrossEntropyLoss ignore_index) so the LLM never predicts image tokens.
        full_labels = None
        if labels is not None:
            ignore_vis = torch.full(
                (batch_size, num_vis_tokens),
                fill_value=-100,
                dtype=labels.dtype,
                device=labels.device,
            )
            full_labels = (
                torch.cat([ignore_vis, labels], dim=1)
                if self.image_first
                else torch.cat([labels, ignore_vis], dim=1)
            )

        return inputs_embeds, full_mask, full_labels

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ):
        """Run a single forward pass through the LLM on the concatenated embeddings.

        Passing `inputs_embeds` bypasses the LLM's internal token embedding lookup
        because we already fused H_v and H_q in embedding space.
        Returns a Hugging Face CausalLMOutputWithPast (containing `.logits` and optional `.loss`).
        """
        inputs_embeds, full_mask, full_labels = self.prepare_inputs(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        return self.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            labels=full_labels,
        )

    @torch.no_grad()
    def generate(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **generate_kwargs,
    ) -> torch.Tensor:
        """Auto-regressively generate response token IDs X_a given (X_v, X_q).

        Any extra keyword arguments (e.g., max_new_tokens, temperature, do_sample,
        pad_token_id) are forwarded directly to `self.llm.generate(...)`.
        """
        # Build the initial multimodal prefix embeddings [H_v, H_q] (or [H_q, H_v]).
        inputs_embeds, full_mask, _ = self.prepare_inputs(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # Condition the LLM on `inputs_embeds`; transformers returns the newly generated token IDs.
        return self.llm.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=full_mask,
            **generate_kwargs,
        )
