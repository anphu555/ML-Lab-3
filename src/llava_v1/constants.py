"""Model constants for LLaVA v1 (NeurIPS 2023).

Adapted from official haotian-liu/LLaVA (tag v1.0.2, llava/constants.py).
"""

# Loss ignore index (PyTorch CrossEntropyLoss default) for prompt and visual token positions.
IGNORE_INDEX = -100

# Sentinel token ID spliced into tokenized prompts wherever DEFAULT_IMAGE_TOKEN appears.
IMAGE_TOKEN_INDEX = -200

DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_IMAGE_PATCH_TOKEN = "<im_patch>"
DEFAULT_IM_START_TOKEN = "<im_start>"
DEFAULT_IM_END_TOKEN = "<im_end>"
