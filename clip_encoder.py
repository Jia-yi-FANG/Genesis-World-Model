"""CLIP visual encoder for semantic z-space.

Frozen inference-only wrapper around transformers CLIP (ViT-L/14, 768-dim).
Provides the semantic anchor for the dual-space architecture:
  V-JEPA (32-dim) → affordance/causal
  CLIP (768-dim) → semantic/property transfer

Write-protected: all CLIP parameters are frozen. No gradients flow.
"""

import numpy as np
import torch
from PIL import Image
from typing import Optional


# CLIP ViT-L/14 preprocessing constants (torchvision transforms)
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
CLIP_SIZE = 224


class CLIPEncoder:
    """Frozen CLIP ViT-L/14 visual encoder for semantic anchoring (768-dim)."""

    def __init__(self, device: str = 'cpu'):
        from transformers import CLIPModel

        self.device = device
        self.model = CLIPModel.from_pretrained('openai/clip-vit-large-patch14',
                                                 local_files_only=True).to(device)

        # Write-protect: freeze all parameters
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.eval()

        self.dim = self.model.config.projection_dim  # 768

    def _preprocess(self, image: Image.Image) -> torch.Tensor:
        """Manual CLIP preprocessing: resize 224x224 → ToTensor → Normalize."""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        # Resize shorter side to 224 with bicubic
        w, h = image.size
        if w < h:
            new_w, new_h = CLIP_SIZE, int(h * CLIP_SIZE / w)
        else:
            new_w, new_h = int(w * CLIP_SIZE / h), CLIP_SIZE
        image = image.resize((new_w, new_h), Image.BICUBIC)
        # Center crop 224x224
        left = (new_w - CLIP_SIZE) // 2
        top = (new_h - CLIP_SIZE) // 2
        image = image.crop((left, top, left + CLIP_SIZE, top + CLIP_SIZE))
        # To tensor [0,1]
        arr = np.array(image, dtype=np.float32) / 255.0
        # Normalize
        mean = np.array(CLIP_MEAN, dtype=np.float32)
        std = np.array(CLIP_STD, dtype=np.float32)
        arr = (arr - mean) / std
        # HWC → CHW
        return torch.from_numpy(arr).permute(2, 0, 1)

    @torch.no_grad()
    def encode_image(self, image) -> np.ndarray:
        """Encode a single PIL Image → 768-dim normalized semantic z."""
        tensor = self._preprocess(image).unsqueeze(0).to(self.device)
        z = self.model.get_image_features(tensor).pooler_output  # (1, 768)
        z_np = z.cpu().numpy().astype(np.float32).squeeze(0)
        z_np = z_np / (np.linalg.norm(z_np) + 1e-8)
        return z_np

    @torch.no_grad()
    def encode_batch(self, images: list) -> np.ndarray:
        """Encode a list of PIL Images → (N, 768) normalized."""
        all_z = []
        batch_size = 16
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            tensors = torch.stack([
                self._preprocess(img) for img in batch
            ]).to(self.device)
            z = self.model.get_image_features(tensors).pooler_output  # (B, 768)
            z_np = z.cpu().numpy().astype(np.float32)
            for j in range(z_np.shape[0]):
                v = z_np[j].copy()
                all_z.append(v / (np.linalg.norm(v) + 1e-8))
        return np.stack(all_z, axis=0)
