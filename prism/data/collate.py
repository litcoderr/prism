"""PRISM collator.

Pads each item's frames to ``t_max``, builds a ``(B, t_max)`` boolean
``valid_mask``, and runs the vision image processor over the real frames in a
single call (padded positions are left as zeros). Captions stay as Python lists;
the trainer handles cross-pairing, recomposition, and text tokenization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from PIL import Image


@dataclass
class PRISMCollator:
    image_processor: Any   # e.g. AutoImageProcessor.from_pretrained(vision_backbone)
    t_max: int
    frame_size: int

    def __call__(self, batch: list[dict]) -> dict:
        B, T, H, W = len(batch), self.t_max, self.frame_size, self.frame_size

        valid_lens = [min(item["valid_len"], T) for item in batch]
        flat_imgs: list[Image.Image] = []
        for item, vl in zip(batch, valid_lens):
            flat_imgs.extend(item["frames"][:vl])

        if flat_imgs:
            real_pix = self.image_processor(images=flat_imgs, return_tensors="pt").pixel_values
        else:
            real_pix = torch.zeros(0, 3, H, W, dtype=torch.float32)

        pixel_values = torch.zeros(B, T, 3, H, W, dtype=real_pix.dtype)
        valid_mask = torch.zeros(B, T, dtype=torch.bool)
        cursor = 0
        for b, vl in enumerate(valid_lens):
            if vl > 0:
                pixel_values[b, :vl] = real_pix[cursor:cursor + vl]
                valid_mask[b, :vl] = True
                cursor += vl

        return {
            "pixel_values": pixel_values,
            "valid_mask": valid_mask,
            "captions_vi": [b["caption_vi"] for b in batch],
            "captions_vv": [b["caption_vv"] for b in batch],
            "annotation_ids": [b["annotation_id"] for b in batch],
        }
