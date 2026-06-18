"""Batch clip encoder.

Reads a manifest of clips and writes ``features.npz`` with::

    features      (N, d_z)  float32, L2-normalized PRISM clip embeddings
    item_ids      (N,)      object
    success_mask  (N,)      bool (False = decode failed → zero vector)

Each embedding is the mean-pooled view-invariant stream ``z_vi`` over the clip's
valid frames (``PRISMModel.encode``). Single-GPU, batched.

Manifest = JSON list of ``{item_id, video_uid (or video_path), start_sec, end_sec}``.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor

from .data.dataset import _decode_at_times
from .model import PRISMModel

logger = logging.getLogger(__name__)


@dataclass
class EncodeArguments:
    checkpoint_dir: str = field(default="")
    manifest_json: str = field(default="")
    video_root: str = field(default="")
    output_path: str = field(default="")
    fps: float = field(default=4.0)
    t_max: int = field(default=128)
    frame_size: int = field(default=0)  # 0 → derive from the image processor
    per_device_batch_size: int = field(default=16)
    num_workers: int = field(default=4)
    dtype: str = field(default="bfloat16")
    device: str = field(default="cuda")


def _derive_frame_size(image_processor, override: int) -> int:
    if override > 0:
        return override
    if getattr(image_processor, "crop_size", None):
        sz = image_processor.crop_size
        return int(sz["height"] if isinstance(sz, dict) else sz)
    sz = image_processor.size
    if isinstance(sz, dict):
        return int(sz.get("height") or sz.get("shortest_edge") or next(iter(sz.values())))
    return int(sz)


def _clip_times(start: float, end: float, fps: float, t_max: int) -> list[float]:
    """Uniform interior-midpoint timestamps at 1/fps spacing, capped at t_max."""
    if end <= start:
        end = start + 1e-3
    dur = max(1e-3, end - start)
    t_eff = min(t_max, max(1, int(math.ceil(dur * fps))))
    interval = 1.0 / fps
    if t_eff * interval >= dur:  # short clip → spread across the whole window
        return [start + (k + 0.5) * (dur / t_eff) for k in range(t_eff)]
    return [min(end - 1e-3, start + (k + 0.5) * interval) for k in range(t_eff)]


class _ClipDataset(Dataset):
    def __init__(self, manifest: list[dict], video_root: str, fps: float, t_max: int, frame_size: int):
        self.manifest = manifest
        self.video_root = video_root
        self.fps = fps
        self.t_max = t_max
        self.frame_size = frame_size

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> dict:
        r = self.manifest[idx]
        vp = r.get("video_path") or str(Path(self.video_root) / f"{r['video_uid']}.mp4")
        times = _clip_times(float(r["start_sec"]), float(r["end_sec"]), self.fps, self.t_max)
        try:
            frames = _decode_at_times(vp, times, self.frame_size)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"decode failed item={r['item_id']}: {e}")
            frames = []
        return {"frames": frames, "item_id": str(r["item_id"]), "index": idx}


def main() -> int:
    (args,) = transformers.HfArgumentParser((EncodeArguments,)).parse_args_into_dataclasses()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not args.checkpoint_dir:
        raise ValueError("--checkpoint_dir is required")

    dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[args.dtype]
    model = PRISMModel.from_pretrained(args.checkpoint_dir).to(device=args.device, dtype=dtype).eval()
    d_z = int(model.config.d_z)

    processor = AutoImageProcessor.from_pretrained(model.config.vision_backbone_name)
    frame_size = _derive_frame_size(processor, args.frame_size)

    with open(args.manifest_json) as f:
        manifest = json.load(f)
    logger.info(f"manifest: {len(manifest)} clips, frame_size={frame_size}")

    def collate(batch: list[dict]) -> dict:
        max_t = max((len(b["frames"]) for b in batch), default=0)
        max_t = max(1, min(max_t, args.t_max))
        flat = [img for b in batch for img in b["frames"][:max_t]]
        if flat:
            real = processor(images=flat, return_tensors="pt").pixel_values
        else:
            real = torch.zeros(0, 3, frame_size, frame_size)
        B = len(batch)
        pixel_values = torch.zeros(B, max_t, 3, frame_size, frame_size, dtype=real.dtype)
        valid_mask = torch.zeros(B, max_t, dtype=torch.bool)
        cursor = 0
        for i, b in enumerate(batch):
            vl = min(len(b["frames"]), max_t)
            if vl:
                pixel_values[i, :vl] = real[cursor:cursor + vl]
                valid_mask[i, :vl] = True
                cursor += vl
        return {
            "pixel_values": pixel_values,
            "valid_mask": valid_mask,
            "indices": [b["index"] for b in batch],
        }

    loader = DataLoader(
        _ClipDataset(manifest, args.video_root, args.fps, args.t_max, frame_size),
        batch_size=args.per_device_batch_size, num_workers=args.num_workers,
        collate_fn=collate, shuffle=False, drop_last=False, pin_memory=True,
        multiprocessing_context="spawn" if args.num_workers > 0 else None,
    )

    features = np.zeros((len(manifest), d_z), dtype=np.float32)
    for batch in tqdm(loader, desc="encode", dynamic_ncols=True):
        pv = batch["pixel_values"].to(args.device, dtype=dtype, non_blocking=True)
        vm = batch["valid_mask"].to(args.device, non_blocking=True)
        emb = model.encode(pv, valid_mask=vm).float().cpu().numpy()
        for slot, vec in zip(batch["indices"], emb):
            features[slot] = vec

    item_ids = np.array([str(r["item_id"]) for r in manifest], dtype=object)
    success_mask = np.linalg.norm(features, axis=1) > 1e-6
    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output_path, features=features, item_ids=item_ids, success_mask=success_mask)
    logger.info(f"saved {len(manifest)} features → {args.output_path} "
                f"(success={int(success_mask.sum())}/{len(manifest)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
