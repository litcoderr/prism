"""PRISM training dataset.

One sample = (frames, valid_len, T_vi, T_vv) for one annotated video segment,
where ``T_vi`` / ``T_vv`` are the view-invariant / view-variant captions of the
segment. Frames are decoded at ``fps`` (default 4), restricted to a random
``max_clip_sec`` window inside ``[start_sec, end_sec]`` (center crop at eval),
and capped at ``t_max`` frames. The collator pads to ``t_max`` and builds the
boolean ``valid_mask``.

Inputs (paths set at the bash level):
  - ``split_json``    : list of segments, each with
        ``annotation_id``, ``video_uid`` (or ``video_path``), ``start_sec``,
        ``end_sec``.
  - ``captions_json`` : ``{annotation_id: {view_invariant_caption,
        view_variant_caption}}``. ``action_caption`` / ``context_caption`` are
        accepted as aliases. Entries with ``parse_error`` or an empty caption
        are dropped at init.
"""

from __future__ import annotations

import json
import logging
import math
import random
import signal
import threading
from dataclasses import dataclass
from pathlib import Path

import av
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


@dataclass
class PRISMDataConfig:
    split_json: str = ""
    captions_json: str = ""
    video_root: str = ""
    fps: float = 4.0               # frame rate (interval = 1/fps)
    max_clip_sec: float = 32.0     # random crop window in seconds
    t_max: int = 128               # frame ceiling
    frame_size: int = 384          # SigLIP2-so400m-patch14-384
    text_max_length: int = 128     # text tokenizer max length (per caption)


class DecodeTimeout(Exception):
    """Raised when decoding a single clip exceeds its per-call watchdog."""


def _decode_at_times(
    video_path: str, times_sec: list[float], target_size: int, timeout_sec: int = 45
) -> list[Image.Image]:
    """Decode frames at the given (sorted) timestamps via PyAV.

    Pattern: seek to the keyframe before the first target, AUTO threading,
    decode-time downscale. A SIGALRM watchdog aborts a hung libav decode so one
    corrupt video cannot stall a DataLoader worker (which, in multi-rank runs,
    would otherwise trip an NCCL barrier timeout). The watchdog only arms on a
    process main thread (DataLoader spawn workers qualify).
    """
    if not times_sec:
        raise ValueError("times_sec empty")
    use_alarm = (
        timeout_sec > 0
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    old_handler = None
    if use_alarm:
        def _on_alarm(signum, frame):
            raise DecodeTimeout(f"decode timeout {timeout_sec}s: {video_path}")
        old_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(timeout_sec)

    container = None
    try:
        container = av.open(video_path)
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        time_base = float(stream.time_base) if stream.time_base else 1.0 / 30.0
        container.seek(int(max(0.0, times_sec[0]) / time_base), stream=stream)

        chosen: list[Image.Image | None] = [None] * len(times_sec)
        next_idx = 0
        last_image: Image.Image | None = None
        for frame in container.decode(video=0):
            if frame.pts is None:
                continue
            cur_t = float(frame.pts) * time_base
            while next_idx < len(times_sec) and cur_t >= times_sec[next_idx]:
                chosen[next_idx] = frame.reformat(
                    width=target_size, height=target_size, format="rgb24"
                ).to_image()
                next_idx += 1
            last_image = frame.reformat(
                width=target_size, height=target_size, format="rgb24"
            ).to_image()
            if next_idx >= len(times_sec):
                break

        for i in range(len(times_sec)):
            if chosen[i] is None:
                if last_image is None:
                    raise RuntimeError(f"no decodable frames in {video_path}")
                chosen[i] = last_image
        return chosen  # type: ignore[return-value]
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass
        if use_alarm:
            signal.alarm(0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)


def _caption_pair(cap: dict) -> tuple[str, str]:
    """Extract (T_vi, T_vv) from a captions-JSON entry, accepting legacy aliases."""
    vi = (cap.get("view_invariant_caption") or cap.get("action_caption") or "").strip()
    vv = (cap.get("view_variant_caption") or cap.get("context_caption") or "").strip()
    return vi, vv


class PRISMVideoDataset(Dataset):
    """Yields per-segment frames + valid_len + (T_vi, T_vv) captions."""

    def __init__(self, config: PRISMDataConfig, seed: int = 42, training: bool = True):
        self.config = config
        self.training = training
        self._base_seed = seed

        with open(config.split_json) as f:
            split: list[dict] = json.load(f)
        with open(config.captions_json) as f:
            captions: dict[str, dict] = json.load(f)

        items: list[dict] = []
        skipped = 0
        for row in split:
            cap = captions.get(row["annotation_id"])
            if cap is None or cap.get("parse_error"):
                skipped += 1
                continue
            vi, vv = _caption_pair(cap)
            if not vi or not vv:
                skipped += 1
                continue
            items.append({**row, "caption_vi": vi, "caption_vv": vv})

        self.items = items
        logger.info(
            f"PRISMVideoDataset: kept {len(items)} / {len(split)} segments "
            f"(skipped {skipped}); training={training}"
        )

    def __len__(self) -> int:
        return len(self.items)

    def _pick_window(self, start: float, end: float, idx: int) -> tuple[float, float]:
        clip_dur = max(0.0, end - start)
        max_dur = self.config.max_clip_sec
        if clip_dur <= max_dur:
            return start, end
        if not self.training:
            mid = (start + end) / 2.0
            return mid - max_dur / 2.0, mid + max_dur / 2.0
        offset = random.Random(self._base_seed + idx).uniform(0.0, clip_dur - max_dur)
        return start + offset, start + offset + max_dur

    def _try_one(self, idx: int) -> dict | None:
        item = self.items[idx]
        vp = item.get("video_path") or str(
            Path(self.config.video_root) / f"{item['video_uid']}.mp4"
        )
        win_start, win_end = self._pick_window(
            float(item["start_sec"]), float(item["end_sec"]), idx
        )
        win_dur = max(1e-3, win_end - win_start)
        interval = 1.0 / self.config.fps
        t_eff = min(self.config.t_max, max(1, int(math.ceil(win_dur * self.config.fps))))
        # frame timestamps at window-interior midpoints, capped to win_end
        times = [min(win_end - 1e-3, win_start + (k + 0.5) * interval) for k in range(t_eff)]

        try:
            frames = _decode_at_times(vp, times, self.config.frame_size)
        except Exception as e:
            logger.warning(f"decode failed idx={idx} aid={item.get('annotation_id')}: {e}")
            return None

        return {
            "frames": frames,
            "valid_len": t_eff,
            "caption_vi": item["caption_vi"],
            "caption_vv": item["caption_vv"],
            "annotation_id": item["annotation_id"],
        }

    def __getitem__(self, idx: int) -> dict:
        rng = random.Random(self._base_seed + idx + 17)
        for _ in range(4):
            out = self._try_one(idx)
            if out is not None:
                return out
            idx = rng.randrange(len(self.items))
        logger.error("4 consecutive decode failures → blank sample.")
        blank = Image.new("RGB", (self.config.frame_size, self.config.frame_size), 0)
        # valid_len=1 (not 0) so the causal encoder always has ≥1 valid token.
        return {
            "frames": [blank],
            "valid_len": 1,
            "caption_vi": "",
            "caption_vv": "",
            "annotation_id": "BLANK",
        }
