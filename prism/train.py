"""PRISM training entry (HuggingFace Trainer).

Per step:
  1. The dataloader yields per-clip frames + valid_mask + (T_vi, T_vv) captions.
  2. ``compute_loss`` does cross-pairing (view-variant from clip i, view-invariant
     from clip i+1), recomposes the matching caption via the online composer,
     tokenizes it, and forwards through ``PRISMModel``.
  3. ``loss = λ_decomp · L_decomp + λ_temp · 0.5(L_temp_vi + L_temp_vv)``.

The composer server must be reachable at ``--base_url`` (see
``scripts/serve_composer.sh``). Launch training with ``scripts/train.sh``.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
import transformers
from transformers import (
    AutoImageProcessor,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainerCallback,
    TrainingArguments as HfTrainingArguments,
)

from .data import Composer, ComposerConfig, PRISMCollator, PRISMDataConfig, PRISMVideoDataset
from .model import PRISMConfig, PRISMModel

logger = logging.getLogger(__name__)


@dataclass
class ModelArguments:
    vision_backbone_name: str = field(default="google/siglip2-so400m-patch14-384")
    text_backbone_name: str = field(default="Qwen/Qwen3-Embedding-0.6B")
    d_z: int = field(default=512)
    qformer_depth: int = field(default=4)
    temporal_depth: int = field(default=12)
    predictor_depth: int = field(default=4)
    num_heads: int = field(default=8)
    mlp_ratio: float = field(default=4.0)
    max_frames: int = field(default=128)
    logit_scale_init: float = field(default=2.6592)
    lambda_decomp: float = field(default=1.0)
    lambda_temp: float = field(default=0.5)
    infonce_all_gather: bool = field(default=True)
    sliding_shift_aug: bool = field(default=True)
    use_ema: bool = field(default=True)
    ema_decay: float = field(default=0.998)


@dataclass
class DataArguments:
    split_json: str = field(default="")
    captions_json: str = field(default="")
    video_root: str = field(default="")
    fps: float = field(default=4.0)
    max_clip_sec: float = field(default=32.0)
    t_max: int = field(default=128)
    frame_size: int = field(default=384)
    text_max_length: int = field(default=128)


@dataclass
class ComposeArguments:
    base_url: str = field(default="http://127.0.0.1:8765/v1")
    api_key: str = field(default="EMPTY")
    compose_model: str = field(default="Qwen/Qwen3-1.7B")
    compose_temperature: float = field(default=0.7)
    compose_top_p: float = field(default=0.9)
    compose_max_tokens: int = field(default=192)
    compose_timeout_sec: float = field(default=60.0)
    compose_cache_dir: str = field(default="")


@dataclass
class TrainingArguments(HfTrainingArguments):
    output_dir: str = field(default="./prism_run")
    num_train_epochs: float = field(default=6.0)
    per_device_train_batch_size: int = field(default=4)
    learning_rate: float = field(default=7e-5)
    lr_scheduler_type: str = field(default="constant_with_warmup")
    warmup_ratio: float = field(default=0.1)
    weight_decay: float = field(default=0.01)
    max_grad_norm: float = field(default=1.0)
    logging_steps: int = field(default=10)
    save_steps: int = field(default=500)
    save_total_limit: int = field(default=2)
    eval_strategy: str = field(default="no")
    bf16: bool = field(default=True)
    dataloader_num_workers: int = field(default=4)
    remove_unused_columns: bool = field(default=False)
    report_to: list[str] = field(default_factory=list)
    run_name: str = field(default="prism")
    seed: int = field(default=42)
    label_names: list[str] = field(default_factory=list)


class EMAUpdateCallback(TrainerCallback):
    """Step the EMA target encoder θ̄ after every optimizer step."""

    def on_step_end(self, args, state, control, **kwargs):
        model = kwargs.get("model")
        if model is None:
            return
        underlying = model.module if hasattr(model, "module") else model
        if getattr(underlying.config, "use_ema", False):
            underlying.update_ema()


class PRISMTrainer(Trainer):
    def __init__(self, composer: Composer, text_tokenizer, text_max_length: int, **kwargs):
        super().__init__(**kwargs)
        self.composer = composer
        self.text_tokenizer = text_tokenizer
        self.text_max_length = text_max_length

    def _align_special_tokens(self):
        # PRISM is not a generative LM — skip HF Trainer 5.x tokenizer alignment.
        return

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        device = inputs["pixel_values"].device
        vi, vv = inputs["captions_vi"], inputs["captions_vv"]
        B = len(vi)

        # Cross-pairing target text — must match PRISMModel.forward's batch shift:
        # view-variant comes from clip i, view-invariant from clip (i+1) % B, so
        # the recomposed caption is compose(T_vi^{i+1}, T_vv^i).
        pair_vi = [vi[(i + 1) % B] for i in range(B)]
        pair_vv = [vv[i] for i in range(B)]
        composed, valid = self.composer.compose_batch(pair_vi, pair_vv)

        tok = self.text_tokenizer(
            composed, padding="max_length", truncation=True,
            max_length=self.text_max_length, return_tensors="pt",
        )
        out = model(
            pixel_values=inputs["pixel_values"],
            valid_mask=inputs["valid_mask"],
            composed_input_ids=tok["input_ids"].to(device),
            composed_attention_mask=tok["attention_mask"].to(device),
            valid_pair_mask=torch.tensor(valid, dtype=torch.bool, device=device),
        )
        self.log({
            "loss_decomp": float(out.loss_decomp.detach().cpu()),
            "loss_temp_vi": float(out.loss_temp_vi.detach().cpu()),
            "loss_temp_vv": float(out.loss_temp_vv.detach().cpu()),
            "n_valid_pairs": int(out.n_valid_pairs),
        })
        return (out.loss, out) if return_outputs else out.loss


def main() -> int:
    parser = HfArgumentParser((ModelArguments, DataArguments, ComposeArguments, TrainingArguments))
    model_args, data_args, compose_args, training_args = parser.parse_args_into_dataclasses()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    transformers.set_seed(training_args.seed)
    torch.multiprocessing.set_sharing_strategy("file_system")
    Path(training_args.output_dir).mkdir(parents=True, exist_ok=True)
    is_main = training_args.local_rank in (0, -1)

    # ---- Model ----
    config = PRISMConfig(
        vision_backbone_name=model_args.vision_backbone_name,
        text_backbone_name=model_args.text_backbone_name,
        d_z=model_args.d_z,
        qformer_depth=model_args.qformer_depth,
        temporal_depth=model_args.temporal_depth,
        predictor_depth=model_args.predictor_depth,
        num_heads=model_args.num_heads,
        mlp_ratio=model_args.mlp_ratio,
        max_frames=model_args.max_frames,
        logit_scale_init=model_args.logit_scale_init,
        lambda_decomp=model_args.lambda_decomp,
        lambda_temp=model_args.lambda_temp,
        infonce_all_gather=model_args.infonce_all_gather,
        sliding_shift_aug=model_args.sliding_shift_aug,
        use_ema=model_args.use_ema,
        ema_decay=model_args.ema_decay,
    )
    model = PRISMModel(config)
    if is_main:
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"vision={config.vision_backbone_name} text={config.text_backbone_name}")
        logger.info(f"trainable params: {n_train / 1e6:.1f}M")

    # ---- Processors ----
    image_processor = AutoImageProcessor.from_pretrained(model_args.vision_backbone_name)
    text_tokenizer = AutoTokenizer.from_pretrained(model_args.text_backbone_name, padding_side="right")

    # ---- Data ----
    data_cfg = PRISMDataConfig(
        split_json=data_args.split_json,
        captions_json=data_args.captions_json,
        video_root=data_args.video_root,
        fps=data_args.fps,
        max_clip_sec=data_args.max_clip_sec,
        t_max=data_args.t_max,
        frame_size=data_args.frame_size,
        text_max_length=data_args.text_max_length,
    )
    train_ds = PRISMVideoDataset(data_cfg, seed=training_args.seed, training=True)
    collator = PRISMCollator(
        image_processor=image_processor, t_max=data_args.t_max, frame_size=data_args.frame_size
    )

    # ---- Composer ----
    composer = Composer(ComposerConfig(
        base_url=compose_args.base_url,
        api_key=compose_args.api_key,
        model=compose_args.compose_model,
        temperature=compose_args.compose_temperature,
        top_p=compose_args.compose_top_p,
        max_tokens=compose_args.compose_max_tokens,
        timeout_sec=compose_args.compose_timeout_sec,
        cache_dir=compose_args.compose_cache_dir,
        seed=training_args.seed,
    ))

    callbacks = [EMAUpdateCallback()] if model_args.use_ema else []
    trainer = PRISMTrainer(
        composer=composer,
        text_tokenizer=text_tokenizer,
        text_max_length=data_args.text_max_length,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
        callbacks=callbacks,
    )

    trainer.train()

    if is_main:
        final_dir = Path(training_args.output_dir) / "final"
        trainer.save_model(str(final_dir))  # weights-only (frozen backbones excluded)
        logger.info(f"Saved final checkpoint → {final_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
