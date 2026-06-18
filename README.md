# PRISM

**Predictive Recomposition via Semantic Latent Decomposition for View-invariant Video Representation Learning**

PRISM learns video representations that stay consistent across egocentric and
exocentric viewpoints. Existing methods encode a video as one embedding, where
*view-invariant* (the action) and *view-variant* (the viewpoint/scene) semantics
entangle under co-occurrence. PRISM instead **decomposes** each video into a
view-invariant stream `z_vi` and a view-variant stream `z_vv`, then **recomposes**
the `z_vi` of one clip with the `z_vv` of another and aligns it to the matching
recomposed *language* description. Cross-composition breaks each clip's natural
co-occurrence, so any leakage between the two factors is exposed and penalized - 
yielding a clean decomposition. PRISM's decomposed view-invariant representation `z_vi`
achieves state-of-the-art results on EgoExo4D, EgoExoLearn, AE2 - proving its effectiveness.

<p align="center">
  <img src="blobs/method.png" width="100%">
</p>

<p align="center"><em>PRISM learns to decompose videos into view-invariant (V-I) and view-variant
(V-V) latent streams by cross-composing them across videos, and aligns the resulting
compositional latent with recombined language semantics. A self-predictive temporal
objective further internalizes fine-grained temporal dynamics.</em></p>

At inference, a clip embedding is the L2-normalized mean of `z_vi` over the clip's frames.

## Install

The project uses [`uv`](https://docs.astral.sh/uv/); the environment is created
and synced automatically on the first `uv run`.

```bash
uv sync                  # core (training + inference)
uv sync --extra serve    # + vLLM, only to host the recomposition LLM
```

The frozen backbones (`google/siglip2-so400m-patch14-384`,
`Qwen/Qwen3-Embedding-0.6B`) download from the Hugging Face Hub on first use.

## Pretrained Checkpoint

Cross-view alignment on **EgoExo4D** (Retrieval R@5):

| Method | ego→exo | exo→ego | avg | ckpt |
|---|:--:|:--:|:--:|:--:|
| SigLIP2 | 35.1 | 19.7 | 27.4 | |
| ViewpointRosetta *(prior SoTA)* | 58.1 | 47.2 | 52.7 | |
| **PRISM** | **75.9** | **50.3** | **63.1** | [link]() |


## Inference

```python
# uv run python
from prism import PRISMModel

model = PRISMModel.from_pretrained("path/to/prism-weights").eval().cuda()
emb = model.encode(pixel_values, valid_mask)   # (B, 512), L2-normalized
```

Encode a manifest of clips to `features.npz`:

```bash
CHECKPOINT_DIR=path/to/prism-weights \
MANIFEST_JSON=clips.json \
VIDEO_ROOT=/path/to/videos \
OUTPUT_PATH=features.npz \
bash scripts/encode.sh
```

`clips.json` is a list of clips; `features.npz` holds `features (N, 512)`,
`item_ids (N,)`, `success_mask (N,)`:

```json
[{"item_id": "c0", "video_uid": "vid123", "start_sec": 0.0, "end_sec": 8.0}]
```

## Training

Reproduces the released checkpoint (SigLIP2-so400m / Qwen3-Embedding-0.6B,
6 epochs, batch 4 × 7 GPUs, constant-warmup lr 7e-5, EMA 0.998).

**1. Inputs.** Per-clip captions are a *provided* input: a JSON mapping each
segment's `annotation_id` to its view-invariant (`T_vi`) and view-variant
(`T_vv`) descriptions. `action_caption` / `context_caption` are accepted as
aliases.

```json
{
  "<annotation_id>": {
    "view_invariant_caption": "a person slices an onion with a chef's knife",
    "view_variant_caption":   "first-person view in a home kitchen, overhead light"
  }
}
```

The split JSON is a list of segments with `annotation_id`, `video_uid` (or
`video_path`), `start_sec`, `end_sec`.

**2. Serve the recomposition LLM** (on its own GPU):

```bash
COMPOSE_GPUS=7 bash scripts/serve_composer.sh        # vLLM @ 127.0.0.1:8765
```

**3. Train:**

```bash
SPLIT_JSON=splits/train.json \
CAPTIONS_JSON=captions.json \
VIDEO_ROOT=/path/to/videos \
OUTPUT_DIR=./prism_run \
NUM_GPUS=7 TRAIN_GPUS=0,1,2,3,4,5,6 \
COMPOSE_API_KEY=EMPTY \
bash scripts/train.sh
```

All paths, the composer endpoint, and the API key are set as environment
variables (never hard-coded). The final weights-only checkpoint is written to
`OUTPUT_DIR/final`.
