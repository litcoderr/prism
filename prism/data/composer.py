"""Online recomposition composer.

Fuses a (view-invariant ``T_vi``, view-variant ``T_vv``) caption pair into one
natural sentence describing a single clip — the language-space stand-in for the
recomposed visual latent (paper §3.2). ``T_vi`` is the "what" (action, hands,
tools, target), ``T_vv`` is the "where/how" (viewpoint, scene, lighting); the
fusion keeps every action detail and uses the context only as scene framing.

Backed by an OpenAI-compatible endpoint exposed by ``vllm serve`` (see
``scripts/serve_composer.sh``), with a deterministic on-disk cache keyed by
``sha1(T_vi || T_vv)`` so each pair is composed once across epochs/ranks. The
training and serving processes do not share GPUs.

``api_key`` is supplied at the bash level (``"EMPTY"`` for a local server).
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Prompt + output parsing
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You fuse two short captions into one natural sentence describing a single "
    "short video clip. The first input describes the ACTION (what the agent is "
    "doing). The second describes the CONTEXT (camera viewpoint and scene). "
    "Combine them so the result reads as one clip, preserves every concrete "
    "detail of the action verbatim in meaning, and uses the context only as the "
    "scene/framing. Reply with the fused sentence only."
)

_USER_TEMPLATE = """\
ACTION (preserve all concrete details — verb, hands, tools, target objects):
{action}

CONTEXT (use as the scene and camera framing only):
{context}

Write ONE sentence describing a single video clip. Hard rules:
- Keep every action detail (hands, tools, targets, hand-tool-target relation).
- Use the context to frame the scene ("First-person view of a lab...",
  "In a kitchen with a sink and stove, ...") but do NOT add new actions
  or new tools beyond what the action already names.
- Do NOT mention "action caption", "context caption", "scene", "view",
  "clip", or any meta words about the inputs.
- Output the fused sentence only. No prefix, no quotes, no explanation,
  no markdown, no JSON.
"""

_QUOTE_PAIRS = [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")]
_PREFIX_RE = re.compile(
    r"^\s*(?:fused\s+sentence|composed(?:\s+caption)?|output|answer|result|"
    r"caption|sentence)\s*[:\-]\s*",
    re.IGNORECASE,
)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _parse_output(text: str) -> str:
    """Extract the fused sentence (strip <think> blocks, prefixes, fences, quotes)."""
    body = (text or "").strip()
    if _THINK_RE.search(body):
        body = _THINK_RE.sub("", body, count=1).strip()
    elif "</think>" in body.lower():
        body = body[body.lower().rfind("</think>") + len("</think>"):].strip()
    if body.startswith("```"):
        body = re.sub(r"^```[a-zA-Z]*\s*", "", body)
        body = re.sub(r"```\s*$", "", body).strip()
    body = _PREFIX_RE.sub("", body).strip()
    for line in body.splitlines():
        if line.strip():
            body = line.strip()
            break
    for lq, rq in _QUOTE_PAIRS:
        if body.startswith(lq) and body.endswith(rq) and len(body) >= 2:
            body = body[len(lq):-len(rq)].strip()
            break
    return body


# ---------------------------------------------------------------------------
# Composer
# ---------------------------------------------------------------------------
@dataclass
class ComposerConfig:
    base_url: str = "http://127.0.0.1:8765/v1"
    api_key: str = "EMPTY"
    model: str = "Qwen/Qwen3-1.7B"
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 192
    seed: int = 42
    timeout_sec: float = 60.0
    cache_dir: str = ""           # on-disk compose cache; empty disables caching
    max_workers: int = 32         # per-rank concurrent requests


class Composer:
    """Cached online composer over an OpenAI-compatible vLLM endpoint."""

    def __init__(self, config: ComposerConfig):
        self.config = config
        self.cache_dir = Path(config.cache_dir) if config.cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = None  # lazy (only on a cache miss)

    # -- client (lazy) --
    def _ensure_client(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.api_key,
                timeout=self.config.timeout_sec,
                max_retries=0,  # fail fast; compose_batch enforces its own bound
            )

    # -- disk cache --
    @staticmethod
    def _key(vi: str, vv: str) -> str:
        h = hashlib.sha1()
        h.update(vi.encode("utf-8")); h.update(b"\x00\x01\x00"); h.update(vv.encode("utf-8"))
        return h.hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / key[2:4] / f"{key}.txt"

    def _read_cache(self, key: str) -> str | None:
        if self.cache_dir is None:
            return None
        path = self._cache_path(key)
        try:
            return path.read_text(encoding="utf-8") if path.exists() else None
        except OSError:
            return None

    def _write_cache(self, key: str, value: str) -> None:
        if self.cache_dir is None:
            return
        path = self._cache_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(value, encoding="utf-8")
        os.replace(tmp, path)  # atomic — multi-rank readers never see a partial write

    # -- one request --
    def _compose_one(self, vi: str, vv: str) -> str:
        try:
            resp = self._client.chat.completions.create(
                model=self.config.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": _USER_TEMPLATE.format(action=vi.strip(), context=vv.strip())},
                ],
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                max_tokens=self.config.max_tokens,
                seed=self.config.seed,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return _parse_output(resp.choices[0].message.content or "")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"compose request failed: {e!r}")
            return ""

    def compose_batch(
        self, invariant_texts: list[str], variant_texts: list[str]
    ) -> tuple[list[str], list[bool]]:
        """Recompose ``(T_vi, T_vv)`` pairs → ``(composed_texts, valid_mask)``.

        ``valid_mask[i]`` is False when composition failed (empty output); the
        caller drops that pair from the InfoNCE loss for the step.
        """
        if len(invariant_texts) != len(variant_texts):
            raise ValueError("invariant / variant lengths must match")
        n = len(invariant_texts)
        out: list[str] = [""] * n

        # cache lookup
        misses: list[int] = []
        for i, (vi, vv) in enumerate(zip(invariant_texts, variant_texts)):
            cached = self._read_cache(self._key(vi, vv))
            if cached and cached.strip():
                out[i] = cached
            else:
                misses.append(i)

        # vLLM calls for misses, fanned out across threads with a hard wall-clock
        # bound: a request hung past the timeout must not block the training step
        # (in multi-rank runs that rank would never reach the NCCL collective).
        if misses:
            self._ensure_client()
            hard_timeout = max(self.config.timeout_sec * 1.5, 30.0)
            ex = cf.ThreadPoolExecutor(max_workers=self.config.max_workers)
            fut_to_i = {
                ex.submit(self._compose_one, invariant_texts[i], variant_texts[i]): i
                for i in misses
            }
            try:
                for fut in cf.as_completed(fut_to_i, timeout=hard_timeout):
                    i = fut_to_i[fut]
                    try:
                        out[i] = fut.result()
                    except Exception:  # noqa: BLE001
                        out[i] = ""
            except cf.TimeoutError:
                logger.warning(
                    f"compose_batch hard-timeout ({hard_timeout:.0f}s): "
                    f"{sum(not out[i] for i in misses)} pairs unfinished — abandoning."
                )
            finally:
                ex.shutdown(wait=False, cancel_futures=True)
            for i in misses:
                if out[i].strip():
                    self._write_cache(self._key(invariant_texts[i], variant_texts[i]), out[i])

        valid_mask = [bool(t and t.strip()) for t in out]
        n_fail = valid_mask.count(False)
        if n_fail:
            logger.warning(f"compose_batch: {n_fail}/{n} pairs failed this step.")
        return out, valid_mask
