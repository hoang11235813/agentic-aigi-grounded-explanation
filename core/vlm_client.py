"""Live VLM client (OpenRouter) — the chat_fn injected into LivePerceiver /
LiveGrounder at deploy time. Kept out of the channel modules so they stay
network-free and unit-testable.

Deploy model (validated faithful, 0/60 hard-real over-fire):
    grounding  : qwen/qwen3-vl-235b-a22b-instruct
    perception : qwen/qwen3-vl-32b-instruct (loci routing)
A3B was rejected (16/60 over-fire). reasoning is OFF for both (grounding restraint
does not need thinking; thinking inflates cost/variance).

The key is read from the OPENROUTER_API_KEY env var ONLY — never hardcode it.
"""
from __future__ import annotations

import base64
import io
import json
import os
import threading
import time
import urllib.request
from pathlib import Path

from PIL import Image

ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
GROUND_MODEL = "qwen/qwen3-vl-235b-a22b-instruct"
PERCEPTION_MODEL = "qwen/qwen3-vl-32b-instruct"
MAX_IMG_SIDE = 1280


def _b64(image: Image.Image) -> str:
    if max(image.size) > MAX_IMG_SIDE:
        s = MAX_IMG_SIDE / max(image.size)
        image = image.resize((int(image.width * s), int(image.height * s)))
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode()


def _as_image(image) -> Image.Image:
    if isinstance(image, Image.Image):
        return image
    return Image.open(Path(image))


class OpenRouterVLM:
    """Callable chat_fn: (image, system, user) -> raw content string."""

    def __init__(self, model: str = GROUND_MODEL, max_tokens: int = 2000,
                 reasoning: bool = False, sleep_sec: float = 2.0, retries: int = 6):
        self.model = model
        self.max_tokens = max_tokens
        self.reasoning = reasoning
        self.sleep_sec = sleep_sec
        self.retries = retries
        # cumulative token usage across all calls (thread-safe for --workers)
        self.usage = {"prompt": 0, "completion": 0, "total": 0, "calls": 0}
        self._usage_lock = threading.Lock()

    def __call__(self, image, system: str, user: str) -> str:
        return self.call_images([image], system, user)

    def call_images(self, images, system: str, user: str) -> str:
        """Multi-image call: send images in order (e.g. [full, crop] for dual-input
        grounding with PROMPT_E_CROP), then the text prompt. Single-image is the
        len-1 case so __call__ stays unchanged for existing callers."""
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY not set in environment")
        content = [
            {"type": "image_url",
             "image_url": {"url": f"data:image/jpeg;base64,{_b64(_as_image(im))}"}}
            for im in images
        ]
        content.append({"type": "text", "text": user})
        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "max_tokens": self.max_tokens,
            "temperature": 0,
            "reasoning": {"enabled": self.reasoning},
        }).encode()
        for attempt in range(self.retries):
            req = urllib.request.Request(
                ENDPOINT, data=payload,
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json",
                         "HTTP-Referer": "https://github.com/thesis/aigi",
                         "X-Title": "AIGI faithful-explanation pipeline"},
                method="POST")
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    resp = json.loads(r.read())
                u = resp.get("usage") or {}
                with self._usage_lock:
                    self.usage["prompt"] += int(u.get("prompt_tokens", 0) or 0)
                    self.usage["completion"] += int(u.get("completion_tokens", 0) or 0)
                    self.usage["total"] += int(u.get("total_tokens", 0) or 0)
                    self.usage["calls"] += 1
                time.sleep(self.sleep_sec)
                return (resp["choices"][0]["message"].get("content") or "").strip()
            except Exception:
                if attempt == self.retries - 1:
                    raise
                time.sleep(20 * (attempt + 1))
        return ""
