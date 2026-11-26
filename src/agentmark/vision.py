"""Vision helpers — camera frames for the reality loop.

The device agent can "see": tools like DESCRIBE_SCENE (``send_single_frame``)
and ``take_photo`` make the agent ask its client for a camera frame, then the
agent describes what it sees. To test that end-to-end, Agentmark has to play the
client's camera — send a real JPEG frame when the agent asks for one.

This module only produces/normalizes the **image content** (JPEG bytes). The wire
format (how a frame is framed into the agent's protocol) lives in the transport
(``voice_transport.image_message``), exactly like audio.

The agent accepts **JPEG only** (see host input handler), so
``load_frame`` normalizes anything else to JPEG. Pillow is an optional dependency
(the ``[voice]`` extra); an already-JPEG file loads without it.
"""

from __future__ import annotations

import io
import os
from typing import Optional, Tuple

__all__ = ["dummy_frame", "load_frame", "is_jpeg"]


def is_jpeg(data: bytes) -> bool:
    """True if ``data`` starts with the JPEG SOI marker (``FF D8 FF``)."""
    return len(data) >= 3 and data[0] == 0xFF and data[1] == 0xD8 and data[2] == 0xFF


def _require_pil():
    try:
        from PIL import Image, ImageDraw  # noqa: F401
        return Image, ImageDraw
    except ImportError as e:  # pragma: no cover - only when extra missing
        raise ImportError(
            "image support needs Pillow — install the voice extra: "
            "pip install -e '.[voice]'"
        ) from e


def dummy_frame(label: str = "AGENTMARK TEST FRAME",
                size: Tuple[int, int] = (640, 480),
                bg: Tuple[int, int, int] = (28, 40, 74),
                quality: int = 85) -> bytes:
    """A synthetic JPEG camera frame with a caption and a couple of shapes, so a
    vision agent has something concrete to describe (and the label proves the
    frame under test is the one that reached the agent). Returns JPEG bytes."""
    Image, ImageDraw = _require_pil()
    img = Image.new("RGB", size, bg)
    d = ImageDraw.Draw(img)
    # A yellow square and a green circle — simple, describable content.
    d.rectangle([90, 150, 290, 350], outline=(240, 210, 40), width=6)
    d.ellipse([360, 150, 560, 350], outline=(70, 220, 120), width=6)
    d.text((20, 20), label, fill=(240, 240, 240))
    d.text((20, size[1] - 30), f"{size[0]}x{size[1]}", fill=(150, 160, 190))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def load_frame(path: str, *, max_side: Optional[int] = 1024,
               quality: int = 85) -> bytes:
    """Read an image file and return JPEG bytes the agent will accept.

    An already-JPEG file is returned as-is (no Pillow needed) unless it must be
    downscaled. Any other format (PNG, etc.) is converted to JPEG via Pillow."""
    with open(path, "rb") as f:
        raw = f.read()
    if is_jpeg(raw) and not max_side:
        return raw
    if is_jpeg(raw):
        # JPEG but we may want to bound its size; only touch it if Pillow is here.
        try:
            Image, _ = _require_pil()
        except ImportError:
            return raw
    else:
        Image, _ = _require_pil()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    if max_side and max(img.size) > max_side:
        scale = max_side / max(img.size)
        img = img.resize((max(1, int(img.size[0] * scale)),
                          max(1, int(img.size[1] * scale))))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()
