"""audio-analyze — Hermes Agent plugin for audio analysis via multimodal LLMs.

Mirrors the ergonomics of the built-in ``vision_analyze`` tool:

* Accepts an HTTP(S) URL, a local file path, or a ``data:`` URL.
* If the active model supports audio natively, the bytes are attached to the
  tool result and the main model hears the clip itself on its next turn.
* Otherwise the clip is sent to an auxiliary audio-capable multimodal model
  (Plexus by default) that returns a text transcription/analysis.

Entry point: ``register(ctx)`` registers the ``audio_analyze`` tool.
"""
from __future__ import annotations

import logging

from .schemas import AUDIO_ANALYZE_SCHEMA
from .tools import audio_analyze_handler, check_audio_requirements

logger = logging.getLogger("hermes.plugins.audio-analyze")


def register(ctx) -> None:
    """Called by the Hermes plugin loader. Registers the audio_analyze tool."""
    ctx.register_tool(
        name="audio_analyze",
        toolset="audio-analyze",
        schema=AUDIO_ANALYZE_SCHEMA,
        handler=audio_analyze_handler,
        check_fn=check_audio_requirements,
        requires_env=[],
        is_async=True,
        description="Analyze audio with a multimodal model",
        emoji="🎧",
    )
    logger.info("audio-analyze plugin registered")
