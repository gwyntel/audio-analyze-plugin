"""Register the audio_analyze tool with Hermes Agent."""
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
        description="Analyze audio with MiMo-V2.6-Pro on NeuralWatt",
        emoji="🎧",
    )
    logger.info("audio-analyze plugin registered")
