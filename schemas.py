"""Tool schema for the audio-analyze plugin.

Mirrors the shape and tone of the built-in ``vision_analyze`` schema so the
agent treats audio loading the same way it treats image loading.
"""
from __future__ import annotations

AUDIO_ANALYZE_SCHEMA = {
    "name": "audio_analyze",
    "description": (
        "Load an audio file (or streamable URL) so you can hear it. Accepts a "
        "URL, local file path, or data: URL. If the active model has native "
        "audio, the audio is attached to your context and you transcribe/"
        "analyze it yourself on the next turn; otherwise falls back to an "
        "auxiliary audio-capable multimodal model that returns a text "
        "analysis."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "audio_url": {
                "type": "string",
                "description": (
                    "Audio URL (http/https), local file path, or data: URL "
                    "to load."
                ),
            },
            "question": {
                "type": "string",
                "description": (
                    "Optional specific question/instruction about the audio "
                    "(e.g. 'transcribe verbatim', 'genre and mood in 2 "
                    "sentences', 'BPM and key estimate'). If omitted, returns "
                    "a general description of what is heard."
                ),
            },
            "prompt_profile": {
                "type": "string",
                "description": (
                    "Optional analysis profile. 'music' (default) — genre/"
                    "instruments/production/mood. 'ivr' — phone-tree/call "
                    "forensics (timestamps, menu prompts, silence regions, "
                    "hold music, DTMF tones, transfers). "
                    "Unknown values coerce to 'music'."
                ),
            },
        },
        "required": ["audio_url"],
    },
}
