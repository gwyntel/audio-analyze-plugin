"""Hermes schema for audio_analyze."""

AUDIO_ANALYZE_SCHEMA = {
    "name": "audio_analyze",
    "description": (
        "Transcode audio locally to 48 kHz stereo WAV and send it through Plexus "
        "to NeuralWatt MiMo-V2.6-Pro for text analysis. Use only audio you are "
        "authorized to share. Single clip, up to 25 MiB after conversion "
        "(about 2 minutes 16 seconds). Longer clips must be trimmed first."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "audio_url": {
                "type": "string",
                "description": "Local path, HTTP(S) URL, or base64 audio data URL.",
            },
            "question": {
                "type": "string",
                "description": "Optional question or instruction about the clip.",
            },
            "prompt_profile": {
                "type": "string",
                "description": (
                    "music (default): genre, instrumentation, production and mood; "
                    "ivr: call timeline and menu structure; meeting: timestamped "
                    "transcript with speaker labels."
                ),
            },
        },
        "required": ["audio_url"],
    },
}
