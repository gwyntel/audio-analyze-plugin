"""Profile-local configuration for audio_analyze."""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

MODEL = "mimo-v2.6-pro"
ROUTE = f"direct/neuralwatt/{MODEL}"
MAX_WAV_BYTES = 25 * 1024 * 1024  # NeuralWatt's decoded audio limit, not the JSON size.


def _setting(raw: dict, key: str, default):
    value = raw.get(key, default)
    if isinstance(value, str) and (ref := re.fullmatch(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", value.strip())):
        return os.getenv(ref[1], "")
    return value


@dataclass
class AudioAnalyzeConfig:
    base_url: str
    api_key: str = field(default="", repr=False)
    max_audio_bytes: int = 100 * 1024 * 1024  # Source cap, before decoding.
    timeout_seconds: int = 600
    meeting_max_output_tokens: int = 16384
    prompt_profile: str = ""
    prediction: str = ""
    temperature: float = 1.0

    @classmethod
    def from_dict(cls, raw: dict, providers: tuple | list = ()) -> AudioAnalyzeConfig:
        base = _setting(raw, "base_url", os.getenv("PLEXUS_BASE_URL"))
        if not base:
            matches = [p for p in providers if p.get("name") == "Plexus Gateway"]
            if len(matches) != 1:
                raise ValueError("Set audio-analyze.base_url or PLEXUS_BASE_URL")
            base = _setting(matches[0], "base_url", "")
        base = str(base).strip().rstrip("/")
        if not base.startswith("https://"):
            raise ValueError("Expected an HTTPS Plexus base URL")
        defaults = cls(base_url=base.removesuffix("/v1") + "/v1")

        def get(key):
            return _setting(raw, key, getattr(defaults, key))

        return cls(
            base_url=defaults.base_url,
            api_key=str(_setting(raw, "api_key", os.getenv("PLEXUS_API_KEY", "")) or "").strip(),
            max_audio_bytes=max(1, int(get("max_audio_bytes"))),
            timeout_seconds=max(5, int(get("timeout_seconds"))),
            meeting_max_output_tokens=max(1, int(get("meeting_max_output_tokens"))),
            prompt_profile=str(get("prompt_profile") or "").strip().lower(),
            prediction=str(get("prediction") or "").strip(),
            temperature=float(get("temperature")),
        )

    @classmethod
    def load(cls) -> AudioAnalyzeConfig:
        from hermes_cli.config import load_config
        from hermes_cli.env_loader import load_hermes_dotenv

        load_hermes_dotenv()
        profile = load_config()
        entries = profile.get("plugins", {}).get("entries", {})
        return cls.from_dict(entries.get("audio-analyze") or {}, profile.get("custom_providers") or [])


@lru_cache(maxsize=1)
def get_config() -> AudioAnalyzeConfig:
    return AudioAnalyzeConfig.load()


def reload_config() -> AudioAnalyzeConfig:
    get_config.cache_clear()
    return get_config()
