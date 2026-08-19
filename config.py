"""Configuration for the audio-analyze plugin.

Reads settings from ``plugins.entries.audio-analyze`` in ``~/.hermes/config.yaml``.
Lazily loads Hermes' .env *before* resolving ``${VAR}`` references, because
plugin modules can be imported before dotenv is loaded at startup.
"""
from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger("hermes.plugins.audio-analyze")

DEFAULT_BASE_URL = "https://plexus.nebulosa-bass.ts.net/v1"
DEFAULT_MODEL = "gemini-3.7-flash"
DEFAULT_API_SHAPE = "gemini"  # "gemini" (native passthrough) or "chat_completions"
DEFAULT_TIMEOUT_SECONDS = 600
DEFAULT_MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB
DEFAULT_THINKING_BUDGET = 16_384
# temp 1.0 per Gemini deployment guide — low temp collapses the
# multimodal head into training-data regurgitation (proven: with no
# audio attached, temp 0.1 happily "identified" a plausible song
# instead of failing). Never below ~0.6 for audio analysis.
DEFAULT_TEMPERATURE = 1.0
# "auto": transcode any non-WAV/FLAC source to 16 kHz mono WAV via ffmpeg
# when available (canonical safe container — ogg/opus decodes have silently
# produced garbage + hallucinated "analysis" before; mirrors the old
# Gemini CLI ffmpeg pipeline). "always": transcode everything. "off": raw.
DEFAULT_CONVERT_MODE = "auto"

# Fallback ladder: provider legs tried in order via Plexus raw passthrough.
# Each leg is a Plexus raw route name. The plugin builds the appropriate
# payload shape per leg type (gemini-native vs openrouter chat completions).
# Verified 2026-08-19: all three legs successfully processed audio.
DEFAULT_PROVIDERS = ["geminifree0", "geminifree1", "openrouter"]
DEFAULT_OPENROUTER_MODEL = "google/gemini-3.7-flash"
# When True, the handler verifies that the response usage metadata confirms
# audio tokens were actually consumed. A model that receives no audio will
# confidently hallucinate, so this guard detects silent audio drops.
DEFAULT_REQUIRE_AUDIO_MODALITY = True

_ENV_REF_PATTERN = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_dotenv_loaded = False
_dotenv_lock = threading.Lock()


def _load_dotenv_once() -> None:
    """Load ~/.hermes/.env lazily, exactly once, before env-ref resolution."""
    global _dotenv_loaded
    if _dotenv_loaded:
        return

    with _dotenv_lock:
        if _dotenv_loaded:
            return

        try:
            from hermes_cli.env_loader import load_hermes_dotenv

            load_hermes_dotenv()
        except Exception:
            try:
                from dotenv import load_dotenv

                env_path = os.path.join(os.path.expanduser("~/.hermes"), ".env")
                if os.path.exists(env_path):
                    load_dotenv(env_path, override=False)
            except Exception as exc:
                logger.debug("audio-analyze: .env lazy-load skipped: %s", exc)

        _dotenv_loaded = True


def _resolve_env_ref(value: Any, default: Any = None) -> Any:
    """Resolve exact ``${VAR}`` config values against ``os.environ``."""
    if value is None:
        return default
    if isinstance(value, str):
        match = _ENV_REF_PATTERN.match(value.strip())
        if match:
            return os.getenv(match.group(1), "")
    return value


@dataclass
class AudioAnalyzeConfig:
    """Parsed configuration for the audio-analyze plugin."""

    base_url: str = DEFAULT_BASE_URL
    api_key: str = ""
    model: str = DEFAULT_MODEL
    api_shape: str = DEFAULT_API_SHAPE
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    max_audio_bytes: int = DEFAULT_MAX_AUDIO_BYTES
    thinking_budget: int = DEFAULT_THINKING_BUDGET
    temperature: float = DEFAULT_TEMPERATURE
    prediction: str = ""
    convert_mode: str = DEFAULT_CONVERT_MODE
    # Prompt profile: "" (per call), or a static default that applies unless a
    # call passes `prompt_profile`. Valid values: music | ivr. Unknown values
    # silently coerce to music (matches _select_wrapper behavior).
    prompt_profile: str = ""
    providers: list = None  # type: ignore[assignment]
    openrouter_model: str = DEFAULT_OPENROUTER_MODEL
    require_audio_modality: bool = DEFAULT_REQUIRE_AUDIO_MODALITY

    def __post_init__(self):
        if self.providers is None:
            self.providers = list(DEFAULT_PROVIDERS)

    @classmethod
    def from_dict(cls, raw: Optional[Dict[str, Any]]) -> "AudioAnalyzeConfig":
        _load_dotenv_once()
        raw = raw or {}

        def get(key: str, default: Any) -> Any:
            return _resolve_env_ref(raw.get(key, default), default)

        base_url = str(get("base_url", DEFAULT_BASE_URL)).rstrip("/")
        api_key = str(get("api_key", os.getenv("PLEXUS_API_KEY", "")) or "")
        model = str(get("model", DEFAULT_MODEL))
        api_shape = str(get("api_shape", DEFAULT_API_SHAPE)).strip().lower()

        try:
            timeout_seconds = int(get("timeout_seconds", DEFAULT_TIMEOUT_SECONDS))
        except (TypeError, ValueError):
            timeout_seconds = DEFAULT_TIMEOUT_SECONDS

        try:
            max_audio_bytes = int(get("max_audio_bytes", DEFAULT_MAX_AUDIO_BYTES))
        except (TypeError, ValueError):
            max_audio_bytes = DEFAULT_MAX_AUDIO_BYTES

        try:
            thinking_budget = int(get("thinking_budget", DEFAULT_THINKING_BUDGET))
        except (TypeError, ValueError):
            thinking_budget = DEFAULT_THINKING_BUDGET

        try:
            temperature = float(get("temperature", DEFAULT_TEMPERATURE))
        except (TypeError, ValueError):
            temperature = DEFAULT_TEMPERATURE

        prediction = str(get("prediction", "") or "").strip()

        convert_mode = str(get("convert_mode", DEFAULT_CONVERT_MODE)).strip().lower()
        if convert_mode not in ("auto", "always", "off"):
            convert_mode = DEFAULT_CONVERT_MODE

        providers_raw = raw.get("providers", None)
        if isinstance(providers_raw, (list, tuple)) and providers_raw:
            providers = [str(p).strip() for p in providers_raw if str(p).strip()]
        else:
            providers = None  # __post_init__ applies the default ladder

        openrouter_model = str(
            get("openrouter_model", DEFAULT_OPENROUTER_MODEL) or DEFAULT_OPENROUTER_MODEL
        )

        require_audio_modality_raw = raw.get(
            "require_audio_modality", DEFAULT_REQUIRE_AUDIO_MODALITY
        )
        if isinstance(require_audio_modality_raw, str):
            require_audio_modality = require_audio_modality_raw.strip().lower() not in (
                "false", "0", "no", "off",
            )
        else:
            require_audio_modality = bool(require_audio_modality_raw)

        prompt_profile = str(get("prompt_profile", "") or "").strip().lower()

        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model,
            api_shape=api_shape,
            timeout_seconds=max(5, timeout_seconds),
            max_audio_bytes=max(1, max_audio_bytes),
            thinking_budget=thinking_budget,
            temperature=temperature,
            prediction=prediction,
            convert_mode=convert_mode,
            prompt_profile=prompt_profile,
            providers=providers,  # None → __post_init__ applies the default ladder
            openrouter_model=openrouter_model,
            require_audio_modality=require_audio_modality,
        )

    @classmethod
    def load(cls) -> "AudioAnalyzeConfig":
        """Load config from ~/.hermes/config.yaml -> plugins.entries.audio-analyze."""
        try:
            from hermes_cli.config import load_config

            cfg = load_config() or {}
            plugins_cfg = cfg.get("plugins", {}) or {}
            entries = plugins_cfg.get("entries", {}) if isinstance(plugins_cfg, dict) else {}
            raw = entries.get("audio-analyze", {}) if isinstance(entries, dict) else {}
            return cls.from_dict(raw if isinstance(raw, dict) else {})
        except Exception as exc:
            logger.debug("audio-analyze config load fallback to defaults: %s", exc)
            return cls.from_dict({})


_cached_config: Optional[AudioAnalyzeConfig] = None
_config_lock = threading.Lock()


def get_config() -> AudioAnalyzeConfig:
    """Return cached config, loading on first call."""
    global _cached_config
    with _config_lock:
        if _cached_config is None:
            _cached_config = AudioAnalyzeConfig.load()
        return _cached_config


def reload_config() -> AudioAnalyzeConfig:
    """Force a config reload (useful after config changes)."""
    global _cached_config
    with _config_lock:
        _cached_config = AudioAnalyzeConfig.load()
        return _cached_config
