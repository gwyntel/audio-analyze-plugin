"""audio-analyze handler: load audio, call a multimodal model, return JSON.

Backend is the Plexus OpenAI-compatible spine by default. Two content-part
styles are attempted (mirroring how vision_analyze handles images across
providers):

1. ``{"type": "input_audio", "input_audio": {"data": <b64>, "format": ...}}``
2. ``{"type": "audio_url", "audio_url": {"url": <data-url-or-http-url>}}``

If style 1 errors with HTTP 400, style 2 is retried.

The handler NEVER raises: every path returns a JSON string.
"""
from __future__ import annotations

import base64
import binascii
import json
import logging
import mimetypes
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .config import get_config

logger = logging.getLogger("hermes.plugins.audio-analyze")

# ── Audio format tables ────────────────────────────────────────────────────

_EXT_TO_FORMAT = {
    ".wav": "wav",
    ".mp3": "mp3",
    ".m4a": "m4a",
    ".aac": "m4a",
    ".ogg": "ogg",
    ".oga": "ogg",
    ".flac": "flac",
    ".opus": "opus",
}

_MIME_TO_FORMAT = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/wave": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/mp4": "m4a",
    "audio/x-m4a": "m4a",
    "audio/aac": "m4a",
    "audio/ogg": "ogg",
    "audio/flac": "flac",
    "audio/x-flac": "flac",
    "audio/opus": "opus",
}

_FORMAT_TO_MIME = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "m4a": "audio/mp4",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
    "opus": "audio/opus",
}

_DATA_URL_RE = re.compile(r"^data:([^;,]+)(;base64)?,(.*)$", re.DOTALL)

_WRAPPER_PROMPT = (
    "You are given an audio clip. Analyze it for genre (be specific about "
    "subgenres), instruments and sound sources, production techniques "
    "(compression, reverb, stereo width, distortion), and mood — focus on "
    "details that would distinguish this from similar-sounding tracks. "
    "Transcribe any lyrics you can make out; mark uncertain words with [?] "
    "and NEVER invent plausible-sounding lyrics, dialogue, or content to "
    "fill gaps. If you cannot actually hear/decode the audio, say so "
    "explicitly instead of guessing. Then answer the user's question. If "
    "no question is given, provide the full analysis."
)

# IVR / phone-tree / phone-call forensics profile. Parallel to _WRAPPER_PROMPT
# but tuned for the tasks ASR structurally cannot answer alone: timing of
# pauses, prompt boundaries, transfer cues, hold-music regions, and any
# audible DTMF tones in a recorded call.
_WRAPPER_PROMPT_IVR = (
    "You are given an audio recording, most often of a telephone call with an "
    "IVR (interactive voice response) system or phone tree. Your job is "
    "forensic STRUCTURE: when each spoken prompt starts and ends, when there "
    "is silence, hold music, beeps, ringback, DTMF keypress tones, human "
    "speech, and especially TRANSITIONS (voice/timbre/ambience changes, an "
    "initiating click, a brief dual tone) that signal a call transfer to a "
    "different line, agent pool, or sub-system. Note any regions where the "
    "caller-pressed DTMF tones are audible. Report these with precise enough "
    "timestamps (in seconds, e.g. 0:12.3 to 0:18.6) that the reader can "
    "calculate pause durations and dtmf timing. If you cannot actually "
    "hear/decode the audio, say so explicitly instead of guessing. Then "
    "answer the user's question. If no question is given, provide a full "
    "timeline + menu-structure analysis."
)

_PROFILES = {
    "music": _WRAPPER_PROMPT,
    "ivr": _WRAPPER_PROMPT_IVR,
    "default": _WRAPPER_PROMPT,
}

def _select_wrapper(prompt_profile: str) -> str:
    """Pick the static wrapper for the requested prompt profile.

    Unknown profile names fall back to the music wrapper (most common use);
    unknown editions are silently coerced here rather than erroring so the
    tool is forgiving (matches vision_analyze behavior). Config default can be
    overridden per-call.
    """
    key = (prompt_profile or "").strip().lower()
    return _PROFILES.get(key, _WRAPPER_PROMPT)


def _build_schema_and_static_prompt(question: str, prompt_profile: str) -> Tuple[str, str]:
    """Build a JSON-mimicking instruction + static prompt text.

    Three pieces compose the final static prompt sent to the upstream model:
      1. Profile wrapper — _WRAPPER_PROMPT (music) or _WRAPPER_PROMPT_IVR.
      2. Config-provided prediction context (if set) — appended by caller.
      3. User's per-call question (dynamic tail).

    The dynamic parts are inherently per-call. Splitting them out here keeps
    a future cache-aware path easy (send static once, dynamic per call) and
    makes prompt-debugging visible from logs. Right now we just concatenate.
    """
    static = _select_wrapper(prompt_profile)
    dynamic = ""
    if question:
        dynamic = f"User's question: {question}"
    return static, dynamic


def _prediction_context_block(cfg) -> str:
    """Config-level prior context (e.g. 'this is from the Indie Rock mixtape')
    that steers transcription away from hallucinated genre-typical lyrics."""
    pred = getattr(cfg, "prediction", "") or ""
    pred = pred.strip()
    if not pred:
        return ""
    return (
        "\n\nContext you may use as a weak prior only (do NOT parrot it; the "
        "audio is ground truth — if you contradict the context, say you did): "
        f"{pred}"
    )

# ── check_fn probe cache ───────────────────────────────────────────────────

_check_cache: Dict[str, Any] = {"ts": 0.0, "ok": False}
_CHECK_TTL_SECONDS = 60.0


def _result(success: bool, **fields: Any) -> str:
    """Build the JSON string every handler path returns."""
    payload = {"success": success}
    payload.update(fields)
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _plexus_origin(cfg) -> str:
    """Plexus origin for /raw/* routes.

    The legacy base_url carries a /v1 (chat-completions) suffix; /raw routes
    live directly under the origin, so strip any trailing /v1 or /v1beta.
    """
    base = cfg.base_url.rstrip("/")
    for suffix in ("/v1beta", "/v1"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return base


def _guess_format(path_or_url: str, mime: Optional[str] = None) -> str:
    """Determine the audio container format from mime or extension."""
    if mime and mime.lower() in _MIME_TO_FORMAT:
        return _MIME_TO_FORMAT[mime.lower()]
    name = path_or_url.split("?")[0].split("#")[0]
    ext = os.path.splitext(name)[1].lower()
    return _EXT_TO_FORMAT.get(ext, "wav")


def check_audio_requirements() -> bool:
    """Gate tool visibility on the presence of a Plexus API key.

    The backend now runs a multi-leg fallback ladder over Plexus raw
    passthrough, so probing any single endpoint from check_fn is neither
    necessary nor representative. The only precondition is that
    ~/.hermes/.env supplies PLEXUS_API_KEY (loaded by config); without it
    no leg can authenticate.
    """
    now = time.monotonic()
    if now - _check_cache["ts"] < _CHECK_TTL_SECONDS:
        return _check_cache["ok"]

    ok = False
    try:
        cfg = get_config()
        if not cfg.api_key:
            logger.debug("audio-analyze check: no api_key configured")
        else:
            ok = True
    except Exception as exc:
        logger.debug("audio-analyze check_fn failed: %s", exc)
        ok = False

    _check_cache.update(ts=now, ok=ok)
    return ok


# ── Source resolution ──────────────────────────────────────────────────────


async def _resolve_source(
    audio_url: str, max_bytes: int
) -> Tuple[Optional[bytes], Optional[str], Optional[str], Optional[str]]:
    """Resolve the audio source to (bytes, format, mime, error).

    Accepts http(s)://, data:, or a local file path. On any failure returns
    (None, None, None, error_message).
    """
    src = (audio_url or "").strip()
    if not src:
        return None, None, None, "audio_url is empty"

    # ── data: URL ──
    if src.lower().startswith("data:"):
        m = _DATA_URL_RE.match(src)
        if not m:
            return None, None, None, "Malformed data: URL"
        mime = m.group(1)
        if not m.group(2):
            return None, None, None, (
                "Only base64 data: URLs are supported (missing ;base64)"
            )
        try:
            raw = base64.b64decode(m.group(3), validate=False)
        except (binascii.Error, ValueError) as exc:
            return None, None, None, f"Invalid base64 in data: URL: {exc}"
        if len(raw) > max_bytes:
            return None, None, None, (
                f"Audio too large: {len(raw)} bytes exceeds the "
                f"{max_bytes} byte limit. Trim the audio first "
                f"(e.g. ffmpeg -t 60)."
            )
        return raw, _guess_format(src, mime), mime, None

    # ── http(s) URL ──
    if src.lower().startswith(("http://", "https://")):
        try:
            import httpx

            async with httpx.AsyncClient(
                timeout=httpx.Timeout(30.0, connect=30.0),
                follow_redirects=True,
            ) as client:
                async with client.stream("GET", src) as resp:
                    resp.raise_for_status()
                    chunks = []
                    total = 0
                    async for chunk in resp.aiter_bytes(65536):
                        total += len(chunk)
                        if total > max_bytes:
                            return None, None, None, (
                                f"Audio too large: exceeds the {max_bytes} "
                                f"byte limit while downloading. Trim the "
                                f"audio first (e.g. ffmpeg -t 60)."
                            )
                        chunks.append(chunk)
                    raw = b"".join(chunks)

            mime = None
            try:
                from urllib.parse import urlparse

                ctype = resp.headers.get("content-type", "")
                mime = ctype.split(";")[0].strip() or None
                _ = urlparse  # (import guard only)
            except Exception:
                pass
            if not mime:
                mime = _FORMAT_TO_MIME.get(_guess_format(src), "audio/wav")
            return raw, _guess_format(src, mime), mime, None
        except Exception as exc:
            return None, None, None, f"Failed to fetch audio URL: {exc}"

    # ── local path ──
    if src.startswith("file://"):
        src = src[len("file://"):]
    path = Path(os.path.expanduser(src))
    if not path.is_file():
        return None, None, None, f"Audio file not found: {src}"
    size = path.stat().st_size
    if size > max_bytes:
        return None, None, None, (
            f"Audio too large: {size} bytes exceeds the {max_bytes} byte "
            f"limit. Trim the audio first (e.g. ffmpeg -t 60)."
        )
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return None, None, None, f"Cannot read audio file: {exc}"
    mime = mimetypes.guess_type(str(path))[0]
    return raw, _guess_format(str(path), mime), mime or _FORMAT_TO_MIME.get(
        _guess_format(str(path)), "audio/wav"
    ), None


# ── ffmpeg transcode (foolproofing) ───────────────────────────────────────

_SAFE_FORMATS = {"wav", "flac"}


def _ffmpeg_path() -> Optional[str]:
    import shutil
    return shutil.which("ffmpeg")


async def _maybe_transcode(
    raw: bytes, fmt: str, mode: str, max_bytes: int,
) -> Tuple[bytes, str, Optional[str]]:
    """Transcode to 16 kHz mono WAV via ffmpeg when mode says so.

    Returns (bytes, format, note) where note is None on no-op and a short
    human string describing what happened on conversion or graceful skip.
    Never raises; on failure returns the ORIGINAL bytes untouched with a
    note so the caller can log it but analysis still proceeds.
    """
    if mode == "off":
        return raw, fmt, None
    if mode == "auto" and (fmt or "").lower() in _SAFE_FORMATS:
        return raw, fmt, None
    ff = _ffmpeg_path()
    if not ff:
        return raw, fmt, (
            f"convert_mode={mode} but ffmpeg not found on PATH; "
            f"sending raw {fmt} bytes as-is"
        )
    import tempfile
    tmp_in = tempfile.NamedTemporaryFile(
        delete=False, suffix=f".{fmt or 'bin'}")
    try:
        tmp_in.write(raw)
        tmp_in.close()
        tmp_out = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        tmp_out.close()
        cmd = [
            ff, "-nostdin", "-y", "-v", "error",
            "-i", tmp_in.name,
            "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
            tmp_out.name,
        ]
        import asyncio as _aio
        proc = await _aio.create_subprocess_exec(
            *cmd,
            stdout=_aio.subprocess.DEVNULL,
            stderr=_aio.subprocess.PIPE,
        )
        try:
            _, stderr = await _aio.wait_for(proc.communicate(), timeout=120.0)
        except _aio.TimeoutError:
            proc.kill()
            await proc.wait()
            return raw, fmt, "ffmpeg transcode timed out; sending raw bytes"
        if proc.returncode != 0:
            note = stderr.decode("utf-8", "replace")[:300]
            return raw, fmt, f"ffmpeg transcode failed ({note}); sending raw bytes"
        out = Path(tmp_out.name).read_bytes()
        if not out:
            return raw, fmt, "ffmpeg produced empty output; sending raw bytes"
        if len(out) > max_bytes:
            return raw, fmt, (
                f"transcoded WAV ({len(out)} bytes) exceeds the {max_bytes} "
                "byte limit; sending source bytes instead. Trim the audio "
                "first (e.g. ffmpeg -t 60)."
            )
        return out, "wav", f"transcoded {fmt or 'unknown'}→wav 16kHz mono via ffmpeg"
    except Exception as exc:
        return raw, fmt, f"transcode error ({exc}); sending raw bytes"
    finally:
        try:
            os.unlink(tmp_in.name)
        except OSError:
            pass
        try:
            os.unlink(tmp_out.name)
        except (OSError, UnboundLocalError):
            pass


# ── Multimodal call via Plexus raw-passthrough fallback ladder ────────────


def _gemini_leg_url(cfg, provider: str) -> str:
    """Build a Gemini-native Plexus raw URL, e.g.
    https://plexus.nebulosa-bass.ts.net/raw/geminifree0/v1beta/models/gemini-3.7-flash:generateContent
    Verified working 2026-08-19 (see /tmp/raw_response.json).
    """
    return (
        f"{_plexus_origin(cfg)}/raw/{provider}/v1beta/models/"
        f"{cfg.model}:generateContent"
    )


def _openrouter_leg_url(cfg) -> str:
    """Build the OpenRouter raw chat-completions URL.
    Verified working 2026-08-19 (see /tmp/or_response.json).
    """
    return f"{_plexus_origin(cfg)}/raw/openrouter/chat/completions"


def _gemini_payload(cfg, text_prompt: str, audio_b64: str, mime: str) -> Dict[str, Any]:
    return {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": text_prompt + _prediction_context_block(cfg)},
                    {"inline_data": {"mime_type": mime, "data": audio_b64}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": getattr(cfg, "temperature", 1.0),
            "maxOutputTokens": 4000,
            "thinkingConfig": {"thinkingBudget": getattr(cfg, "thinking_budget", 8192)},
        },
    }


def _openrouter_payload(cfg, text_prompt: str, audio_b64: str, fmt: str) -> Dict[str, Any]:
    return {
        "model": cfg.openrouter_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text_prompt + _prediction_context_block(cfg)},
                    {
                        "type": "input_audio",
                        "input_audio": {"data": audio_b64, "format": fmt or "wav"},
                    },
                ],
            }
        ],
        "temperature": getattr(cfg, "temperature", 1.0),
        "max_tokens": 4000,
        "reasoning": {"max_tokens": getattr(cfg, "thinking_budget", 8192)},
    }


def _gemini_audio_token_count(data: Dict[str, Any]) -> int:
    usage = data.get("usageMetadata", {}) or {}
    details = usage.get("promptTokensDetails", []) or []
    for entry in details:
        if isinstance(entry, dict) and entry.get("modality") == "AUDIO":
            try:
                return int(entry.get("tokenCount", 0) or 0)
            except (TypeError, ValueError):
                return 0
    return 0


def _openrouter_audio_token_count(data: Dict[str, Any]) -> int:
    usage = data.get("usage", {}) or {}
    details = usage.get("prompt_tokens_details", {}) or {}
    try:
        return int(details.get("audio_tokens", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _retryable_status(status_code: int) -> bool:
    return status_code == 429 or 500 <= status_code < 600


async def _call_multimodal(
    cfg, text_prompt: str, audio_b64: str, fmt: str, data_url: str,
    mime: Optional[str] = None,
) -> Dict[str, Any]:
    """Try each configured Plexus raw-passthrough leg in order.

    Ladder default: geminifree0 -> geminifree1 -> openrouter. On 429 or 5xx
    (503 high-demand is the typical case), fall through to the next leg.
    On 2xx, accept — but if require_audio_modality is enabled, verify the
    usage metadata shows AUDIO tokens were actually consumed; a model that
    receives no audio will confidently hallucinate, so a drop is a hard fail.

    Returns dict:
      {analysis, error, leg, status_code, usage, audio_token_count}
    Never raises.
    """
    import httpx

    mime = mime or _FORMAT_TO_MIME.get(fmt, "audio/wav")
    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
    }

    legs = []
    for provider in cfg.providers:
        p = provider.strip().lower()
        if p == "openrouter":
            legs.append(
                {
                    "name": "openrouter",
                    "url": _openrouter_leg_url(cfg),
                    "payload": _openrouter_payload(cfg, text_prompt, audio_b64, fmt or "wav"),
                    "shape": "openai",
                }
            )
        else:
            legs.append(
                {
                    "name": p,
                    "url": _gemini_leg_url(cfg, provider.strip()),
                    "payload": _gemini_payload(cfg, text_prompt, audio_b64, mime),
                    "shape": "gemini",
                }
            )

    if not legs:
        return {"error": "No providers configured in audio-analyze fallback ladder"}

    last_error = None
    last_leg = None
    last_status = None

    async with httpx.AsyncClient(timeout=cfg.timeout_seconds) as client:
        for leg in legs:
            last_leg = leg["name"]
            try:
                resp = await client.post(leg["url"], headers=headers, json=leg["payload"])
                last_status = resp.status_code
                if _retryable_status(resp.status_code):
                    last_error = f"HTTP {resp.status_code} from leg '{leg['name']}': {resp.text[:300]}"
                    logger.warning("audio-analyze: %s — falling back", last_error)
                    continue
                if resp.status_code < 200 or resp.status_code >= 300:
                    last_error = f"HTTP {resp.status_code} from leg '{leg['name']}': {resp.text[:500]}"
                    logger.warning("audio-analyze: non-retryable failure on leg '%s'", leg["name"])
                    continue

                try:
                    data = resp.json()
                except Exception:
                    last_error = f"Leg '{leg['name']}' returned invalid JSON"
                    continue

                if leg["shape"] == "gemini":
                    candidates = data.get("candidates", [])
                    if not candidates:
                        pf = data.get("promptFeedback", {})
                        last_error = (
                            f"Gemini blocked the request on leg '{leg['name']}': "
                            f"{json.dumps(pf)[:400]}"
                            if pf
                            else f"Gemini leg '{leg['name']}' returned no candidates"
                        )
                        continue
                    parts = (candidates[0].get("content", {}) or {}).get("parts", []) or []
                    text = "".join(
                        p.get("text", "") for p in parts if isinstance(p, dict)
                    ).strip()
                    audio_tokens = _gemini_audio_token_count(data)
                    usage = data.get("usageMetadata", {}) or {}
                else:
                    choices = data.get("choices", [])
                    if not choices:
                        last_error = f"OpenRouter leg '{leg['name']}' returned no choices"
                        continue
                    msg = choices[0].get("message", {}) or {}
                    content = msg.get("content")
                    if isinstance(content, list):
                        content = "".join(
                            p.get("text", "") for p in content if isinstance(p, dict)
                        )
                    text = str(content).strip() if content else ""
                    if not text:
                        reasoning = msg.get("reasoning") or msg.get("reasoning_content")
                        text = str(reasoning).strip() if reasoning else ""
                    audio_tokens = _openrouter_audio_token_count(data)
                    usage = data.get("usage", {}) or {}

                if not text:
                    last_error = f"Leg '{leg['name']}' returned empty text"
                    continue

                if cfg.require_audio_modality and audio_tokens <= 0:
                    excerpt = json.dumps(data)[:500]
                    return {
                        "error": (
                            "audio_dropped: response usage metadata shows no audio "
                            f"tokens on leg '{leg['name']}' (status {resp.status_code}). "
                            "The model likely never received the audio; refusing to "
                            "return a hallucinated analysis."
                        ),
                        "leg": leg["name"],
                        "status_code": resp.status_code,
                        "usage": usage,
                        "audio_token_count": audio_tokens,
                        "response_excerpt": excerpt,
                    }

                return {
                    "analysis": text,
                    "leg": leg["name"],
                    "status_code": resp.status_code,
                    "usage": usage,
                    "audio_token_count": audio_tokens,
                }

            except httpx.TimeoutException as exc:
                last_error = f"Timeout on leg '{leg['name']}': {exc}"
                logger.warning("audio-analyze: %s — falling back", last_error)
                continue
            except httpx.HTTPError as exc:
                last_error = f"Network error on leg '{leg['name']}': {exc}"
                logger.warning("audio-analyze: %s — falling back", last_error)
                continue
            except Exception as exc:
                last_error = f"Unexpected error on leg '{leg['name']}': {exc}"
                logger.warning("audio-analyze: %s", last_error)
                continue

    return {
        "error": f"All provider legs failed. Last leg: {last_leg}; last status: {last_status}; {last_error}",
        "leg": last_leg,
        "status_code": last_status,
    }

# ── Handler ────────────────────────────────────────────────────────────────


async def audio_analyze_handler(args: dict, **kwargs) -> str:
    """audio_analyze tool handler. Always returns a JSON string, never raises."""
    try:
        audio_url = args.get("audio_url", "")
        question = (args.get("question") or "").strip()

        cfg = get_config()
        # Per-call profile override; fall back to config-provided default.
        prompt_profile = (args.get("prompt_profile") or getattr(cfg, "prompt_profile", "") or "").strip()
        if not cfg.api_key:
            return _result(
                False,
                error=(
                    "No API key configured for audio-analyze. Set "
                    "plugins.entries.audio-analyze.api_key (e.g. "
                    "${PLEXUS_API_KEY}) in ~/.hermes/config.yaml."
                ),
            )

        raw, fmt, mime, err = await _resolve_source(audio_url, cfg.max_audio_bytes)
        if raw is None:
            return _result(False, error=err or "Could not resolve audio source")

        source_format = fmt
        raw, fmt, convert_note = await _maybe_transcode(
            raw, fmt or "wav", getattr(cfg, "convert_mode", "auto"),
            cfg.max_audio_bytes,
        )
        if convert_note:
            logger.info("audio-analyze: %s", convert_note)
        mime = _FORMAT_TO_MIME.get(fmt or "wav", "audio/wav")

        audio_b64 = base64.b64encode(raw).decode("ascii")
        data_url = f"data:{mime};base64,{audio_b64}"

        text_prompt = _select_wrapper(prompt_profile)
        pred_block = _prediction_context_block(cfg)
        if pred_block:
            text_prompt = f"{text_prompt}{pred_block}"
        if question:
            text_prompt = f"{text_prompt}\n\nUser's question: {question}"

        call_result = await _call_multimodal(
            cfg, text_prompt, audio_b64, fmt or "wav", data_url, mime=mime
        )
        analysis = call_result.get("analysis")
        call_err = call_result.get("error")

        if analysis is None:
            out = dict(
                error=f"Multimodal audio analysis failed: {call_err}",
                audio_bytes=len(raw),
                format=fmt,
                source_format=source_format,
                model=cfg.model,
            )
            if call_result.get("leg") is not None:
                out["leg"] = call_result["leg"]
            if call_result.get("status_code") is not None:
                out["statusCode"] = call_result["status_code"]
            if "usage" in call_result:
                out["usage"] = call_result["usage"]
            if "audio_token_count" in call_result:
                out["audio_token_count"] = call_result["audio_token_count"]
            if "response_excerpt" in call_result:
                out["response_excerpt"] = call_result["response_excerpt"]
            return _result(False, **out)

        out_fields = dict(
            analysis=analysis,
            audio_bytes=len(raw),
            format=fmt,
            source_format=source_format,
            model=cfg.model,
            leg=call_result.get("leg"),
            usage=call_result.get("usage", {}),
            audio_token_count=call_result.get("audio_token_count", 0),
        )
        if convert_note:
            out_fields["conversion"] = convert_note
        return _result(True, **out_fields)
    except Exception as exc:
        logger.exception("audio-analyze handler unexpected error")
        return _result(False, error=f"Unexpected error: {exc}")
