"""Bounded audio ingestion and mandatory, local WAV conversion."""
from __future__ import annotations

import asyncio
import base64
import binascii
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from urllib.parse import unquote, urlsplit

import httpx


class AudioError(ValueError):
    """A user-facing error safe to return without exposing URLs or audio."""


def _source_limit(limit: int) -> AudioError:
    return AudioError(f"Audio source exceeds {limit} bytes. Trim the clip first.")


def _from_data_url(src: str, limit: int) -> tuple[bytes, str]:
    header, sep, encoded = src.partition(",")
    if not sep or not header.lower().endswith(";base64"):
        raise AudioError("Expected a base64 data URL.")
    if len(encoded) > 4 * ((limit + 2) // 3):
        raise _source_limit(limit)
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise AudioError("Invalid base64 audio.") from exc
    return raw, header[5:].split(";", 1)[0]


def _from_file(src: str, limit: int) -> tuple[bytes, str]:
    from agent.file_safety import raise_if_read_blocked

    if src.lower().startswith("file://"):
        parts = urlsplit(src)
        if parts.netloc not in ("", "localhost"):
            raise AudioError("Only local file URLs are supported.")
        src = unquote(parts.path)
    path = Path(src).expanduser().resolve(strict=True)
    raise_if_read_blocked(str(path))
    if not path.is_file():
        raise AudioError("Expected a regular audio file.")
    size = path.stat().st_size
    if size > limit:
        raise _source_limit(limit)
    with path.open("rb") as file:
        raw = file.read(size + 1)
    if len(raw) != size:
        raise AudioError("Audio file changed during reading or has an unknown size.")
    return raw, path.suffix[1:]


async def _download(url: str, limit: int) -> tuple[bytes, str]:
    from tools.url_safety import (
        async_is_safe_url,
        create_ssrf_safe_async_client,
        redirect_target_from_response,
    )
    from tools.website_policy import check_website_access

    async with create_ssrf_safe_async_client(timeout=30, follow_redirects=False) as client:
        for _ in range(6):
            if not await async_is_safe_url(url) or await asyncio.to_thread(check_website_access, url):
                raise AudioError("Audio URL blocked by Hermes safety policy.")
            async with client.stream("GET", url) as response:
                if target := redirect_target_from_response(response):
                    url = target
                    continue
                response.raise_for_status()
                data = bytearray()
                async for chunk in response.aiter_bytes(65536):
                    if len(data) + len(chunk) > limit:
                        raise _source_limit(limit)
                    data.extend(chunk)
                mime = response.headers.get("content-type", "").split(";", 1)[0]
                return bytes(data), mime or Path(urlsplit(url).path).suffix[1:]
    raise AudioError("Too many audio redirects.")


async def resolve_source(src: str, limit: int) -> tuple[bytes, str]:
    src = src.strip()
    if not src:
        raise AudioError("audio_url is required.")
    try:
        if src.lower().startswith("data:"):
            raw, hint = await asyncio.to_thread(_from_data_url, src, limit)
        elif src.lower().startswith(("http://", "https://")):
            raw, hint = await asyncio.wait_for(_download(src, limit), 60)
        else:
            raw, hint = await asyncio.to_thread(_from_file, src, limit)
    except AudioError:
        raise
    except (OSError, ValueError, RuntimeError, httpx.HTTPError) as exc:
        raise AudioError("Cannot read audio source. Check the path, URL and permissions.") from exc
    if not raw:
        raise AudioError("Audio source is empty.")
    if len(raw) > limit:
        raise _source_limit(limit)
    # Only a display hint. FFmpeg probes the actual stream regardless of its label.
    hint = hint.lower().removeprefix("audio/").removeprefix("x-")
    hint = {"mpeg": "mp3", "mp4": "m4a", "aac": "m4a", "wave": "wav", "oga": "ogg"}.get(hint, hint)
    return raw, hint if hint in {"wav", "mp3", "m4a", "ogg", "opus", "flac"} else "unknown"


def transcode(raw: bytes, limit: int) -> bytes:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise AudioError("FFmpeg is required; no audio was sent.")
    # Seekable descriptors support M4A with a trailing index and finalized RIFF
    # lengths. Restrict the demuxer to these descriptors, not nested file/HTTP URLs.
    # -fs can stop *below* its target and exit 0. Leave headroom and enforce the
    # real limit ourselves; a truncated prefix must never look like a valid clip.
    with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as output:
        source.write(raw)
        source.seek(0)
        try:
            subprocess.run([
                ffmpeg, "-nostdin", "-v", "error", "-xerror",
                "-protocol_whitelist", "fd", "-fd", "0", "-i", "fd:",
                "-map", "0:a:0", "-map_metadata", "-1", "-map_chapters", "-1",
                "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", "-fflags", "+bitexact",
                "-fs", str(limit + 1024 * 1024), "-f", "wav", "-fd", "1", "fd:",
            ], stdin=source, stdout=output, stderr=subprocess.DEVNULL, timeout=120, check=True)
        except subprocess.TimeoutExpired as exc:
            raise AudioError("FFmpeg timed out; no audio was sent.") from exc
        except (subprocess.CalledProcessError, OSError) as exc:
            raise AudioError("FFmpeg could not decode the clip; no audio was sent.") from exc
        size = output.seek(0, 2)
        if size > limit:
            raise AudioError(f"48 kHz stereo WAV exceeds {limit} bytes. Trim the clip first.")
        output.seek(0)
        try:
            with wave.open(output, "rb") as wav:
                if (wav.getparams()[:3] != (2, 2, 48000) or not wav.getnframes()
                        or wav.getnframes() * 4 + 44 > size):
                    raise AudioError("Empty or invalid 48 kHz stereo WAV; no audio was sent.")
        except (wave.Error, EOFError) as exc:
            raise AudioError("FFmpeg produced an invalid WAV; no audio was sent.") from exc
        output.seek(0)
        return output.read()
