[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/gwyntel/audio-analyze-plugin)

# audio-analyze

Audio analysis tool for Hermes Agent, mirroring the ergonomics of the
built-in `vision_analyze` tool. Load an audio clip (URL, local file, or
`data:` URL) and get a transcription/description/analysis from a multimodal
model served through Plexus.

## Tool: `audio_analyze` 🎧

| Parameter   | Type   | Required | Description |
|-------------|--------|----------|-------------|
| `audio_url` | string | yes      | Audio URL (`http(s)://`), local file path, or `data:` URL. |
| `question`  | string | no       | Specific instruction — e.g. `transcribe verbatim`, `genre and mood in 2 sentences`, `BPM and key estimate`. Omitted → general description of what is heard. |

Returns JSON: `{ success, analysis, audio_bytes, format, source_format, model, leg, usage, audio_token_count }`
on success, `{ success: false, error, ... }` on failure. The handler never raises.

Accepted formats: wav, mp3, m4a/aac, ogg, flac, opus. With the default
`convert_mode: auto`, non-WAV/FLAC sources are transcoded via ffmpeg to
16 kHz mono WAV before upload. Sources over `max_audio_bytes`
(default 25 MB) are refused with a message telling the agent to trim first.

## Backend: Plexus raw-passthrough fallback ladder

The plugin sends the audio to Plexus raw passthrough endpoints rather than a
single alias. By default it tries:

1. `geminifree0` — Gemini-native raw passthrough  
   `POST {origin}/raw/geminifree0/v1beta/models/{model}:generateContent`
2. `geminifree1` — second free Gemini key/leg for rotation  
   `POST {origin}/raw/geminifree1/v1beta/models/{model}:generateContent`
3. `openrouter` — paid OpenRouter chat-completions fallback  
   `POST {origin}/raw/openrouter/chat/completions`

The Plexus origin is derived from `base_url` by stripping any trailing
`/v1` or `/v1beta`. Authorization is always `Bearer ${PLEXUS_API_KEY}`;
Plexus substitutes the appropriate upstream credential for each raw leg.

Fallback behavior:

- On HTTP `429` or any `5xx` response (commonly `503` high-demand), the
  plugin moves to the next leg.
- On a successful `2xx` response, the plugin parses the native response
  shape for that leg.
- Network/timeouts also trigger fallback to the next leg.
- If all legs fail, the tool returns `success: false` with the last leg,
  last status code, and last error.

Verified working legs on 2026-08-19 using `/tmp/probe.wav`:
- Gemini raw response evidence: `/tmp/raw_response.json`
- OpenRouter raw response evidence: `/tmp/or_response.json`

## Audio-modality loud-fail guard

Because a model that never receives audio can still produce a confident
hallucinated answer, the plugin validates usage metadata after a successful
response when `require_audio_modality` is enabled (default: `true`).

- For Gemini-native legs, it requires:
  `usageMetadata.promptTokensDetails[].modality == "AUDIO"` with
  `tokenCount > 0`.
- For the OpenRouter leg, it requires:
  `usage.prompt_tokens_details.audio_tokens > 0`.

If no audio tokens are present, the tool fails loudly with:

```json
{
  "success": false,
  "error": "audio_dropped: ...",
  "leg": "...",
  "statusCode": 200,
  "usage": {},
  "audio_token_count": 0,
  "response_excerpt": "..."
}
```

This prevents returning an analysis that was generated without actually
hearing the audio.

## Configuration

Add to `~/.hermes/config.yaml`:

```yaml
plugins:
  enabled:
    - audio-analyze
  entries:
    audio-analyze:
      base_url: https://plexus.nebulosa-bass.ts.net/v1
      api_key: ${PLEXUS_API_KEY}
      model: gemini-3.7-flash
      openrouter_model: google/gemini-3.7-flash
      providers:
        - geminifree0
        - geminifree1
        - openrouter
      require_audio_modality: true
      thinking_budget: 16384
      temperature: 1.0
      timeout_seconds: 600
      max_audio_bytes: 26214400
      convert_mode: auto
      prediction: ""
```

### New knobs

| Key | Default | Meaning |
|---|---:|---|
| `providers` | `["geminifree0", "geminifree1", "openrouter"]` | Ordered fallback ladder. Entries other than `openrouter` are treated as Gemini-native Plexus raw legs. |
| `openrouter_model` | `google/gemini-3.7-flash` | Model name sent in the OpenRouter chat-completions payload. |
| `require_audio_modality` | `true` | If true, successful responses must prove audio tokens were consumed; otherwise return `audio_dropped`. |

### Backward compatibility

Existing knobs keep their behavior:

- `base_url` may still include `/v1`; the raw-passthrough code strips it to
  derive the Plexus origin.
- `api_key` still defaults to `${PLEXUS_API_KEY}`.
- `model` is used for Gemini-native legs.
- `api_shape` remains accepted in config for compatibility, but the runtime
  now chooses payload shape per leg: Gemini-native for Gemini raw legs and
  OpenAI chat shape for `openrouter`.
- `thinking_budget`, `temperature`, `timeout_seconds`, `max_audio_bytes`,
  `prediction`, and `convert_mode` behave as before.

## check_fn

`check_audio_requirements` now only checks that an API key is available
(typically `PLEXUS_API_KEY` from `~/.hermes/.env`). It no longer probes a
single backend endpoint, because the ladder may succeed on another leg even
if one endpoint is temporarily unavailable.

## Files

```text
audio-analyze/
├── plugin.yaml    # manifest: standalone, provides_tools [audio_analyze]
├── __init__.py    # register(ctx) → ctx.register_tool(...)
├── schemas.py     # AUDIO_ANALYZE_SCHEMA
├── config.py      # config dataclass, dotenv loading, ladder settings
├── tools.py       # handler, source resolution, ffmpeg, raw ladder
└── README.md
```

## Notes

- No dependencies beyond `httpx`, already present in Hermes runtime.
- The OpenRouter leg is paid and should normally remain last.
- Use `convert_mode: auto` or `always` for unreliable containers; the probe
  used 16 kHz mono WAV successfully on all three legs.
