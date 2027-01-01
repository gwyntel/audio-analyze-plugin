[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/gwyntel/audio-analyze-plugin)

# audio-analyze

`audio_analyze` is an asynchronous Hermes Agent tool. It sends one clip to
**NeuralWatt MiMo-V2.6-Pro** through Plexus using `direct/neuralwatt/mimo-v2.6-pro`.
It returns text in the same tool call. No other provider receives the clip on failure.

## Usage

```json
{"audio_url": "/path/to/clip.flac", "question": "Which instruments enter first?"}
```

- `audio_url` (required): local path, `file://` URL, HTTP(S) URL, or base64 `data:` URL.
  Use only recordings you are authorized to share. Hermes checks local files and
  applies URL safety and website policies to downloads and redirects.
- `question` (optional): a specific question about the recording.
- `prompt_profile` (optional): `music` for instrumentation, production and mood;
  `ivr` for call timelines, menu prompts, tones and transfers; `meeting` for
  speaker-labeled transcripts. Unknown profiles use `music`.

## Audio and limits

FFmpeg decodes the first audio stream locally, including for WAV and FLAC.
The upload is always **48,000 Hz, two channels, signed 16-bit little-endian PCM WAV**.
Metadata and chapters are removed. The tool sends one base64 `input_audio` part
before the text prompt to `/v1/chat/completions`. It never sends the source URL.

The default source limit is 100 MiB. [NeuralWatt's decoded audio limit](https://docs.neuralwatt.com/api/chat-completions#audio-input)
is 25 MiB (26,214,400 bytes) including the WAV header. At 192,000 bytes/second
that is about **2 minutes 16 seconds**. A small compressed source may still exceed
this limit. Trim or split it before calling the tool. There is no silent truncation,
raw fallback or automatic chunking. Conversion failure prevents the upload.

## Results

Success returns `success`, `analysis`, `model`, `leg`, `audio_bytes`, `format`,
`source_format` (a filename or MIME hint), `conversion`, `usage`, `audio_token_count`
and `statusCode`. `audio_bytes` counts the WAV, not base64 or JSON overhead.
A missing or zero `usage.prompt_tokens_details.multimodal_tokens.audio` count,
wrong model, empty answer or token-limit truncation fails rather than returning
unverified analysis. Failures include `success: false` and `error`.

`meeting` asks for JSON with `segments` (`speaker`, `start`, `end`, `text`) and
`speakers`, plus an optional `answer` for a question. The tool returns `transcript`,
`transcript_parsed` and readable `analysis`. Unparseable output is retained in
`raw_response` with `transcript_parsed: false`. Timestamps are estimates.

## Configuration

Use a current Hermes installation with `httpx` and FFmpeg 6.1+ with the `fd`
protocol. Enable `audio-analyze` and provide `PLEXUS_API_KEY` in the active
profile's `.env`. The key must be allowed to use the direct route.
Set the Plexus URL in `plugins.entries.audio-analyze.base_url`, or use
`PLEXUS_BASE_URL` in the profile's `.env`. If neither is set, the plugin uses
the single Hermes custom provider named `Plexus Gateway`. It never assumes
that the active chat provider is Plexus. Replace the example URL below with
your own gateway. Other settings are optional.

```yaml
base_url: https://plexus.example.org/v1
api_key: ${PLEXUS_API_KEY}
max_audio_bytes: 104857600
prompt_profile: music
prediction: ""
temperature: 1.0
timeout_seconds: 600
meeting_max_output_tokens: 16384
```

`max_audio_bytes` can lower both caps but cannot raise the provider limit.
`prediction` adds context once. Music and IVR use a 4,000-token budget including
reasoning. Meeting uses JSON mode without reasoning. Legacy `providers`, `model`,
`openrouter_model`, `api_shape`, `thinking_budget`, `convert_mode` and
`require_audio_modality` are ignored. The route, conversion and audio check are fixed.

Restart Hermes to load local source changes. Run offline tests from the Hermes
source directory with its Python environment active (the plugin has a `tools.py`
that would otherwise shadow the Hermes `tools` package):

```sh
python -B -m unittest discover -s ~/.hermes/plugins/audio-analyze/tests -v
```
