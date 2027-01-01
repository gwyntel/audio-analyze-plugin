"""Offline wire tests. Only the HTTP transport is mocked; FFmpeg is real."""
import asyncio
import base64
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import httpx

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "audio_plugin", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
)
assert spec and spec.loader
plugin = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = plugin
spec.loader.exec_module(plugin)
config = importlib.import_module("audio_plugin.config")
tools = importlib.import_module("audio_plugin.tools")


def sample(fmt="wav", duration=0.25):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"sample.{fmt}"
        subprocess.run([
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
            f"sine=frequency=523:sample_rate=16000:duration={duration}",
            "-ac", "1", str(path),
        ], check=True)
        return path.read_bytes()


def data_url(raw, fmt="wav"):
    return f"data:audio/{fmt};base64," + base64.b64encode(raw).decode()


class AudioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mono = sample()

    def setUp(self):
        self.requests = []
        self.cfg = config.AudioAnalyzeConfig(base_url="https://plexus.example.org/v1", api_key="test-only")
        self.reply: dict = {
            "model": "mimo-v2.6-pro",
            "choices": [{"message": {"content": "A tone."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens_details": {"multimodal_tokens": {"audio": 12}}},
        }
        self.status = 200
        self.client = httpx.AsyncClient

    def send(self, request):
        self.requests.append(request)
        return httpx.Response(self.status, json=self.reply)

    def call(self, source=None, **args):
        def client(**kwargs):
            return self.client(transport=httpx.MockTransport(self.send), **kwargs)
        with patch.object(tools, "get_config", return_value=self.cfg), \
                patch.object(tools, "AsyncClient", client):
            return json.loads(asyncio.run(plugin.audio_analyze_handler({
                "audio_url": data_url(self.mono) if source is None else source, **args
            })))

    def test_gateway_selection(self):
        providers = [
            {"name": "Other", "base_url": "https://other.example.org"},
            {"name": "Plexus Gateway", "base_url": "https://plexus.example.org/v1/"},
        ]
        parse = config.AudioAnalyzeConfig.from_dict
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(parse({}, providers).base_url, "https://plexus.example.org/v1")
            with self.assertRaises(ValueError):
                parse({}, providers[:1])
            with self.assertRaises(ValueError):
                parse({}, providers + providers)
            with self.assertRaises(ValueError):
                parse({"base_url": "http://insecure.example.org"}, providers)
            with patch.dict("os.environ", {"PLEXUS_BASE_URL": "https://env.example.org"}):
                self.assertEqual(parse({}, providers).base_url, "https://env.example.org/v1")
                self.assertEqual(parse({"base_url": "https://explicit.example.org"}, providers).base_url,
                                 "https://explicit.example.org/v1")

    def test_config_and_legacy_settings(self):
        with patch.dict("os.environ", {"PLEXUS_API_KEY": "test-only"}):
            self.cfg = config.AudioAnalyzeConfig.from_dict({
                "base_url": "https://plexus.example.org", "api_key": "${PLEXUS_API_KEY}",
                "model": "old", "providers": ["old"],
                "convert_mode": "off", "require_audio_modality": False,
            })
        self.assertNotIn("test-only", repr(self.cfg))
        self.assertTrue(self.call()["success"])
        body = json.loads(self.requests[0].content)
        self.assertEqual(body["model"], "direct/neuralwatt/mimo-v2.6-pro")
        self.assertEqual(body["messages"][0]["content"][0]["input_audio"]["format"], "wav")
        self.reply["usage"] = {}
        self.assertFalse(self.call()["success"])

    def test_wire(self):
        result = self.call(question="What do you hear?")
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        self.assertEqual(request.url.path, "/v1/chat/completions")
        body = json.loads(request.content)
        self.assertEqual(body["model"], "direct/neuralwatt/mimo-v2.6-pro")
        audio, prompt = body["messages"][0]["content"]
        self.assertEqual(audio["type"], "input_audio")
        self.assertEqual(audio["input_audio"]["format"], "wav")
        self.assertIn("What do you hear?", prompt["text"])
        self.assertEqual(prompt["text"].count("What do you hear?"), 1)
        raw = base64.b64decode(audio["input_audio"]["data"], validate=True)
        with wave.open(io.BytesIO(raw)) as wav:
            self.assertEqual(wav.getparams()[:4], (2, 2, 48000, 12000))
            self.assertEqual(len(wav.readframes(12000)), 48000)
        self.assertTrue(result["success"], result)
        self.assertEqual(result["audio_bytes"], len(raw))
        self.assertEqual(result["audio_token_count"], 12)
        self.assertEqual(result["leg"], "neuralwatt")
        self.assertEqual(result["model"], "mimo-v2.6-pro")

    def test_stereo_preserved(self):
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav:
            wav.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\x01\x02\x03\x04" * 4800)
        result = self.call(data_url(buf.getvalue()))
        self.assertTrue(result["success"], result)
        part = json.loads(self.requests[0].content)["messages"][0]["content"][0]
        with wave.open(io.BytesIO(base64.b64decode(part["input_audio"]["data"]))) as wav:
            self.assertEqual(wav.readframes(4800), b"\x01\x02\x03\x04" * 4800)

    def test_local_and_compressed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sound clip.flac"
            path.write_bytes(sample("flac"))
            for source, fmt in [(path.as_uri(), "flac"), (data_url(sample("mp3"), "mpeg"), "mp3"),
                                (data_url(sample("m4a"), "mp4"), "m4a")]:
                with self.subTest(fmt=fmt):
                    result = self.call(source)
                    self.assertTrue(result["success"], result)
                    self.assertEqual((result["source_format"], result["format"]), (fmt, "wav"))
                    part = json.loads(self.requests[-1].content)["messages"][0]["content"][0]
                    with wave.open(io.BytesIO(base64.b64decode(part["input_audio"]["data"]))) as wav:
                        self.assertEqual(wav.getparams()[:3], (2, 2, 48000))

    def test_reject_before_post(self):
        for source in ["", "data:audio/wav;base64,NOT!", data_url(b"broken"),
                       data_url(sample("flac", 137), "flac")]:
            result = self.call(source)
            self.assertFalse(result["success"], result)
            self.assertFalse(self.requests)
        self.assertIn("26214400", result["error"])
        self.cfg.max_audio_bytes = 100
        self.assertFalse(self.call()["success"])
        self.assertFalse(self.requests)

    def test_ffmpeg_unavailable(self):
        with patch.dict("os.environ", {"PATH": ""}):
            result = self.call()
        self.assertFalse(result["success"], result)
        self.assertFalse(self.requests)

    def test_wav_limit_includes_header(self):
        self.cfg.max_audio_bytes = 48044
        self.assertTrue(self.call()["success"])
        self.cfg.max_audio_bytes -= 1
        self.assertFalse(self.call()["success"])
        self.assertEqual(len(self.requests), 1)

    def test_invalid_reply_and_unexpected_model(self):
        for body in ({}, {"choices": []}, {**self.reply, "model": "another-model"}):
            self.reply = body
            result = self.call()
            self.assertFalse(result["success"])
            self.assertNotIn("analysis", result)

    def test_no_audio_tokens(self):
        for count in (0, None, "bad"):
            self.reply["usage"]["prompt_tokens_details"]["multimodal_tokens"]["audio"] = count
            result = self.call()
            self.assertFalse(result["success"])
            self.assertIn("audio_dropped", result["error"])
            self.assertNotIn("analysis", result)

    def test_no_reasoning_or_partial_answer(self):
        choice = self.reply["choices"][0]
        choice["message"] = {"content": None, "reasoning_content": "not an answer"}
        self.assertFalse(self.call()["success"])
        choice["message"]["content"] = "incomplete"
        choice["finish_reason"] = "length"
        self.assertFalse(self.call()["success"])

    def test_errors_do_not_retry_or_echo_payload(self):
        for status in (400, 429, 503):
            self.requests.clear()
            self.status = status
            self.reply = {"error": {"message": "private payload"}}
            result = self.call()
            self.assertFalse(result["success"])
            self.assertEqual(result["statusCode"], status)
            self.assertNotIn("private payload", str(result))
            self.assertEqual(len(self.requests), 1)

    def test_profiles(self):
        self.cfg.prediction = "background context"
        self.cfg.prompt_profile = "ivr"
        self.assertTrue(self.call()["success"])
        body = json.loads(self.requests[-1].content)
        prompt = body["messages"][0]["content"][1]["text"]
        self.assertIn("DTMF", prompt)
        self.assertEqual(prompt.count("background context"), 1)
        transcript = {"segments": [{"speaker": "A", "start": "00:00", "end": "00:01",
                                    "text": "Hi"}], "speakers": ["A"]}
        self.reply["choices"][0]["message"]["content"] = "```json\n" + json.dumps(transcript) + "\n```"
        result = self.call(prompt_profile="meeting")
        self.assertEqual(result["transcript"], transcript)
        self.assertEqual(result["analysis"], "[00:00] A: Hi")
        self.assertEqual(json.loads(self.requests[-1].content)["max_tokens"], 16384)
        self.reply["choices"][0]["message"]["content"] = "not JSON"
        result = self.call(prompt_profile="meeting")
        self.assertFalse(result["transcript_parsed"])
        self.assertEqual(result["raw_response"], "not JSON")

    def test_http_redirects(self):
        import tools.url_safety as safety
        seen = []
        def download(request):
            seen.append(str(request.url))
            if request.url.path == "/start":
                return httpx.Response(302, headers={"location": "/clip.wav"})
            if request.url.path == "/blocked":
                return httpx.Response(302, headers={"location": "http://127.0.0.1/"})
            return httpx.Response(200, content=self.mono)
        def client(**kwargs):
            return httpx.AsyncClient(transport=httpx.MockTransport(download), **kwargs)
        with patch.object(safety, "create_ssrf_safe_async_client", client), \
                patch.object(safety, "async_is_safe_url", side_effect=lambda u: "127.0.0.1" not in u):
            self.assertTrue(self.call("https://example.org/start")["success"])
            self.assertFalse(self.call("https://example.org/blocked")["success"])
            self.assertEqual(len(self.requests), 1)
            self.assertEqual(len(seen), 3)
            self.cfg.max_audio_bytes = 100
            self.assertFalse(self.call("https://example.org/clip.wav")["success"])
            self.assertEqual(len(self.requests), 1)

    def test_private_url_refused(self):
        result = self.call("http://127.0.0.1/audio.wav")
        self.assertFalse(result["success"])
        self.assertIn("blocked", result["error"])
        self.assertFalse(self.requests)
