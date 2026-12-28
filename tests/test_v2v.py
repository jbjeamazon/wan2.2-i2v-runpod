"""
CPU tests for the V2V worker and tools/restyle_video.py. No GPU, weights or
RunPod account needed:  python -m unittest tests.test_v2v
"""

import base64
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import handler_v2v as worker  # noqa: E402

spec = importlib.util.spec_from_file_location("restyle_video", ROOT / "tools" / "restyle_video.py")
client = importlib.util.module_from_spec(spec)
spec.loader.exec_module(client)


def make_clip(path, shots=(30, 45), size=(320, 128), audio=True):
    """Shots with different backgrounds and a moving square, plus a tone."""
    total = sum(shots)
    width, height = size
    frames = []
    for n, length in enumerate(shots):
        for i in range(length):
            f = np.full((height, width, 3), (40 + 90 * n, 60, 160 - 60 * n), np.uint8)
            cv2.rectangle(f, (10 + 3 * i, 40), (50 + 3 * i, 80), (230, 230, 230), -1)
            frames.append(f)
    sound = ["-f", "lavfi", "-t", str(total / 30), "-i", "sine=440"] if audio else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{width}x{height}", "-r", "30", "-i", "-", *sound, "-c:v", "libx264",
                    "-crf", "10", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
                   input=b"".join(f.tobytes() for f in frames), check=True)
    return frames


def fake_pipe(calls, fail_on=None):
    """Stands in for the model: returns its conditioning video unchanged."""
    class Pipe:
        scheduler = SimpleNamespace(config={})

        def __call__(self, **kw):
            calls.append(kw)
            if fail_on == len(calls):
                raise RuntimeError("simulated failure")
            return SimpleNamespace(frames=np.stack([np.asarray(f) / 255.0 for f in kw["video"]])[None])
    return Pipe()


def audio_md5(path):
    data = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a", "-c", "copy",
                           "-f", "adts", "-"], check=True, capture_output=True).stdout
    return hashlib.md5(data).hexdigest()


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        for patch in (mock.patch.object(worker, "pipe", fake_pipe(self.calls)),
                      mock.patch.object(worker.runpod.serverless, "progress_update"),
                      mock.patch("diffusers.UniPCMultistepScheduler.from_config")):
            patch.start()
            self.addCleanup(patch.stop)

    def clip(self, frames):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.mp4"
            make_clip(path, (frames,), audio=False)
            return base64.b64encode(path.read_bytes()).decode()

    def test_any_length_is_padded_then_trimmed(self):
        for count, padded in ((1, 1), (2, 5), (9, 9), (10, 13), (20, 21)):
            out = worker.handler({"input": {"video": self.clip(count), "prompt": "anime"}})
            self.assertEqual(out.get("num_frames"), count, out)
            kw = self.calls[-1]
            self.assertEqual((kw["num_frames"], len(kw["video"]), len(kw["mask"])), (padded,) * 3)
            self.assertEqual(len(worker.read_video(base64.b64decode(out["video_base64"]))), count)

    def test_kept_frames_are_masked(self):
        keep = client.b64_image(np.full((128, 320, 3), 200, np.uint8))
        worker.handler({"input": {"video": self.clip(9), "prompt": "x", "keep_frames": [keep] * 3}})
        self.assertEqual([m.getpixel((0, 0)) for m in self.calls[0]["mask"]], [0] * 3 + [255] * 6)

    def test_dimensions(self):
        for size in ((1280, 516), (1920, 1080), (1080, 1920), (320, 128)):
            for resolution, area in worker.MAX_AREA.items():
                w, h = worker.fit_dimensions(*size, resolution)
                self.assertTrue(w % 16 == 0 and h % 16 == 0 and w * h <= area)
                self.assertLess(abs(w / h / (size[0] / size[1]) - 1), 0.05)

    def test_bad_input_gives_an_error(self):
        ok = {"video": self.clip(5), "prompt": "x"}
        for change in ({"video": None}, {"video": "@@@"}, {"video": "AAAA"}, {"prompt": ""},
                       {"resolution": "4k"}, {"control": "z"}, {"num_inference_steps": "many"},
                       {"fps": 0}, {"shadow_lift": 0}, {"reference_images": ["AAAA"]}):
            self.assertIn("error", worker.handler({"input": {**ok, **change}}), change)
        self.assertEqual(self.calls, [])
        self.assertIn("longer", worker.handler({"input": {**ok, "video": self.clip(122)}})["error"])


class RealPipelineTest(unittest.TestCase):
    """Runs the worker through diffusers' real VACE pipeline with tiny random weights."""

    def test_tiny_model(self):
        import torch
        from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanVACEPipeline, WanVACETransformer3DModel
        from transformers import UMT5Config, UMT5EncoderModel

        torch.manual_seed(0)
        vae = AutoencoderKLWan(base_dim=3, z_dim=16, dim_mult=[1, 1, 1, 1], num_res_blocks=1,
                               temperal_downsample=[False, True, True])
        transformer = WanVACETransformer3DModel(
            patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=12, in_channels=16,
            out_channels=16, text_dim=32, freq_dim=256, ffn_dim=32, num_layers=3, cross_attn_norm=True,
            qk_norm="rms_norm_across_heads", rope_max_seq_len=32, vace_layers=[0, 2],
            vace_in_channels=96).to(torch.bfloat16)
        text = UMT5EncoderModel(UMT5Config(vocab_size=64, d_model=32, d_kv=8, d_ff=32, num_layers=1,
                                           num_heads=2)).to(torch.bfloat16).eval()

        def tokenizer(prompts, max_length, **_):
            ids = torch.ones(len(prompts), max_length, dtype=torch.long)
            return SimpleNamespace(input_ids=ids, attention_mask=torch.ones_like(ids))

        pipeline = WanVACEPipeline(tokenizer=None, text_encoder=text, vae=vae, transformer=transformer,
                                   scheduler=UniPCMultistepScheduler(prediction_type="flow_prediction",
                                                                     use_flow_sigmas=True, flow_shift=3.0))
        pipeline.tokenizer = tokenizer
        pipeline.set_progress_bar_config(disable=True)
        image = client.b64_image(np.full((64, 160, 3), 128, np.uint8))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.mp4"
            make_clip(path, (10,), size=(160, 64), audio=False)
            video = base64.b64encode(path.read_bytes()).decode()
        with mock.patch.object(worker, "pipe", pipeline), \
                mock.patch.dict(worker.MAX_AREA, {"480p": 160 * 64}), \
                mock.patch.object(worker.runpod.serverless, "progress_update"):
            out = worker.handler({"input": {"video": video, "prompt": "anime", "num_inference_steps": 2,
                                            "reference_images": [image], "keep_frames": [image] * 5}})
        self.assertNotIn("error", out)
        self.assertEqual((out["num_frames"], out["width"], out["height"]), (10, 160, 64))


class ClientTest(unittest.TestCase):
    """Runs the real client against a local stand-in for RunPod's API and the real handler."""

    def setUp(self):
        self.calls, self.bodies, jobs = [], [], {}
        test = self

        class Api(BaseHTTPRequestHandler):
            def reply(self, body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                body = json.loads(raw)
                test.bodies.append((len(raw), body))
                jobs[str(len(jobs))] = worker.handler({"input": body["input"]})
                self.reply({"id": str(len(jobs) - 1)})

            def do_GET(self):
                self.reply({"status": "COMPLETED", "output": jobs[self.path.rsplit("/", 1)[1]]})

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Api)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.api = f"http://127.0.0.1:{server.server_port}"
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.frames = make_clip(self.tmp / "in.mp4")
        for patch in (mock.patch.object(worker, "pipe", fake_pipe(self.calls)),
                      mock.patch.object(worker.runpod.serverless, "progress_update"),
                      mock.patch("diffusers.UniPCMultistepScheduler.from_config"),
                      mock.patch.dict(os.environ, {"RUNPOD_API_KEY": "test", "no_proxy": "127.0.0.1"})):
            patch.start()
            self.addCleanup(patch.stop)

    def run_client(self, *extra):
        argv = ["restyle", str(self.tmp / "in.mp4"), str(self.tmp / "out.mp4"), "--endpoint", "e",
                "--api", self.api, "--poll", "0.01", "--chunk", "21", "--width", "640",
                "--control", "raw", "--shadow-lift", "1", *extra]
        with mock.patch.object(sys, "argv", argv):
            client.main()
        return client.read_frames(self.tmp / "out.mp4", 320, 128)

    def test_full_video_keeps_every_frame_in_place(self):
        out = self.run_client("--style-video", str(self.tmp / "in.mp4"), "--workers", "2")
        self.assertEqual(len(out), len(self.frames))
        errors = [np.abs(a.astype(int) - b).mean() for a, b in zip(out, self.frames)]
        self.assertLess(max(errors), 6)
        self.assertEqual(client.probe(self.tmp / "out.mp4")[:3], (640, 256, "30/1"))
        self.assertEqual(audio_md5(self.tmp / "in.mp4"), audio_md5(self.tmp / "out.mp4"))
        for size, body in self.bodies:
            self.assertLess(size, 10_000_000)
            self.assertEqual(body["policy"]["executionTimeout"], 7_200_000)
            self.assertEqual(len(body["input"]["reference_images"]), 1)

    def test_resume_only_sends_what_is_missing(self):
        with mock.patch.object(worker, "pipe", fake_pipe(self.calls, fail_on=3)), \
                self.assertRaises(SystemExit):
            self.run_client()
        self.run_client()
        total = len(self.calls)
        self.run_client()
        self.assertEqual(len(self.calls), total)
        jobs = [json.dumps(b["input"], sort_keys=True) for _, b in self.bodies]
        self.assertEqual(len(jobs) - len(set(jobs)), 1)  # only the failed one is sent again

    def test_partial_range(self):
        out = self.run_client("--start", "20", "--end", "50")
        self.assertEqual(len(out), 30)
        errors = [np.abs(a.astype(int) - b).mean() for a, b in zip(out, self.frames[20:50])]
        self.assertLess(max(errors), 6)

    def test_chunks_cover_each_shot_once(self):
        self.assertEqual(client.find_cuts(self.frames), [30])
        for length in range(1, 300):
            covered = [f for a, b, kept in client.make_chunks(7, 7 + length, 81, 5) for f in range(a + kept, b)]
            self.assertEqual(covered, list(range(7, 7 + length)))


if __name__ == "__main__":
    unittest.main()
