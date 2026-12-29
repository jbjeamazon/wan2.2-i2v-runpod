"""
CPU tests for the V2V worker and tools/restyle_video.py. No GPU, weights or
RunPod account needed:  python -m unittest tests.test_v2v
"""

import asyncio
import base64
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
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
    sound = ["-f", "lavfi", "-t", str(total / 30), "-i",
             "aevalsrc='0.5*sin(2*PI*(300+400*t)*t)'"] if audio else []
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{width}x{height}", "-r", "30", "-i", "-", *sound, "-c:v", "libx264",
                    "-crf", "10", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path)],
                   input=b"".join(f.tobytes() for f in frames), check=True)
    return frames


def fake_pipe(calls, fail_on=None):
    """Stands in for the model: returns its conditioning video unchanged."""
    class Pipe:
        scheduler = SimpleNamespace(config={})

        def prepare_masks(self):
            pass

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
                      mock.patch.object(worker.runpod.serverless, "progress_update")):
            patch.start()
            self.addCleanup(patch.stop)
        scheduler = mock.patch("diffusers.UniPCMultistepScheduler.from_config")
        self.from_config = scheduler.start()
        self.addCleanup(scheduler.stop)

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
        brightness = [np.asarray(f).mean() for f in self.calls[0]["video"]]
        self.assertTrue(all(abs(b - 200) < 3 for b in brightness[:3]) and brightness[3] < 190, brightness)

    def test_settings_reach_the_model(self):
        image = client.b64_image(np.zeros((32, 32, 3), np.uint8))
        for resolution, shift in (("480p", 3.0), ("720p", 5.0)):
            out = worker.handler({"input": {
                "video": self.clip(5), "prompt": "p", "negative_prompt": "n", "reference_images": [image] * 2,
                "num_inference_steps": 7, "guidance_scale": 2.5, "conditioning_scale": 0.6, "seed": 9,
                "fps": 24, "resolution": resolution}})
            kw = self.calls[-1]
            self.assertEqual((kw["prompt"], kw["negative_prompt"], len(kw["reference_images"]),
                              kw["num_inference_steps"], kw["guidance_scale"], kw["conditioning_scale"],
                              kw["generator"].initial_seed()), ("p", "n", 2, 7, 2.5, 0.6, 9))
            self.assertEqual(self.from_config.call_args.kwargs["flow_shift"], shift)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "o.mp4"
                path.write_bytes(base64.b64decode(out["video_base64"]))
                self.assertEqual(client.probe(path).fps, 24)

    def test_control_signals(self):
        dark = np.full((64, 64, 3), (20, 30, 10), np.uint8)
        dark[16:48, 16:48] = (120, 90, 60)
        gray = worker.make_control(dark, "gray", 0.7)
        self.assertTrue((gray[..., 0] == gray[..., 2]).all())
        self.assertGreater(gray[0, 0, 0], worker.make_control(dark, "gray", 1.0)[0, 0, 0])
        edges = worker.make_control(dark, "edges", 1.0)
        self.assertEqual((edges[14:18].max(), edges[:8].max(), edges[28:36, 28:36].max()), (255, 0, 0))
        self.assertTrue((worker.make_control(dark, "raw", 1.0) == dark).all())

    def test_response_size_is_limited(self):
        noise = list(np.random.default_rng(0).integers(0, 255, (5, 128, 160, 3), np.uint8))
        full = len(worker.encode_video(noise, 30))
        with mock.patch.object(worker, "MAX_RESPONSE_BYTES", full // 2):
            self.assertLessEqual(len(worker.encode_video(noise, 30)), full // 2)

    def test_volume_replaces_the_base_image_cache(self):
        with tempfile.TemporaryDirectory() as volume:
            env = {**os.environ, "HF_HOME": "/workspace/.cache/huggingface/", "V2V_VOLUME": volume}
            home = subprocess.run(
                [sys.executable, "-c", "import handler_v2v; from huggingface_hub import constants as c; print(c.HF_HUB_CACHE)"],
                cwd=ROOT, env=env, check=True, capture_output=True, text=True).stdout.split()[-1]
            self.assertEqual(home, f"{volume}/huggingface/hub")

    def test_jobs_run_off_the_event_loop_one_at_a_time(self):
        active, most, ticks = [0], [0], [0]

        def slow(job, *_):
            active[0] += 1
            most[0] = max(most[0], active[0])
            time.sleep(0.2)
            active[0] -= 1
            return job

        async def main():
            async def tick():
                while True:
                    ticks[0] += 1
                    await asyncio.sleep(0.01)
            ticker = asyncio.create_task(tick())
            out = await asyncio.gather(worker.async_handler(1), worker.async_handler(2))
            ticker.cancel()
            return out

        with mock.patch.object(worker, "handler", slow):
            self.assertEqual(asyncio.run(main()), [1, 2])
        self.assertEqual(most[0], 1)
        self.assertGreater(ticks[0], 10)

    def test_cancelling_reaches_running_and_waiting_jobs(self):
        started, stopped = [], []

        def generate(job):
            started.append(job)
            stopped.append(worker._cancelled.wait(5))
            return {}

        async def main():
            tasks = [asyncio.create_task(worker.async_handler(i)) for i in (1, 2)]
            await asyncio.sleep(0.2)
            for task in reversed(tasks):
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        with mock.patch.object(worker, "handler", generate):
            asyncio.run(main())
        self.assertEqual((started, stopped), ([1], [True]))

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

    def run_tiny(self, frames, references, kept):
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
            make_clip(path, (frames,), size=(160, 64), audio=False)
            video = base64.b64encode(path.read_bytes()).decode()
        masks = []
        original = pipeline.transformer.forward

        def spy(*a, **kw):
            masks.append(kw["control_hidden_states"][0, 32:].float().mean((0, 2, 3)).tolist())
            return original(*a, **kw)

        pipeline.transformer.forward = spy
        with mock.patch.object(worker, "pipe", pipeline), \
                mock.patch.dict(worker.MAX_AREA, {"480p": 160 * 64}), \
                mock.patch.object(worker.runpod.serverless, "progress_update"):
            out = worker.handler({"input": {"video": video, "prompt": "anime", "num_inference_steps": 2,
                                            "reference_images": [image] * references,
                                            "keep_frames": [image] * kept}})
        self.assertNotIn("error", out)
        decoded = worker.read_video(base64.b64decode(out["video_base64"]))
        self.assertEqual([f.shape for f in decoded], [(64, 160, 3)] * frames)
        self.assertNotIn("prepare_masks", vars(pipeline))
        return masks[0]

    def test_cancelled_job_stops_at_the_next_step(self):
        real, steps = worker.stop_if_cancelled, []

        def cancel_after_first(*args):
            steps.append(1)
            worker._cancelled.set()
            return real(*args)

        self.addCleanup(worker._cancelled.clear)
        with mock.patch.object(worker, "stop_if_cancelled", cancel_after_first), \
                self.assertRaisesRegex(AssertionError, "cancelled"):
            self.run_tiny(5, 0, 0)
        self.assertEqual(len(steps), 1)

    def test_all_kept_latents_are_marked_kept(self):
        # 1 reference, then 5 kept frames = 2 latents, then 19 more frames = 5 latents (padded to 25 frames)
        self.assertEqual(self.run_tiny(24, 1, 5), [0, 0, 0, 1, 1, 1, 1, 1])

    def test_more_references_than_latents(self):
        self.assertEqual(self.run_tiny(6, 5, 0)[:5], [0] * 5)


class ClientTest(unittest.TestCase):
    """Runs the real client against a local stand-in for RunPod's API and the real handler."""

    def setUp(self):
        self.calls, self.bodies, self.cancelled, self.jobs = [], [], [], {}
        self.run_reply = lambda n: 200          # HTTP answer to the n-th submission
        self.status_reply = lambda job, n: None  # overrides the n-th status answer; "drop" cuts the line
        polls = {}
        test = self

        class Api(BaseHTTPRequestHandler):
            def reply(self, body, code=200):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                if "/cancel/" in self.path:
                    test.cancelled.append(self.path.rsplit("/", 1)[1])
                    return self.reply({})
                body = json.loads(raw)
                test.bodies.append((len(raw), body))
                output = worker._locked_handler({"input": body["input"]})
                # RunPod reports a handler's "error" as a failed job.
                state = {"status": "FAILED", **output} if "error" in output else {"status": "COMPLETED", "output": output}
                job = f"j{len(test.bodies)}"
                test.jobs[job] = state
                code = test.run_reply(len(test.bodies))
                if code == "drop":
                    self.close_connection = True
                    return
                self.reply({"id": job}, code)

            def do_GET(self):
                job = self.path.rsplit("/", 1)[1]
                polls[job] = polls.get(job, 0) + 1
                override = test.status_reply(job, polls[job])
                if override == "cut":  # an error page that breaks off
                    self.send_response(502)
                    self.send_header("Content-Length", "500")
                    self.end_headers()
                    self.wfile.write(b"x")
                    self.close_connection = True
                    return
                if override == "drop":
                    self.close_connection = True
                    return
                if job not in test.jobs:
                    return self.reply({}, 404)
                self.reply(override or test.jobs[job])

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

    def argv(self, *extra, source="in.mp4"):
        return ["restyle", str(self.tmp / source), str(self.tmp / "out.mp4"), "--endpoint", "e",
                "--api", self.api, "--poll", "0.01", "--chunk", "21", "--width", "640",
                "--control", "raw", "--shadow-lift", "1", *extra]

    def run_client(self, *extra, **kw):
        with mock.patch.object(sys, "argv", self.argv(*extra, **kw)):
            client.main()
        return client.read_frames(self.tmp / "out.mp4", 320, 128)

    def ffmpeg(self, *args):
        subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)

    def assert_same(self, out, frames):
        self.assertEqual(len(out), len(frames))
        self.assertLess(max(np.abs(a.astype(int) - b).mean() for a, b in zip(out, frames)), 6)

    def test_full_video_keeps_every_frame_in_place(self):
        reference = self.tmp / "ref.png"
        cv2.imwrite(str(reference), np.zeros((32, 32, 3), np.uint8))
        out = self.run_client("--style-video", str(self.tmp / "in.mp4"), "--workers", "2", "--reference",
                              str(reference), "--steps", "7", "--strength", "0.6", "--guidance", "2.5", "--seed", "9")
        self.assert_same(out, self.frames)
        info = client.probe(self.tmp / "out.mp4")
        self.assertEqual((info.width, info.height, info.rate), (640, 256, "30/1"))
        self.assertEqual(audio_md5(self.tmp / "in.mp4"), audio_md5(self.tmp / "out.mp4"))
        self.assertEqual(len(self.bodies), 5)
        chunks = {(0, 21, 0), (16, 30, 5), (30, 51, 0), (46, 67, 5), (62, 75, 5)}
        for size, body in self.bodies:
            sent = body["input"]
            self.assertLess(size, 10_000_000)
            self.assertEqual(body["policy"]["executionTimeout"], 7_200_000)
            self.assertEqual((sent["num_inference_steps"], sent["conditioning_scale"], sent["guidance_scale"],
                              sent["seed"]), (7, 0.6, 2.5, 9))
            video = [f[..., ::-1] for f in worker.read_video(base64.b64decode(sent["video"]))]
            errors = {c: np.mean([np.abs(a.astype(int) - b).mean() for a, b in zip(video, self.frames[c[0]:c[1]])])
                      for c in chunks if c[1] - c[0] == len(video) and c[2] == len(sent["keep_frames"])}
            begin, end, kept = chunk = min(errors, key=errors.get)
            chunks.remove(chunk)
            images = [np.array(worker.decode_image(x))[..., ::-1] for x in sent["keep_frames"]]
            for number, image in enumerate(images, begin):
                image = cv2.resize(image, (320, 128), interpolation=cv2.INTER_AREA).astype(int)
                distance = [np.abs(image - frame).mean() for frame in self.frames]
                self.assertEqual(int(np.argmin(distance)), number)
            style, extra = [np.array(worker.decode_image(x))[..., ::-1] for x in sent["reference_images"]]
            self.assertLess(np.abs(style.astype(int) - self.frames[(begin + kept + end) // 2]).mean(), 4)
            self.assertEqual(extra.max(), 0)
        self.assertEqual(chunks, set())

    def test_resume_only_sends_what_is_missing(self):
        with mock.patch.object(worker, "pipe", fake_pipe(self.calls, fail_on=3)), \
                self.assertRaisesRegex(SystemExit, "simulated failure"):
            self.run_client()
        self.assertEqual(len(self.calls), 3)  # nothing is submitted after the failure
        self.run_client()
        total = len(self.calls)
        self.assertEqual(total, 6)
        self.run_client()
        self.assertEqual(len(self.calls), total)
        for change in (["--seed", "7"], ["--prompt", "other"]):  # a changed setting must not reuse old frames
            total += 5
            self.run_client(*change)
            self.assertEqual(len(self.calls), total)

    def test_dropped_connections_do_not_lose_or_repeat_jobs(self):
        self.status_reply = lambda job, n: {1: "drop", 2: "cut"}.get(n)
        with mock.patch.object(client.interrupted, "wait", return_value=False):
            self.assert_same(self.run_client(), self.frames)
        self.assertEqual(len(self.bodies), 5)

    def test_unclear_submission_is_never_repeated(self):
        for answer in (502, "drop"):
            self.bodies.clear()
            self.run_reply = lambda n, answer=answer: answer
            with self.assertRaisesRegex(SystemExit, "may have started"):
                self.run_client()
            self.assertEqual(len(self.bodies), 1)

    def test_dry_run_submits_nothing(self):
        with mock.patch.object(sys, "argv", self.argv("--dry-run")):
            client.main()
        self.assertEqual(self.bodies, [])

    def test_vanished_new_job_is_not_paid_for_again(self):
        self.status_reply = lambda job, n: self.jobs.pop(job, None) and None
        with self.assertRaisesRegex(SystemExit, "404"):
            self.run_client()
        self.assertEqual(len(self.bodies), 1)

    def test_failed_cancel_keeps_the_job_on_record(self):
        record = self.tmp / "x.job"
        record.write_text("j1")
        with mock.patch.object(client, "call", side_effect=RuntimeError("offline")):
            client.cancel("b", "k", "j1", record)
        self.assertTrue(record.exists())

    def test_job_left_by_a_killed_run_is_picked_up(self):
        self.status_reply = lambda job, n: {"status": "IN_PROGRESS"}
        process = subprocess.Popen([sys.executable, str(ROOT / "tools" / "restyle_video.py"), *self.argv()[1:]],
                                   stdout=subprocess.DEVNULL)
        self.wait_for(lambda: list(self.tmp.glob("out.work/*.job")))
        process.kill()
        process.wait()
        self.status_reply = lambda job, n: None
        self.assert_same(self.run_client(), self.frames)
        self.assertEqual(len(self.bodies), 5)

    def test_lost_result_is_submitted_again(self):
        self.test_job_left_by_a_killed_run_is_picked_up()
        work = self.tmp / "out.work"
        chunk = sorted(work.glob("*.mp4"))[0]
        chunk.unlink()
        chunk.with_suffix(".job").write_text("gone")
        self.run_client()
        self.assertEqual(len(self.bodies), 6)

    def wait_for(self, condition):
        deadline = time.time() + 20
        while not condition():
            self.assertLess(time.time(), deadline, "timed out")
            time.sleep(0.02)

    def test_ctrl_c_cancels_and_submits_nothing_more(self):
        for state in ({"status": "IN_PROGRESS"}, "drop"):
            self.bodies.clear()
            self.cancelled.clear()
            self.status_reply = lambda job, n, state=state: state
            process = subprocess.Popen([sys.executable, str(ROOT / "tools" / "restyle_video.py"), *self.argv()[1:]],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            self.wait_for(lambda: list(self.tmp.glob("out.work/*.job")))
            time.sleep(0.3)
            process.send_signal(signal.SIGINT)
            _, errors = process.communicate(timeout=15)
            self.assertIn("Stopped: interrupted", errors)
            self.assertEqual((len(self.bodies), self.cancelled), (1, ["j1"]))
            self.assertEqual(list(self.tmp.glob("out.work/*.job")), [])

    def test_only_running_time_counts_as_timeout(self):
        clock = [0.0]

        def sleep(seconds):
            clock[0] += 600
            return False

        with mock.patch.object(client, "time", SimpleNamespace(time=lambda: clock[0])), \
                mock.patch.object(client.interrupted, "wait", side_effect=sleep):
            self.status_reply = lambda job, n: {"status": "IN_QUEUE"} if n < 40 else None
            self.assertEqual(len(self.run_client("--end", "10")), 10)
            self.assertEqual(self.cancelled, [])
            self.status_reply = lambda job, n: {"status": "IN_PROGRESS"}
            with self.assertRaisesRegex(SystemExit, "job cancelled"):
                self.run_client("--end", "11")
            self.assertEqual(self.cancelled, ["j2"])

    def test_partial_range(self):
        self.assert_same(self.run_client("--start", "20", "--end", "50"), self.frames[20:50])

        def sound(path, start):
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ss", str(start), "-t", "0.3", "-ac", "1",
                                  "-ar", "16000", "-f", "s16le", "-"], check=True, capture_output=True).stdout
            samples = np.frombuffer(raw, np.int16)
            return np.abs(np.fft.rfft(samples * np.hanning(len(samples)), 16000)).argmax()

        source = sound(self.tmp / "in.mp4", 20 / 30 + 0.3)
        self.assertLess(abs(sound(self.tmp / "out.mp4", 0.3) - source), 40)
        self.assertGreater(abs(sound(self.tmp / "in.mp4", 0.3) - source), 200)

    def test_empty_range(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.run_client("--end", "0")
        self.assertEqual(self.bodies, [])

    def test_rotated_phone_video_stays_upright(self):
        self.ffmpeg("-display_rotation", "90", "-i", self.tmp / "in.mp4", "-c", "copy", self.tmp / "phone.mp4")
        self.run_client("--end", "10", source="phone.mp4")
        info = client.probe(self.tmp / "out.mp4")
        self.assertEqual((info.width, info.height), (640, 1600))
        self.assert_same(client.read_frames(self.tmp / "out.mp4", 128, 320),
                         client.read_frames(self.tmp / "phone.mp4", 128, 320)[:10])

    def test_variable_frame_rate_is_refused(self):
        self.ffmpeg("-i", self.tmp / "in.mp4", "-vf", "select='lt(n,30)+not(mod(n,3))'", "-fps_mode", "vfr",
                    "-c:a", "copy", self.tmp / "vfr.mp4")
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            self.run_client(source="vfr.mp4")
        self.assertEqual(self.bodies, [])

    def test_long_sound_and_late_picture_are_kept(self):
        self.ffmpeg("-i", self.tmp / "in.mp4", "-f", "lavfi", "-t", "4", "-i", "sine=440", "-map", "0:v",
                    "-map", "1:a", "-c:v", "copy", "-c:a", "aac", self.tmp / "long.mp4")
        self.assert_same(self.run_client(source="long.mp4"), self.frames)
        self.assertEqual(audio_md5(self.tmp / "long.mp4"), audio_md5(self.tmp / "out.mp4"))
        self.ffmpeg("-itsoffset", "0.5", "-i", self.tmp / "in.mp4", "-i", self.tmp / "long.mp4", "-map", "0:v",
                    "-map", "1:a", "-c", "copy", self.tmp / "late.mp4")
        self.assertAlmostEqual(client.probe(self.tmp / "late.mp4").offset, 0.5, delta=0.05)
        self.assert_same(self.run_client(source="late.mp4"), self.frames)
        self.assertAlmostEqual(client.probe(self.tmp / "out.mp4").offset, 0.5, delta=0.05)
        self.assertEqual(audio_md5(self.tmp / "late.mp4"), audio_md5(self.tmp / "out.mp4"))

    def test_oversized_chunk_stops_before_more_is_paid(self):
        noise = list(np.random.default_rng(0).integers(0, 255, (5, 128, 160, 3), np.uint8))
        full = len(client.b64_video(noise, "30/1", 10**9))
        self.assertLessEqual(len(client.b64_video(noise, "30/1", full // 2)), full // 2)
        with mock.patch.object(client, "MAX_REQUEST_BYTES", 2000), self.assertRaisesRegex(SystemExit, "too large"):
            self.run_client()
        self.assertEqual(self.bodies, [])

    def test_chunks_cover_each_shot_once(self):
        self.assertEqual(client.find_cuts(self.frames), [30])
        for length in range(1, 300):
            covered = [f for a, b, kept in client.make_chunks(7, 7 + length, 81, 5) for f in range(a + kept, b)]
            self.assertEqual(covered, list(range(7, 7 + length)))


if __name__ == "__main__":
    unittest.main()
