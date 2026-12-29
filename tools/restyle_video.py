#!/usr/bin/env python3
"""
Restyle a whole video through the V2V endpoint (handler_v2v.py).

Finds the camera cuts, sends each shot in overlapping chunks, rejoins the
result frame for frame, scales it up and copies the original audio unchanged.

    export RUNPOD_API_KEY=...
    python tools/restyle_video.py input.mp4 output.mp4 --endpoint ENDPOINT_ID \\
        --style-video already_styled.mp4 --prompt "1990s cel animation, ..."

Finished chunks are cached in --work-dir, so a re-run after an interruption
only pays for what is missing. Ctrl-C cancels the running jobs and stops. Use --dry-run to see the plan first, and
--start/--end to try a few seconds before paying for the full video.

Needs: ffmpeg, ffprobe, numpy, opencv-python-headless.
"""

import argparse
import base64
import hashlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

API = "https://api.runpod.ai/v2"
MAX_REQUEST_BYTES = 9_500_000  # RunPod rejects /run bodies above 10 MB
QUEUE_LIMIT = 24 * 3600
SEND_AREA = {"480p": 480 * 832, "720p": 720 * 1280}
DEFAULT_PROMPT = (
    "1990s Japanese automotive racing anime OVA, hand-painted cel animation, "
    "crisp dark hand-inked outlines, clean two-tone cel shading with hard-edged shadows, "
    "detailed mechanical illustration, painted night city background, deep midnight blue shadows, "
    "cobalt blue neon underglow, saturated red taillights, warm amber streetlights, "
    "mature realistically proportioned anime characters with clearly drawn faces"
)


# ---------------------------------------------------------------------------
# Video input
# ---------------------------------------------------------------------------

def probe(path):
    """Displayed width and height, frame rate as text and number, average rate, video start offset."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate,avg_frame_rate,sample_aspect_ratio,start_time"
         ":stream_side_data=rotation:format=start_time", "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout
    info = json.loads(out)
    if not info.get("streams"):
        sys.exit(f"{path} has no video")
    stream = info["streams"][0]

    def number(text, separator="/"):
        try:
            top, bottom = str(text).split(separator)
            return float(top) / float(bottom)
        except (ValueError, ZeroDivisionError):
            return 0.0

    def seconds(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    width, height = stream["width"], stream["height"]
    width = round(width * (number(stream.get("sample_aspect_ratio"), ":") or 1.0))
    # ffmpeg turns phone footage upright when it decodes, so its size must be turned too.
    rotation = next((s["rotation"] for s in stream.get("side_data_list", []) if "rotation" in s), 0)
    if round(float(rotation)) % 180 == 90:
        width, height = height, width
    return SimpleNamespace(
        width=width, height=height, rate=stream["r_frame_rate"], fps=number(stream["r_frame_rate"]),
        average_fps=number(stream.get("avg_frame_rate")),
        offset=max(0.0, seconds(stream.get("start_time")) - seconds(info.get("format", {}).get("start_time"))))


def stream_frames(path, width, height):
    """Yield every frame of a video as a BGR array, scaled to width x height."""
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-fps_mode", "passthrough",
         "-vf", f"scale={width}:{height}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE)
    size = width * height * 3
    try:
        while len(buf := proc.stdout.read(size)) == size:
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
        proc.stdout.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg could not read {path}")
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def read_frames(path, width, height):
    return list(stream_frames(path, width, height))


def load_range(path, width, height, start, end, store):
    """
    Put frames start..end of a video in the file `store` instead of in memory.
    Returns an array indexed by frame number (frames outside the range are blank)
    and a thumbnail of every frame.
    """
    thumbs, size = [], width * height * 3
    with open(store, "wb") as f:
        for i, frame in enumerate(stream_frames(path, width, height)):
            thumbs.append(thumbnail(frame))
            if start <= i and (end is None or i < end):
                f.seek(i * size)
                f.write(frame.tobytes())
        f.truncate(len(thumbs) * size)
    if not thumbs:
        sys.exit(f"{path} has no readable frames")
    return np.memmap(store, np.uint8, "r", shape=(len(thumbs), height, width, 3)), thumbs


def thumbnail(frame):
    return cv2.resize(frame, (80, 32), interpolation=cv2.INTER_AREA)


def find_cuts(frames, threshold=9.0, ratio=2.5):
    """Frame numbers where a new shot starts: a jump that stands out from its neighbours."""
    small = [thumbnail(f).astype(np.int16) for f in frames]
    diff = np.array([0.0] + [np.abs(b - a).mean() for a, b in zip(small, small[1:])])
    cuts = []
    for i in range(1, len(diff)):
        near = np.r_[diff[max(1, i - 6):max(1, i - 1)], diff[i + 2:i + 7]]
        base = np.median(near) if len(near) else 0.0
        is_peak = diff[i] >= diff[max(0, i - 2):i + 3].max()
        if diff[i] > threshold and is_peak and diff[i] > ratio * base:
            cuts.append(i)
    return cuts


def make_shots(cuts, start, end, min_length):
    """(first, last+1) ranges covering start..end; very short pieces join the previous shot."""
    edges = [start]
    for cut in sorted(set(cuts)):
        if start < cut < end and cut - edges[-1] >= min_length:
            edges.append(cut)
    if len(edges) > 1 and end - edges[-1] < min_length:
        edges.pop()
    edges.append(end)
    return list(zip(edges, edges[1:]))


def make_chunks(first, last, size, overlap):
    """(from, to, kept) pieces of one shot; `kept` leading frames repeat the previous piece."""
    chunks, pos = [(first, min(first + size, last), 0)], min(first + size, last)
    while pos < last:
        begin = pos - overlap
        pos = min(begin + size, last)
        chunks.append((begin, pos, overlap))
    return chunks


# ---------------------------------------------------------------------------
# Endpoint
# ---------------------------------------------------------------------------

class HttpError(RuntimeError):
    def __init__(self, code, detail):
        super().__init__(f"RunPod answered HTTP {code}: {detail!r}")
        self.code = code


stop = threading.Event()       # submit nothing more
interrupted = threading.Event()  # also cancel the jobs that are running


def call(url, key, body=None, patience=60.0):
    """One API request. Failures are retried for `patience` seconds, except where that could bill twice."""
    submitting = url.endswith("/run")
    request = urllib.request.Request(
        url, data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    give_up, delay = time.time() + patience, 2.0
    while True:
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read(300)
            except (OSError, http.client.HTTPException):
                detail = b""  # the line was cut while sending the error page
            error = HttpError(exc.code, detail)
            if exc.code != 429 and (submitting or exc.code < 500):
                if submitting and exc.code >= 500:
                    raise RuntimeError(f"{error}. The job may have started anyway: check the endpoint's "
                                       "requests in the RunPod console before running again.") from exc
                raise error from exc
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as exc:
            error = exc
            if submitting:
                raise RuntimeError(f"Connection lost while submitting ({exc}). The job may have started anyway: "
                                   "check the endpoint's requests in the RunPod console before running again.") from exc
        if time.time() + delay > give_up or interrupted.wait(delay):
            raise RuntimeError(f"No usable answer from RunPod: {error}") from error
        delay = min(delay * 2, 30.0)


def run_job(args, key, payload, label, id_file):
    """Submit a job (or pick up the one an earlier run left behind) and wait for its result."""
    base = f"{args.api}/{args.endpoint}"
    resumed = id_file.exists()
    if resumed:
        job = id_file.read_text().strip()
        print(f"  {label}: picking up job {job}", flush=True)
    else:
        if stop.is_set():
            raise Stopped()
        # Without an explicit policy RunPod stops a job after the endpoint's default limit.
        body = {"input": payload, "policy": {"executionTimeout": args.timeout * 1000}}
        job = call(f"{base}/run", key, body)["id"]
        id_file.write_text(job)

    submitted, started, last, hinted = time.time(), None, None, False
    while True:
        try:
            state = call(f"{base}/status/{job}", key, patience=args.timeout)
        except HttpError as exc:
            if exc.code != 404:
                raise
            id_file.unlink()
            if resumed:  # RunPod deletes results after a while
                print(f"  {label}: job {job} is no longer available", flush=True)
                return run_job(args, key, payload, label, id_file)
            raise
        except RuntimeError:
            if not interrupted.is_set():
                raise
            cancel(base, key, job, id_file)
            raise Stopped() from None
        status, output = state["status"], state.get("output")
        if status != last:
            last = status
            print(f"  {label}: {status.lower().replace('_', ' ')}", flush=True)
        if status == "COMPLETED":
            if isinstance(output, dict) and "video_base64" in output:
                return output
            id_file.unlink()
            raise RuntimeError(f"{label}: {output.get('error') if isinstance(output, dict) else 'no video returned'}")
        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            id_file.unlink()
            if resumed:
                return run_job(args, key, payload, label, id_file)
            raise RuntimeError(f"{label}: job {status}: {state.get('error', '')}")

        # Waiting in the queue is free, so only the running time counts against --timeout.
        now = time.time()
        if status == "IN_PROGRESS":
            started = started or now
        elif not hinted and now - submitted > 1800:
            hinted = True
            print(f"  {label}: still queued after 30 minutes; check the endpoint's workers in RunPod", flush=True)
        if started and now - started > args.timeout + 120 or now - submitted > QUEUE_LIMIT + args.timeout:
            cancel(base, key, job, id_file)
            raise RuntimeError(f"{label}: no result in time, job cancelled")
        if interrupted.wait(args.poll):
            cancel(base, key, job, id_file)
            raise Stopped()


def cancel(base, key, job, id_file):
    try:
        call(f"{base}/cancel/{job}", key, {}, patience=0)
        id_file.unlink(missing_ok=True)
    except (RuntimeError, OSError) as exc:
        print(f"  Could not cancel job {job}, cancel it in the RunPod console: {exc}", flush=True)


class Stopped(Exception):
    """The run is ending for a reason reported elsewhere."""


# ---------------------------------------------------------------------------
# Restyling
# ---------------------------------------------------------------------------

def b64_image(frame, quality=95):
    return base64.b64encode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]).decode()


def b64_video(frames, rate, budget):
    height, width = frames[0].shape[:2]
    for crf in (10, 15, 20, 25, 30, 35):
        data = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
             "-r", rate, "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
             "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "-"],
            input=b"".join(f.tobytes() for f in frames), check=True, capture_output=True).stdout
        encoded = base64.b64encode(data).decode()
        if len(encoded) <= budget:
            return encoded
    raise RuntimeError("A chunk is too large to send. Use smaller --reference images, or lower --chunk.")


def restyle_shot(args, key, number, shot, source, styled, extra_refs, rate, fps):
    """Restyle one shot, chunk by chunk, saving each finished frame as a PNG."""
    previous = []
    for part, (begin, end, kept) in enumerate(make_chunks(*shot, args.chunk, args.overlap)):
        label = f"shot {number} part {part + 1} (frames {begin}-{end - 1})"
        references = list(extra_refs)
        if styled is not None:
            references.insert(0, b64_image(styled[(begin + kept + end) // 2]))
        payload = {
            "prompt": args.prompt, "resolution": args.resolution, "control": args.control,
            "conditioning_scale": args.strength, "guidance_scale": args.guidance,
            "num_inference_steps": args.steps, "shadow_lift": args.shadow_lift,
            "seed": args.seed, "fps": fps, "reference_images": references,
            "keep_frames": [b64_image(f, 98) for f in previous[len(previous) - kept:]] if kept else [],
        }
        if args.negative_prompt:
            payload["negative_prompt"] = args.negative_prompt
        payload["video"] = b64_video(source[begin:end], rate, MAX_REQUEST_BYTES - len(json.dumps(payload)))

        # The cache key covers every input, so changing a setting never reuses old frames.
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]
        cached = args.work_dir / f"{begin:06d}-{end:06d}-{digest}.mp4"
        if cached.exists():
            print(f"  {label}: cached", flush=True)
        else:
            id_file = cached.with_suffix(".job")
            output = run_job(args, key, payload, label, id_file)
            partial = cached.with_suffix(".part")
            partial.write_bytes(base64.b64decode(output["video_base64"]))
            partial.replace(cached)
            id_file.unlink(missing_ok=True)

        size = probe(cached)
        previous = read_frames(cached, size.width, size.height)
        if len(previous) != end - begin:
            cached.unlink()
            raise RuntimeError(f"{label}: expected {end - begin} frames, got {len(previous)}")
        for offset in range(kept, len(previous)):
            cv2.imwrite(str(args.work_dir / "frames" / f"{begin + offset:06d}.png"), previous[offset])


def assemble(args, video, start, end):
    out_w = args.width
    out_h = int(round(out_w * video.height / video.width / 2)) * 2
    command = ["ffmpeg", "-v", "error", "-y"]
    full = args.start == 0 and args.end is None
    late_start = full and video.offset > 0.001
    if late_start:  # the picture starts after the sound, keep it that way
        command += ["-itsoffset", f"{video.offset:.6f}"]
    command += ["-framerate", video.rate, "-start_number", str(start),
               "-i", str(args.work_dir / "frames" / "%06d.png")]
    if not full:
        command += ["-ss", f"{start / video.fps + video.offset:.6f}", "-t", f"{(end - start) / video.fps:.6f}"]
    # No frame limit here: it would also cut off sound that outlasts the picture.
    command += ["-i", str(args.input), "-map", "0:v", "-map", "1:a?",
                *(["-fps_mode", "passthrough"] if late_start else []),
                # The original audio is copied bit for bit; only a partial test range is re-encoded.
                "-c:a", "copy" if full else "aac",
                "-vf", f"scale={out_w}:{out_h}:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p",
                "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-tune", "animation",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                "-movflags", "+faststart", str(args.output)]
    subprocess.run(command, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--endpoint", help="RunPod endpoint ID running handler_v2v.py")
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--negative-prompt")
    p.add_argument("--style-video", type=Path,
                   help="already styled version with the same frames; its middle frame guides each chunk")
    p.add_argument("--reference", type=Path, action="append", default=[], help="style image for every chunk (repeatable)")
    p.add_argument("--resolution", choices=("480p", "720p"), default="480p")
    p.add_argument("--control", choices=("gray", "edges", "raw"), default="gray")
    p.add_argument("--strength", type=float, default=1.0, help="how strictly to follow the source structure")
    p.add_argument("--guidance", type=float, default=5.0)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--shadow-lift", type=float, default=0.7, help="brightens dark footage for the model; 1.0 is off")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--start", type=int, default=0, help="first frame")
    p.add_argument("--end", type=int, help="frame to stop before")
    p.add_argument("--cuts", help="comma-separated first frames of each shot, instead of detecting them")
    p.add_argument("--min-shot", type=int, default=8)
    p.add_argument("--chunk", type=int, default=81, help="frames per request (up to 121)")
    p.add_argument("--overlap", type=int, default=5, help="finished frames carried into the next chunk")
    p.add_argument("--width", type=int, default=3840, help="width of the final video")
    p.add_argument("--workers", type=int, default=1, help="shots to run at the same time")
    p.add_argument("--work-dir", type=Path)
    p.add_argument("--timeout", type=int, default=7200, help="longest GPU time for one chunk, in seconds")
    p.add_argument("--poll", type=float, default=10.0, help=argparse.SUPPRESS)
    p.add_argument("--api", default=API, help=argparse.SUPPRESS)
    p.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    args = p.parse_args()

    if not 0 < args.overlap < args.chunk <= 121:
        p.error("--chunk must be at most 121 and larger than --overlap")
    key = os.environ.get("RUNPOD_API_KEY")
    if not args.dry_run and not (key and args.endpoint):
        p.error("set RUNPOD_API_KEY and pass --endpoint (or use --dry-run)")

    args.work_dir = args.work_dir or args.output.with_suffix(".work")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        restyle(p, args, key, Path(tmp))


def restyle(p, args, key, tmp):
    video = probe(args.input)
    scale = min(1.0, (SEND_AREA[args.resolution] / (video.width * video.height)) ** 0.5)
    send = (max(2, round(video.width * scale / 2) * 2), max(2, round(video.height * scale / 2) * 2))
    source, thumbs = load_range(args.input, *send, args.start, args.end, tmp / "source.raw")
    total = len(source)
    end = total if args.end is None else min(args.end, total)
    if not 0 <= args.start < end:
        p.error(f"the frame range is empty; the video has {total} frames")
    if video.average_fps and abs(total / video.fps - total / video.average_fps) > 0.1:
        p.error("this video has a variable frame rate, so sound and picture would drift apart. Convert it first:\n"
                f"  ffmpeg -i {args.input} -vf fps=30 -crf 12 -c:a copy constant.mp4")

    styled = None
    if args.style_video:
        styled, styled_thumbs = load_range(args.style_video, *send, args.start, args.end, tmp / "styled.raw")
        if len(styled_thumbs) != total:
            p.error(f"--style-video has {len(styled_thumbs)} frames but the input has {total}")

    cuts = [int(x) for x in args.cuts.split(",")] if args.cuts else find_cuts(thumbs)
    shots = make_shots(cuts, args.start, end, args.min_shot)
    jobs = sum(len(make_chunks(*s, args.chunk, args.overlap)) for s in shots)
    print(f"{end - args.start} frames at {video.fps:g} fps: {len(shots)} shots, {jobs} GPU jobs")
    for i, (a, b) in enumerate(shots, 1):
        print(f"  shot {i}: frames {a}-{b - 1} ({a / video.fps:.2f}-{b / video.fps:.2f} s)")
    if args.dry_run:
        return

    shutil.rmtree(args.work_dir / "frames", ignore_errors=True)
    (args.work_dir / "frames").mkdir(parents=True)
    extra_refs = []
    for path in args.reference:
        image = cv2.imread(str(path))
        if image is None:
            p.error(f"cannot read the reference image {path}")
        extra_refs.append(b64_image(image))

    stop.clear()
    interrupted.clear()

    def work(number, shot):
        if stop.is_set():
            raise Stopped()
        try:
            restyle_shot(args, key, number, shot, source, styled, extra_refs, video.rate, video.fps)
        except BaseException:
            stop.set()  # before this thread can pick up another shot
            raise

    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        futures = [pool.submit(work, i, shot) for i, shot in enumerate(shots, 1)]
        try:
            while wait(futures, timeout=1, return_when=FIRST_EXCEPTION).not_done and not stop.is_set():
                pass
            if stop.is_set():
                print("Stopping: nothing more is submitted; waiting for the jobs already running "
                      "(Ctrl-C cancels them).", flush=True)
            wait(futures)
        except KeyboardInterrupt:
            print("Stopping: cancelling the running jobs...", flush=True)
            stop.set()
            interrupted.set()
    errors = [e for e in (f.exception() for f in futures) if e]
    if errors or interrupted.is_set():
        reason = next((e for e in errors if not isinstance(e, Stopped)), None) or "interrupted"
        sys.exit(f"Stopped: {reason}\nFinished chunks are kept in {args.work_dir}; run the same command to continue.")

    assemble(args, video, args.start, end)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
