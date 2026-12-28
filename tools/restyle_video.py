#!/usr/bin/env python3
"""
Restyle a whole video through the V2V endpoint (handler_v2v.py).

Finds the camera cuts, sends each shot in overlapping chunks, rejoins the
result frame for frame, scales it up and copies the original audio unchanged.

    export RUNPOD_API_KEY=...
    python tools/restyle_video.py input.mp4 output.mp4 --endpoint ENDPOINT_ID \\
        --style-video already_styled.mp4 --prompt "1990s cel animation, ..."

Finished chunks are cached in --work-dir, so a re-run after an interruption
only pays for what is missing. Use --dry-run to see the plan first, and
--start/--end to try a few seconds before paying for the full video.

Needs: ffmpeg, ffprobe, numpy, opencv-python-headless.
"""

import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

API = "https://api.runpod.ai/v2"
MAX_REQUEST_BYTES = 9_500_000  # RunPod rejects /run bodies above 10 MB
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
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,r_frame_rate", "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout
    stream = json.loads(out)["streams"][0]
    num, den = stream["r_frame_rate"].split("/")
    return stream["width"], stream["height"], stream["r_frame_rate"], int(num) / int(den)


def read_frames(path, width, height):
    """Every frame of a video as BGR arrays, scaled to width x height."""
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-fps_mode", "passthrough",
         "-vf", f"scale={width}:{height}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        stdout=subprocess.PIPE)
    frames, size = [], width * height * 3
    while len(buf := proc.stdout.read(size)) == size:
        frames.append(np.frombuffer(buf, np.uint8).reshape(height, width, 3))
    proc.stdout.close()
    if proc.wait() != 0:
        sys.exit(f"ffmpeg could not read {path}")
    return frames


def find_cuts(frames, threshold=9.0, ratio=2.5):
    """Frame numbers where a new shot starts: a jump that stands out from its neighbours."""
    small = [cv2.resize(f, (80, 32), interpolation=cv2.INTER_AREA).astype(np.int16) for f in frames]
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

def call(url, key, body=None, attempts=5):
    request = urllib.request.Request(
        url, data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise RuntimeError(f"RunPod answered HTTP {exc.code}: {exc.read()[:300]!r}") from exc
        except (urllib.error.URLError, TimeoutError):
            # Re-sending a job after a dropped connection could start (and bill) it twice.
            if body is not None or attempt == attempts - 1:
                raise
        time.sleep(2 ** (attempt + 1))


def run_job(args, key, payload, label):
    # Without an explicit policy RunPod stops a job after the endpoint's default limit.
    body = {"input": payload, "policy": {"executionTimeout": args.timeout * 1000}}
    job = call(f"{args.api}/{args.endpoint}/run", key, body)["id"]
    deadline, last = time.time() + args.timeout, None
    while time.time() < deadline:
        state = call(f"{args.api}/{args.endpoint}/status/{job}", key)
        if state["status"] != last:
            last = state["status"]
            print(f"  {label}: {last.lower().replace('_', ' ')}", flush=True)
        if last == "COMPLETED":
            if "error" in state["output"]:
                raise RuntimeError(f"{label}: {state['output']['error']}")
            return state["output"]
        if last in ("FAILED", "CANCELLED", "TIMED_OUT"):
            raise RuntimeError(f"{label}: job {last}: {state.get('error', '')}")
        time.sleep(args.poll)
    call(f"{args.api}/{args.endpoint}/cancel/{job}", key, {})
    raise RuntimeError(f"{label}: no result after {args.timeout} s, job cancelled")


# ---------------------------------------------------------------------------
# Restyling
# ---------------------------------------------------------------------------

def b64_image(frame, quality=95):
    return base64.b64encode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]).decode()


def b64_video(frames, rate, budget):
    height, width = frames[0].shape[:2]
    for crf in (10, 15, 20, 25):
        data = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
             "-r", rate, "-i", "-", "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
             "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "-"],
            input=b"".join(f.tobytes() for f in frames), check=True, capture_output=True).stdout
        encoded = base64.b64encode(data).decode()
        if len(encoded) <= budget:
            return encoded
    sys.exit("A chunk is too large to send. Lower --chunk or use --resolution 480p.")


def restyle_shot(args, key, number, shot, source, styled, extra_refs, rate, fps):
    """Restyle one shot, chunk by chunk, saving each finished frame as a PNG."""
    previous = []
    for part, (begin, end, kept) in enumerate(make_chunks(*shot, args.chunk, args.overlap)):
        label = f"shot {number} part {part + 1} (frames {begin}-{end - 1})"
        references = list(extra_refs)
        if styled:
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
            output = run_job(args, key, payload, label)
            partial = cached.with_suffix(".part")
            partial.write_bytes(base64.b64decode(output["video_base64"]))
            partial.replace(cached)

        width, height, *_ = probe(cached)
        previous = read_frames(cached, width, height)
        if len(previous) != end - begin:
            cached.unlink()
            raise RuntimeError(f"{label}: expected {end - begin} frames, got {len(previous)}")
        for offset in range(kept, len(previous)):
            cv2.imwrite(str(args.work_dir / "frames" / f"{begin + offset:06d}.png"), previous[offset])


def assemble(args, rate, fps, start, end, width, height):
    out_w = args.width
    out_h = int(round(out_w * height / width / 2)) * 2
    command = ["ffmpeg", "-v", "error", "-y", "-framerate", rate, "-start_number", str(start),
               "-i", str(args.work_dir / "frames" / "%06d.png")]
    full = args.start == 0 and args.end is None
    if not full:
        command += ["-ss", f"{start / fps:.6f}", "-t", f"{(end - start) / fps:.6f}"]
    command += ["-i", str(args.input), "-map", "0:v", "-map", "1:a?", "-frames:v", str(end - start),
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
    p.add_argument("--timeout", type=int, default=7200, help="seconds to wait for one chunk")
    p.add_argument("--poll", type=float, default=10.0, help=argparse.SUPPRESS)
    p.add_argument("--api", default=API, help=argparse.SUPPRESS)
    p.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    args = p.parse_args()

    if not 0 < args.overlap < args.chunk <= 121:
        p.error("--chunk must be at most 121 and larger than --overlap")
    key = os.environ.get("RUNPOD_API_KEY")
    if not args.dry_run and not (key and args.endpoint):
        p.error("set RUNPOD_API_KEY and pass --endpoint (or use --dry-run)")

    width, height, rate, fps = probe(args.input)
    scale = min(1.0, (SEND_AREA[args.resolution] / (width * height)) ** 0.5)
    send = (round(width * scale / 2) * 2, round(height * scale / 2) * 2)
    source = read_frames(args.input, *send)
    end = min(args.end or len(source), len(source))
    if not 0 <= args.start < end:
        p.error(f"the frame range is empty; the video has {len(source)} frames")

    styled = read_frames(args.style_video, *send) if args.style_video else None
    if styled and len(styled) != len(source):
        p.error(f"--style-video has {len(styled)} frames but the input has {len(source)}")

    cuts = [int(x) for x in args.cuts.split(",")] if args.cuts else find_cuts(source)
    shots = make_shots(cuts, args.start, end, args.min_shot)
    jobs = sum(len(make_chunks(*s, args.chunk, args.overlap)) for s in shots)
    print(f"{end - args.start} frames at {fps:g} fps: {len(shots)} shots, {jobs} GPU jobs")
    for i, (a, b) in enumerate(shots, 1):
        print(f"  shot {i}: frames {a}-{b - 1} ({a / fps:.2f}-{b / fps:.2f} s)")
    if args.dry_run:
        return

    args.work_dir = args.work_dir or args.output.with_suffix(".work")
    shutil.rmtree(args.work_dir / "frames", ignore_errors=True)
    (args.work_dir / "frames").mkdir(parents=True)
    extra_refs = [b64_image(cv2.imread(str(r))) for r in args.reference]

    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        futures = [pool.submit(restyle_shot, args, key, i, shot, source, styled, extra_refs, rate, fps)
                   for i, shot in enumerate(shots, 1)]
        try:
            for future in futures:
                future.result()
        except Exception as exc:
            for future in futures:
                future.cancel()
            sys.exit(f"Stopped: {exc}\nFinished chunks are kept in {args.work_dir}; run the same command to continue.")

    assemble(args, rate, fps, args.start, end, width, height)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
