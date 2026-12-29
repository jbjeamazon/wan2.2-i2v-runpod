"""
RunPod Serverless Handler — Video-to-Video restyling (V2V)
Model: Wan-AI/Wan2.1-VACE-14B-diffusers

Redraws one short clip (up to 121 frames) in the style given by a prompt and
optional reference images, following the clip's own structure and motion.
Longer videos are split and rejoined by tools/restyle_video.py.
"""

import asyncio
import base64
import binascii
import os
import subprocess
import tempfile
import threading
from contextlib import contextmanager
from io import BytesIO

# Keep the weights on a network volume when one is attached. This overrides the
# base image, which presets HF_HOME to /workspace (the small container disk), and
# must happen before anything imports huggingface_hub.
VOLUME = os.environ.get("V2V_VOLUME", "/runpod-volume")
if os.path.isdir(VOLUME):
    os.environ["HF_HOME"] = os.path.join(VOLUME, "huggingface")

import cv2
import numpy as np
import runpod
import torch
from PIL import Image

MODEL_ID = os.environ.get("V2V_MODEL_ID", "Wan-AI/Wan2.1-VACE-14B-diffusers")
HF_TOKEN = os.environ.get("HF_TOKEN") or None
ENABLE_CPU_OFFLOAD = os.environ.get("ENABLE_CPU_OFFLOAD", "false").lower() == "true"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MAX_FRAMES = 121
MAX_AREA = {"480p": 480 * 832, "720p": 720 * 1280}
FLOW_SHIFT = {"480p": 3.0, "720p": 5.0}
CONTROLS = ("gray", "edges", "raw")
MAX_RESPONSE_BYTES = 7_000_000  # about 9.3 MB once base64-encoded

DEFAULT_NEGATIVE_PROMPT = (
    "photorealistic, live action, 3d render, cgi, video game graphics, "
    "low quality, blurry, flickering, distorted, deformed hands, "
    "deformed face, extra limbs, subtitles, watermark, manga caption"
)

pipe = None
_one_at_a_time = threading.Lock()
_cancelled = threading.Event()  # belongs to the job that is running


def load_pipeline():
    from diffusers import AutoencoderKLWan, WanVACEPipeline

    print(f"[wan-v2v] Loading pipeline from: {MODEL_ID}")
    # The VAE is numerically fragile in bf16, so it stays in float32.
    vae = AutoencoderKLWan.from_pretrained(
        MODEL_ID, subfolder="vae", torch_dtype=torch.float32, token=HF_TOKEN
    )
    pipeline = WanVACEPipeline.from_pretrained(
        MODEL_ID, vae=vae, torch_dtype=torch.bfloat16, token=HF_TOKEN
    )
    if ENABLE_CPU_OFFLOAD:
        pipeline.enable_model_cpu_offload()
    else:
        pipeline.to(DEVICE)
    print("[wan-v2v] Pipeline ready.")
    return pipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def decode_b64(data: str) -> bytes:
    """Decode base64, with or without a data-URI prefix."""
    if data.startswith("data:"):
        data = data.split(",", 1)[1]
    return base64.b64decode(data, validate=True)


def decode_image(data: str) -> Image.Image:
    return Image.open(BytesIO(decode_b64(data))).convert("RGB")


def read_video(data: bytes) -> list[np.ndarray]:
    """Return every frame as an RGB uint8 array."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "in.mp4")
        with open(path, "wb") as f:
            f.write(data)
        cap = cv2.VideoCapture(path)
        frames = []
        while len(frames) <= MAX_FRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
    return frames


def fit_dimensions(width: int, height: int, resolution: str, mod: int = 16) -> tuple[int, int]:
    """Largest (width, height) with the source aspect ratio, on the model's grid."""
    aspect = width / height
    area = MAX_AREA[resolution]
    out_w = max(mod, int(round((area * aspect) ** 0.5)) // mod * mod)
    out_h = max(mod, int(round(out_w / aspect / mod)) * mod)
    while out_w * out_h > area and out_h > mod:
        out_h -= mod
    return out_w, out_h


def resize(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    shrinking = size[0] < frame.shape[1]
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC)


def make_control(frame: np.ndarray, control: str, shadow_lift: float) -> np.ndarray:
    """Turn a source frame into the structure signal the model follows."""
    if shadow_lift != 1.0:
        frame = (255 * (frame / 255.0) ** shadow_lift).astype(np.uint8)
    if control == "raw":
        return frame
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    if control == "edges":
        smooth = cv2.bilateralFilter(gray, 7, 40, 5)
        gray = cv2.Canny(smooth, 40, 110)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def stop_if_cancelled(pipeline, step, timestep, tensors: dict) -> dict:
    """Called after every denoising step, so that a cancelled job stops using the GPU."""
    if _cancelled.is_set():
        raise RuntimeError("cancelled")
    return tensors


@contextmanager
def exact_latent_mask(pipeline, references: int, kept: int):
    """
    Mark every kept frame as kept. The pipeline shrinks the mask to latent frames
    by nearest-neighbour sampling, which ignores that latents hold 1+4+4+... video
    frames, so by default only the first of 5 kept frames would be honoured.
    """
    if not kept:
        yield
        return
    original = pipeline.prepare_masks
    keep = references + (kept + 3) // 4

    def prepare_masks(*args, **kwargs):
        mask = original(*args, **kwargs).clone()
        mask[:, :, :keep] = 0
        mask[:, :, keep:] = 1
        return mask

    pipeline.prepare_masks = prepare_masks
    try:
        yield
    finally:
        del pipeline.prepare_masks


def encode_video(frames: list[np.ndarray], fps: float) -> bytes:
    """H.264 encode, trading quality for size only if the response would be too big."""
    height, width = frames[0].shape[:2]
    raw = b"".join(f.tobytes() for f in frames)
    data = b""
    for crf in (12, 17, 22, 27):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "out.mp4")
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
                 "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
                 "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                 "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                 "-movflags", "+faststart", path],
                input=raw, check=True, capture_output=True,
            )
            with open(path, "rb") as f:
                data = f.read()
        if len(data) <= MAX_RESPONSE_BYTES:
            break
    return data


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------

def handler(job: dict) -> dict:
    job_input = job["input"]

    # --- Validate ---
    if not job_input.get("video"):
        return {"error": "Missing required field: 'video' (base64-encoded MP4)."}
    if not job_input.get("prompt"):
        return {"error": "Missing required field: 'prompt' (describe the target style and scene)."}

    resolution = job_input.get("resolution", "480p")
    control = job_input.get("control", "gray")
    if resolution not in MAX_AREA:
        return {"error": f"Invalid resolution '{resolution}'. Must be '480p' or '720p'."}
    if control not in CONTROLS:
        return {"error": f"Invalid control '{control}'. Must be one of: {', '.join(CONTROLS)}."}

    try:
        guidance_scale = float(job_input.get("guidance_scale", 5.0))
        conditioning_scale = float(job_input.get("conditioning_scale", 1.0))
        shadow_lift = float(job_input.get("shadow_lift", 0.7))
        steps = int(job_input.get("num_inference_steps", 30))
        fps = float(job_input.get("fps", 30))
        seed = int(job_input.get("seed", 42))
    except (TypeError, ValueError) as exc:
        return {"error": f"Invalid numeric parameter: {exc}"}
    if not 1 <= steps <= 100:
        return {"error": "num_inference_steps must be between 1 and 100."}
    if not 0.2 <= shadow_lift <= 1.0:
        return {"error": "shadow_lift must be between 0.2 (strong lift) and 1.0 (off)."}
    if fps <= 0:
        return {"error": "fps must be greater than 0."}

    try:
        source = read_video(decode_b64(job_input["video"]))
        references = [decode_image(x) for x in job_input.get("reference_images") or []]
        kept = [np.array(decode_image(x)) for x in job_input.get("keep_frames") or []]
    except (binascii.Error, OSError, ValueError) as exc:
        return {"error": f"Failed to decode input: {exc}"}

    if not source:
        return {"error": "The input video has no readable frames."}
    if len(source) > MAX_FRAMES:
        return {"error": f"The clip is longer than {MAX_FRAMES} frames. Use tools/restyle_video.py to split it."}
    if len(kept) >= len(source):
        return {"error": "keep_frames must be shorter than the video."}

    # --- Build the model's inputs ---
    count = len(source)
    width, height = fit_dimensions(source[0].shape[1], source[0].shape[0], resolution)
    size = (width, height)

    # Frames already finished by the previous chunk are kept (black mask); the
    # rest are redrawn (white mask) from the structure signal.
    clip = [Image.fromarray(resize(f, size)) for f in kept]
    clip += [Image.fromarray(make_control(resize(f, size), control, shadow_lift)) for f in source[len(kept):]]
    mask = [Image.new("L", size, 0)] * len(kept) + [Image.new("L", size, 255)] * (count - len(kept))

    # The model needs 4n+1 frames, and at least as many latent frames as there are
    # references: repeat the last frame, then trim the result.
    padded = max((count + 2) // 4 * 4 + 1, 4 * (len(references) - 1) + 1)
    clip += [clip[-1]] * (padded - count)
    mask += [mask[-1]] * (padded - count)

    runpod.serverless.progress_update(
        job, f"Restyling {count} frames at {width}x{height} ({steps} steps)..."
    )

    from diffusers import UniPCMultistepScheduler

    pipe.scheduler = UniPCMultistepScheduler.from_config(
        pipe.scheduler.config, flow_shift=FLOW_SHIFT[resolution]
    )
    try:
        with exact_latent_mask(pipe, len(references), len(kept)):
            result = pipe(
                prompt=job_input["prompt"],
                negative_prompt=job_input.get("negative_prompt", DEFAULT_NEGATIVE_PROMPT),
                video=clip,
                mask=mask,
                reference_images=references or None,
                conditioning_scale=conditioning_scale,
                height=height,
                width=width,
                num_frames=padded,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                generator=torch.Generator(device="cpu").manual_seed(seed),
                output_type="np",
                callback_on_step_end=stop_if_cancelled,
            )
    except Exception as exc:
        torch.cuda.empty_cache()
        return {"error": f"Video generation failed: {exc}"}
    if len(result.frames[0]) < count:
        return {"error": f"The model returned {len(result.frames[0])} of {count} frames."}

    frames = [(np.clip(f, 0, 1) * 255).round().astype(np.uint8) for f in result.frames[0][:count]]

    runpod.serverless.progress_update(job, "Encoding output video...")
    return {
        "video_base64": base64.b64encode(encode_video(frames, fps)).decode("utf-8"),
        "width": width,
        "height": height,
        "num_frames": count,
        "fps": fps,
        "resolution": resolution,
        "seed": seed,
    }


def _locked_handler(job: dict, cancelled: threading.Event | None = None) -> dict:
    global _cancelled
    with _one_at_a_time:
        _cancelled = cancelled or threading.Event()
        if _cancelled.is_set():
            return {"error": "Cancelled before it started."}
        return handler(job)


async def async_handler(job: dict) -> dict:
    """
    Run the job in a thread. RunPod's SDK uploads a finished result while the next
    job is already starting; a blocking handler would freeze that upload.
    """
    cancelled = threading.Event()
    try:
        return await asyncio.to_thread(_locked_handler, job, cancelled)
    except asyncio.CancelledError:
        cancelled.set()  # the thread cannot be killed, so tell it to stop at the next step
        raise


if __name__ == "__main__":
    pipe = load_pipeline()
    runpod.serverless.start({"handler": async_handler})
