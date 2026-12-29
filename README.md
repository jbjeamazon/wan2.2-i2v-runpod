# Wan2.2 Image-to-Video — RunPod Serverless

Generate cinematic videos from a single image using **[Wan-AI/Wan2.2-I2V-A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers)** — a 27B Mixture-of-Experts model (14B active parameters) that supports 480P and 720P output.

---

## Hardware Requirements

| Resolution | Recommended GPU       | Min VRAM |
|------------|-----------------------|----------|
| 480P       | A100 80GB / H100 80GB | ~40 GB   |
| 720P       | A100 80GB / H100 80GB | ~80 GB   |
| 480P (CPU offload) | RTX 4090 (24 GB) | ~24 GB |

---

## API Input

Send a POST request to your endpoint with a JSON body:

```json
{
  "input": {
    "image":               "<base64-encoded image>",
    "prompt":              "A cat gently swishing its tail on a wooden floor.",
    "negative_prompt":     "low quality, blurry, watermark",
    "resolution":          "480p",
    "num_frames":          81,
    "guidance_scale":      3.5,
    "num_inference_steps": 40,
    "fps":                 16,
    "seed":                42
  }
}
```

### Input Fields

| Field                  | Type    | Default      | Description                                                  |
|------------------------|---------|--------------|--------------------------------------------------------------|
| `image`                | string  | **required** | Base64-encoded input image (JPEG or PNG). Data-URI prefix optional. |
| `prompt`               | string  | `""`         | Text description of the desired motion/scene.                |
| `negative_prompt`      | string  | (see below)  | Concepts to avoid in the generated video.                    |
| `resolution`           | string  | `"480p"`     | Output resolution: `"480p"` or `"720p"`.                     |
| `num_frames`           | integer | `81`         | Number of video frames (~5 s at 16 fps).                     |
| `guidance_scale`       | float   | `3.5`        | Classifier-free guidance strength.                           |
| `num_inference_steps`  | integer | `40`         | Denoising steps (more = higher quality, slower).             |
| `fps`                  | integer | `16`         | Frames per second of the exported MP4.                       |
| `seed`                 | integer | random       | RNG seed for reproducible results.                           |

**Default negative prompt:**
```
low quality, blurry, jittery, distorted, static, overexposed,
watermark, text, logo, artifacts, worst quality, bad anatomy
```

---

## API Output

```json
{
  "video_base64": "<base64-encoded MP4>",
  "width":        832,
  "height":       480,
  "num_frames":   81,
  "fps":          16,
  "resolution":   "480p"
}
```

Decode the `video_base64` field to obtain the raw MP4 file:

```python
import base64

data = response["output"]["video_base64"]
with open("output.mp4", "wb") as f:
    f.write(base64.b64decode(data))
```

---

## Quick-Start — Python Client

```python
import runpod, base64, time

runpod.api_key = "YOUR_RUNPOD_API_KEY"

with open("my_image.jpg", "rb") as f:
    image_b64 = base64.b64encode(f.read()).decode()

endpoint = runpod.Endpoint("YOUR_ENDPOINT_ID")

run = endpoint.run({
    "image":               image_b64,
    "prompt":              "Ocean waves gently rolling onto a sandy shore at sunset.",
    "resolution":          "480p",
    "num_frames":          81,
    "num_inference_steps": 40,
    "guidance_scale":      3.5,
    "fps":                 16,
    "seed":                42,
})

output = run.output(timeout=600)

with open("output.mp4", "wb") as f:
    f.write(base64.b64decode(output["video_base64"]))

print("Saved output.mp4")
```

---

## Video-to-Video Restyling (V2V)

A second, separate worker (`handler_v2v.py`, built from `Dockerfile.v2v`) redraws an existing video in a new style, using [Wan2.1-VACE-14B](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B-diffusers). It follows the clip's structure and motion, and can take style reference images. The image-to-video worker is unchanged.

> The code is tested on CPU with a miniature random-weight model. It has not yet been run with the full model on a GPU, so start with a short test range.

### Deploy

1. Get the image: merging to `main` runs **Build V2V Image**, which publishes `ghcr.io/<owner>/<repo>-v2v:latest`. Make that package public, or add registry credentials in RunPod.
2. In RunPod, create a **network volume** of at least 100 GB. The weights (about 75 GB) are downloaded to it once.
3. Create a **queue-based** serverless endpoint from the image: 80 GB GPU, the network volume attached, 20 GB container disk. Under the advanced settings, allow only **CUDA 12.8 and newer**; on older hosts the worker fails to start with `unsatisfied condition: cuda>=12.8`.
4. Set the **initialization timeout to 3600 s** (or the variable `RUNPOD_INIT_TIMEOUT=3600`). RunPod's default of 7 minutes can be too short for the first download.
5. Set max workers to 1 until the first download has finished, so that two workers don't download at once.

### Restyle a whole video

`tools/restyle_video.py` finds the cuts, sends each shot in overlapping chunks, rejoins every frame in place, scales to 4K and copies the original audio untouched.

```bash
pip install numpy opencv-python-headless      # ffmpeg is also required
export RUNPOD_API_KEY=...

# 1. See the plan. Costs nothing.
python tools/restyle_video.py input.mp4 out.mp4 --dry-run

# 2. Try one second first
python tools/restyle_video.py input.mp4 test.mp4 --endpoint ID --style-video styled.mp4 --start 808 --end 838

# 3. The whole video
python tools/restyle_video.py input.mp4 out.mp4 --endpoint ID --style-video styled.mp4
```

Finished chunks are cached in `<output>.work`, so repeating the command after an interruption only pays for what is missing. Ctrl-C cancels the running jobs and submits nothing more. Variable-frame-rate videos (many phone and screen recordings) are refused with the command to convert them.

| Option | Default | Use |
|---|---|---|
| `--style-video` | – | Already styled version with the same frames; one frame guides each chunk's look |
| `--reference` | – | Style image used for every chunk (repeatable) |
| `--prompt` | 1990s racing anime | Style and scene description |
| `--resolution` | `480p` | `720p` keeps more small detail and costs considerably more |
| `--control` | `gray` | `gray` keeps shapes and shading, `edges` gives more freedom, `raw` passes the colour frame |
| `--strength` | `1.0` | Lower it for more redrawing, raise it to stay closer to the source |
| `--shadow-lift` | `0.7` | Brightens dark footage for the model; `1.0` is off |
| `--cuts` | detected | First frame of each shot, e.g. `68,88,111`. Use it if the plan shows a wrong cut |
| `--start` / `--end` | whole video | Frame range for a test |
| `--workers` | `1` | Shots processed at the same time |

### V2V request

| Field | Type | Default | Description |
|---|---|---|---|
| `video` | string | **required** | Base64 MP4, up to 121 frames |
| `prompt` | string | **required** | Target style and scene |
| `reference_images` | string[] | `[]` | Base64 style images |
| `keep_frames` | string[] | `[]` | Finished frames that replace the start of the clip, to continue a previous chunk |
| `resolution` | string | `480p` | `480p` or `720p` |
| `control`, `conditioning_scale`, `shadow_lift` | | `gray`, `1.0`, `0.7` | As `--control`, `--strength`, `--shadow-lift` |
| `num_inference_steps`, `guidance_scale`, `seed`, `fps`, `negative_prompt` | | `30`, `5.0`, `42`, `30` | Standard generation settings |

The response has the same fields as image-to-video, plus `seed`. RunPod limits requests to 10 MB; the script stays below that.

Tests: `python -m unittest tests.test_v2v`

---

## Environment Variables

| Variable              | Default                               | Description                                      |
|-----------------------|---------------------------------------|--------------------------------------------------|
| `MODEL_ID`            | `Wan-AI/Wan2.2-I2V-A14B-Diffusers`   | HuggingFace model ID (locked; do not change).    |
| `RESOLUTION`          | `480p`                                | Default resolution when not specified per-request.|
| `ENABLE_CPU_OFFLOAD`  | `false`                               | Set `true` to enable CPU offload for lower VRAM. |
| `HF_TOKEN`            | _(empty)_                             | HuggingFace token for private/gated models.      |
| `V2V_MODEL_ID`        | `Wan-AI/Wan2.1-VACE-14B-diffusers`   | Model used by the video-to-video worker.         |

---

## Repository Structure

```
.
├── .runpod/
│   ├── hub.json        # RunPod Hub metadata & deployment config
│   └── tests.json      # Automated test cases
├── handler.py          # RunPod serverless handler
├── Dockerfile          # Container build definition
├── handler_v2v.py      # Video-to-video handler
├── Dockerfile.v2v      # Video-to-video container
├── tools/              # restyle_video.py: restyle a whole video
├── tests/              # CPU tests for video-to-video
├── icon.png            # Hub listing icon
└── README.md           # This file
```

---

## Model License

The Wan2.2 model is released under the [Wan Community License](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers/blob/main/LICENSE). Please review the license terms before commercial use.

---

[![RunPod Hub](https://api.runpod.io/badge/YOUR_USERNAME/YOUR_REPO)](https://runpod.io/hub)
