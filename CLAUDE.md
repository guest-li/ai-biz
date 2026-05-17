# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Self-hosted AI visual pipeline (v2) for e-commerce product content generation. Given product images (dress/watch), the pipeline produces: white-background cutout → scene image → copywriting → video clip.

## Setup

```bash
pip install -r requirements.txt

# Download Qwen2.5-7B model (~4.4GB) for Chinese copywriting
mkdir -p models
huggingface-cli download Qwen/Qwen2.5-7B-Instruct-GGUF \
  qwen2.5-7b-instruct-q4_k_m.gguf --local-dir models/

# Place product images under assets/
# e.g. assets/dress_front.jpg, dress_back.jpg, dress_detail.jpg
```

System dependency: `ffmpeg` (for video generation).

## Running

```bash
# Mock mode — no GPU required, validates the full flow
python main.py --category dress --iter 3 --skip_video

# Default (Z-Image-Turbo + Qwen2.5, ~14GB VRAM)
python main.py --category dress --iter 10

# Cloud video via Kling AI (saves local VRAM, ~¥0.7/run)
python main.py --category dress --iter 5 --video_mode kling --kling_api_key YOUR_KEY

# Legacy compatibility (SDXL + Llama-3, for comparison)
python main.py --category dress --iter 5 --scene_model sdxl --copy_model llama3
```

Key flags: `--scene_model [zimage|flux|sdxl]`, `--copy_model [qwen|llama3]`, `--video_mode [local|kling]`, `--skip_video`.

## Architecture

`main.py` is the experiment harness. It loops N times, calls `SelfPipeline.run()`, scores each result, logs cost, and writes `results/*/results.csv` and `summary.json`.

Three modules are imported by `main.py` but must be implemented under their respective packages:

| Import path | Role |
|---|---|
| `pipelines/self_pipeline.py` | Orchestrates the 4-step pipeline: rembg background removal → scene image diffusion → GGUF LLM copywriting → video generation |
| `evaluator/score.py` | `Evaluator.evaluate(result, product_attrs)` → scores dict with keys `white_bg`, `scene_img`, `copywriting`, optionally `video` |
| `evaluator/cost_logger.py` | `CostLogger.compute_cost(meta, latency)` → `{"usd": float, "cny": float}` |

### Pipeline steps (inside `SelfPipeline`)

1. **White-background** — `rembg` (U²-Net ONNX, ~1GB VRAM)
2. **Scene image** — switchable backend via `scene_model`:
   - `zimage` (default): Z-Image-Turbo 6B, 9 steps, ~6GB VRAM
   - `flux`: FLUX.1-schnell 12B, ~16GB VRAM
   - `sdxl`: SDXL + ControlNet, ~8GB VRAM
3. **Copywriting** — GGUF inference via `llama-cpp-python`:
   - `qwen` (default): `models/qwen2.5-7b-instruct-q4_k_m.gguf`, ~5GB VRAM
   - `llama3`: Llama-3-8B GGUF
4. **Video** — switchable via `video_mode`:
   - `local`: AnimateDiff, ~12GB VRAM
   - `kling`: Kling AI REST API (requires `kling_api_key`)

`SelfPipeline.run()` must return a dict with at minimum `meta` (containing `token_in`, `token_out`, and fields consumed by `CostLogger`) plus keys for each step's output so `Evaluator` can score them.

### Product presets

`PRODUCT_PRESETS` in `main.py` defines attributes for `dress` and `watch`. Add new categories there and add corresponding entries to `SAMPLE_IMAGES`.
