# 自建方案 AI 视觉流水线 v2

> **v2 更新（基于 2025 研究建议）**
> - Step 2 场景图：SDXL → **Z-Image-Turbo**（阿里 6B，Apache 2.0，速度提升 3×）
> - Step 3 文案：Llama-3-8B → **Qwen2.5-7B**（中文 CMMLU 83.1 vs 53.4）
> - Step 4 视频：新增 **Kling AI** 云端备选（$10/月，2分钟，质量接近 Runway Gen-4）

## 环境要求
- Python 3.10+
- CUDA 11.8+ GPU（推荐 16GB VRAM；最低配置见下表）
- ffmpeg（系统级安装，`sudo apt install ffmpeg`）

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 下载 Qwen2.5-7B 模型（约 4.4GB，中文文案首选）
mkdir -p models
huggingface-cli download Qwen/Qwen2.5-7B-Instruct-GGUF \
  qwen2.5-7b-instruct-q4_k_m.gguf --local-dir models/

# 3. 准备商品图片
mkdir -p assets
# 将三张连衣裙图片放入: assets/dress_front.jpg, dress_back.jpg, dress_detail.jpg

# 4. Mock 模式（无需 GPU，验证流程）
python main.py --category dress --iter 3 --skip_video

# 5. 真实模式（默认: Z-Image-Turbo + Qwen2.5）
python main.py --category dress --iter 10

# 6. 高质量视频模式（Kling AI 云端）
python main.py --category dress --iter 5 \
  --video_mode kling --kling_api_key YOUR_KEY

# 7. 旧版兼容模式（SDXL + Llama-3，对比用）
python main.py --category dress --iter 5 \
  --scene_model sdxl --copy_model llama3
```

## 模型对比

| 模块 | v1（旧） | v2（新） | 改进 |
|------|---------|---------|------|
| 场景图 | SDXL 2.6B, 30步, 8GB | Z-Image-Turbo 6B, 9步, 6GB | 速度 3×，VRAM↓2GB |
| 文案 | Llama-3-8B, CMMLU 53.4 | Qwen2.5-7B, CMMLU 83.1 | 中文质量+56% |
| 视频 | AnimateDiff only | AnimateDiff + Kling AI | 增加云端高质量选项 |

## 显存需求

| 模块 | 最低 VRAM |
|------|-----------|
| U²-Net | 1GB |
| Z-Image-Turbo（默认） | **6GB** |
| FLUX.1-schnell（备选） | 16GB |
| SDXL（兼容） | 8GB |
| Qwen2.5-7B Q4 | 5GB |
| AnimateDiff | 12GB |
| **全量运行（默认配置）** | **~14GB** |

> 显存不足 14GB 时，建议加 `--skip_video` 或使用 `--video_mode kling`。

## 命令行参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--scene_model` | `zimage` | `zimage` / `flux` / `sdxl` |
| `--copy_model` | `qwen` | `qwen` / `llama3` |
| `--video_mode` | `local` | `local`(AnimateDiff) / `kling`(Kling AI) |
| `--kling_api_key` | — | Kling AI Key，video_mode=kling 时必填 |
| `--skip_video` | false | 跳过视频步骤 |

## 成本对比参考（单次任务，连衣裙类目）

| 方案 | 预计费用 | 说明 |
|------|---------|------|
| 自建 local（阿里云 gn6i） | ¥0.03-0.08 | GPU 时间摊销，Z-Image 速度更快 |
| 自建 + Kling 视频 | ¥0.03 + ~¥0.7/次 | 视频质量大幅提升 |
| 国内 API 全链路 | ¥0.75-1.20 | 通义+文心+腾讯智影 |
| 国外 API 全链路 | ¥11-16 | remove.bg+SDXL+GPT+Runway |
