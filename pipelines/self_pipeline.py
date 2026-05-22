"""
Self-hosted AI visual pipeline.
Steps: white-bg → scene image → copywriting → video
Falls back to mock outputs when models are not downloaded or device is CPU.
"""

import io
import time
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np


class SelfPipeline:
    def __init__(self, device="cpu", skip_video=False,
                 scene_model="zimage", copy_model="qwen",
                 video_mode="local", kling_api_key=""):
        self.device = device
        self.skip_video = skip_video
        self.scene_model = scene_model
        self.copy_model = copy_model
        self.video_mode = video_mode
        self.kling_api_key = kling_api_key

        self._rembg_session = None
        self._llm = None

    # ── Step 1: white background ──────────────────────────────────────────────

    def _step1_white_bg(self, image_paths):
        for path in image_paths:
            if Path(path).exists():
                try:
                    from pipelines.bg_remover import remove_background
                    with open(path, "rb") as f:
                        rgba = remove_background(f.read())
                    bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    bg.paste(rgba, mask=rgba.split()[3])
                    print(f"  [Step 1] bg removal: {path}")
                    return bg.convert("RGB"), False
                except Exception as e:
                    print(f"  [Step 1] bg removal failed ({e}), using mock")
                    break

        # Mock: white canvas with a simple grey placeholder shape
        img = Image.new("RGB", (512, 512), (255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.rectangle([100, 80, 412, 432], fill=(200, 200, 200), outline=(150, 150, 150), width=2)
        draw.text((200, 240), "product", fill=(120, 120, 120))
        print("  [Step 1] mock white-bg image")
        return img, True

    # ── Step 2: scene image ───────────────────────────────────────────────────

    def _step2_scene_image(self, white_bg_img, product_attrs, is_mock):
        if not is_mock:
            try:
                result = self._run_diffusion(white_bg_img, product_attrs)
                if result is not None:
                    return result, False
            except Exception as e:
                print(f"  [Step 2] diffusion failed ({e}), using mock")

        # Mock: gradient background + paste the white-bg subject
        scene = self._make_mock_scene(white_bg_img, product_attrs)
        print(f"  [Step 2] mock scene image (model={self.scene_model})")
        return scene, True

    def _run_diffusion(self, white_bg_img, product_attrs):
        """Load and run the selected diffusion model. Skipped on CPU (too slow)."""
        if self.device == "cpu":
            # Diffusion on CPU takes 10–60 min per image; skip automatically.
            return None

        from diffusers import AutoPipelineForText2Image
        import torch

        # Z-Image-Turbo (ali-vilab) is a video model; use LCM-SDXL as a lightweight stand-in
        model_ids = {
            "zimage": "latent-consistency/lcm-sdxl",
            "flux": "black-forest-labs/FLUX.1-schnell",
            "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
        }
        model_id = model_ids.get(self.scene_model)
        if model_id is None:
            return None

        prompt = (
            f"product photography, {product_attrs.get('type', 'item')}, "
            f"{product_attrs.get('color', '')}, {product_attrs.get('material', '')}, "
            "natural light, studio background, high quality"
        )
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        print(f"  [Step 2] loading {model_id} on {self.device}...")
        pipe = AutoPipelineForText2Image.from_pretrained(
            model_id, torch_dtype=dtype
        ).to(self.device)
        output = pipe(prompt, num_inference_steps=4, width=512, height=512,
                      guidance_scale=0.0)
        return output.images[0]

    def _make_mock_scene(self, subject_img, product_attrs):
        """Gradient background with subject composited."""
        w, h = 512, 512
        scene = Image.new("RGB", (w, h))
        arr = np.zeros((h, w, 3), dtype=np.uint8)

        colors = {
            "clothing": ([180, 210, 240], [230, 245, 255]),
            "electronics": ([40, 40, 60], [80, 80, 120]),
        }
        cat = product_attrs.get("category", "clothing")
        top, bot = colors.get(cat, ([200, 200, 200], [240, 240, 240]))

        for y in range(h):
            t = y / h
            arr[y, :] = [int(top[c] * (1 - t) + bot[c] * t) for c in range(3)]

        scene = Image.fromarray(arr)
        # paste subject centred
        sx, sy = subject_img.size
        scale = min((w * 0.7) / sx, (h * 0.7) / sy)
        resized = subject_img.resize((int(sx * scale), int(sy * scale)), Image.LANCZOS)
        pos = ((w - resized.width) // 2, (h - resized.height) // 2)
        scene.paste(resized, pos)
        return scene

    # ── Step 3: copywriting ───────────────────────────────────────────────────

    def _step3_copywriting(self, product_attrs):
        model_path = Path("models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf")
        llama3_path = Path("models/llama-3-8b-instruct.q4_k_m.gguf")

        if self.copy_model == "qwen" and model_path.exists():
            text, ti, to = self._run_llm(model_path, product_attrs, lang="zh")
            return text, ti, to, False
        if self.copy_model == "llama3" and llama3_path.exists():
            text, ti, to = self._run_llm(llama3_path, product_attrs, lang="en")
            return text, ti, to, False

        # Template fallback
        text = self._template_copy(product_attrs)
        print(f"  [Step 3] template copy (model not found: {self.copy_model})")
        return text, len(text) // 4, len(text) // 6, True

    def _run_llm(self, model_path, product_attrs, lang="zh"):
        from llama_cpp import Llama
        if self._llm is None:
            print(f"  [Step 3] loading {model_path}...")
            self._llm = Llama(model_path=str(model_path), n_ctx=2048, verbose=False)
        messages = self._build_chat_messages(product_attrs, lang)
        resp = self._llm.create_chat_completion(
            messages=messages,
            max_tokens=150,
            stop=["<|im_end|>", "<|endoftext|>"],
            temperature=0.7,
        )
        text = resp["choices"][0]["message"]["content"].strip()
        usage = resp.get("usage", {})
        return text, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)

    def _build_chat_messages(self, attrs, lang):
        features = "、".join(attrs.get("features", []))
        if lang == "zh":
            user_msg = (
                f"请为以下商品写一段50字以内的中文营销文案，只输出文案，不要解释。\n"
                f"商品：{attrs.get('type')}，品牌：{attrs.get('brand')}，"
                f"颜色：{attrs.get('color')}，材质：{attrs.get('material')}，"
                f"特点：{features}"
            )
        else:
            user_msg = (
                f"Write a 50-word product description only, no explanation.\n"
                f"Product: {attrs.get('type')}, Brand: {attrs.get('brand')}, "
                f"Color: {attrs.get('color')}, Material: {attrs.get('material')}, "
                f"Features: {features}"
            )
        return [
            {"role": "system", "content": "You are a professional e-commerce copywriter."},
            {"role": "user", "content": user_msg},
        ]

    def _build_copy_prompt(self, attrs, lang):
        features = "、".join(attrs.get("features", []))
        if lang == "zh":
            return (
                f"请为以下商品写一段50字以内的中文营销文案。\n"
                f"商品：{attrs.get('type')}，品牌：{attrs.get('brand')}，"
                f"颜色：{attrs.get('color')}，材质：{attrs.get('material')}，"
                f"特点：{features}\n文案："
            )
        return (
            f"Write a 50-word product description.\n"
            f"Product: {attrs.get('type')}, Brand: {attrs.get('brand')}, "
            f"Color: {attrs.get('color')}, Material: {attrs.get('material')}, "
            f"Features: {features}\nDescription:"
        )

    def _template_copy(self, attrs):
        brand = attrs.get("brand", "")
        ptype = attrs.get("type", "product")
        color = attrs.get("color", "")
        material = attrs.get("material", "")
        features = attrs.get("features", [])
        feat_str = "、".join(features[:3]) if features else ""
        return (
            f"【{brand}】{ptype}，{color}，{material}面料。"
            f"{feat_str}，时尚百搭，品质优选。限时特惠，立即抢购！"
        )

    # ── Step 4: video ─────────────────────────────────────────────────────────

    def _step4_video(self, scene_img, product_attrs, output_dir, run_id):
        if self.skip_video:
            return None

        if self.video_mode == "kling":
            return self._run_kling(scene_img, product_attrs, output_dir, run_id)
        return self._run_animatediff(scene_img, output_dir, run_id)

    def _run_kling(self, scene_img, product_attrs, output_dir, run_id):
        import requests
        if not self.kling_api_key:
            print("  [Step 4] Kling: no API key, skipping")
            return None
        print("  [Step 4] Kling API call...")
        # Stubbed — implement actual Kling REST call when key is available
        return None

    def _run_animatediff(self, scene_img, output_dir, run_id):
        try:
            import torch
            from diffusers import AnimateDiffPipeline, MotionAdapter
            print("  [Step 4] AnimateDiff (CPU)...")
            adapter = MotionAdapter.from_pretrained(
                "guoyww/animatediff-motion-adapter-v1-5-2",
                torch_dtype=torch.float32
            )
            pipe = AnimateDiffPipeline.from_pretrained(
                "emilianJR/epiCRealism",
                motion_adapter=adapter,
                torch_dtype=torch.float32
            ).to(self.device)
            frames = pipe("product video", num_frames=8, num_inference_steps=4).frames[0]
            video_path = output_dir / f"run{run_id}_video.gif"
            import imageio
            imageio.mimwrite(str(video_path), frames, fps=8)
            return str(video_path)
        except Exception as e:
            print(f"  [Step 4] AnimateDiff failed ({e}), skipping video")
            return None

    # ── Main entry ────────────────────────────────────────────────────────────

    def run(self, image_paths, product_attrs, run_id, output_dir):
        output_dir = Path(output_dir)
        mock_steps = []

        white_bg, is_mock = self._step1_white_bg(image_paths)
        if is_mock:
            mock_steps.append("white_bg")
        white_bg_path = output_dir / f"run{run_id}_white_bg.jpg"
        white_bg.save(white_bg_path)

        scene_img, scene_mock = self._step2_scene_image(white_bg, product_attrs, is_mock)
        if scene_mock:
            mock_steps.append("scene_img")
        scene_path = output_dir / f"run{run_id}_scene.jpg"
        scene_img.save(scene_path)

        copy_text, token_in, token_out, copy_is_mock = self._step3_copywriting(product_attrs)
        if copy_is_mock:
            mock_steps.append("copywriting")
        copy_path = output_dir / f"run{run_id}_copy.txt"
        copy_path.write_text(copy_text, encoding="utf-8")

        video_path = self._step4_video(scene_img, product_attrs, output_dir, run_id)
        if self.skip_video:
            mock_steps.append("video")

        if mock_steps:
            print(f"  ⚠ Mock steps: {mock_steps}")

        return {
            "white_bg": str(white_bg_path),
            "scene_img": str(scene_path),
            "copywriting": copy_text,
            "video": video_path,
            "meta": {
                "token_in": token_in,
                "token_out": token_out,
                "scene_model": self.scene_model,
                "copy_model": self.copy_model,
                "video_mode": "skipped" if self.skip_video else self.video_mode,
                "mock_steps": mock_steps,
            },
        }
