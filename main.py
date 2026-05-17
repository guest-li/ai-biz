"""
自建方案主控脚本
用法:
  python main.py --category dress --iter 3 --output_dir results/
依赖:
  pip install torch diffusers transformers accelerate \
              onnxruntime pillow opencv-python-headless \
              imageio[ffmpeg] huggingface_hub tqdm colorlog
"""

import argparse
import json
import time
import csv
import os
from pathlib import Path
from datetime import datetime

from pipelines.self_pipeline import SelfPipeline
from evaluator.score import Evaluator
from evaluator.cost_logger import CostLogger

# ---------- 商品属性预设 ----------
PRODUCT_PRESETS = {
    "dress": {
        "category": "clothing",
        "type": "women's dress",
        "brand": "EleganceWear",
        "color": "floral print",
        "material": "chiffon",
        "features": ["A-line silhouette", "V-neck", "midi length", "summer casual"]
    },
    "watch": {
        "category": "electronics",
        "type": "smartwatch",
        "brand": "FitnessPro",
        "color": "black",
        "material": "silicone",
        "features": ["heart rate", "GPS", "5ATM waterproof", "7-day battery"]
    }
}

# ---------- 示例图片（本地演示用占位路径，替换为真实图片即可）----------
SAMPLE_IMAGES = {
    "dress": [
        "assets/dress_front.jpg",
        "assets/dress_back.jpg",
        "assets/dress_detail.jpg"
    ],
    "watch": [
        "assets/watch_front.jpg",
        "assets/watch_side.jpg",
        "assets/watch_detail.jpg"
    ]
}


def parse_args():
    parser = argparse.ArgumentParser(description="自建AI视觉流水线实验 v2")
    parser.add_argument("--category", choices=["dress", "watch"], default="dress")
    parser.add_argument("--iter", type=int, default=3, help="重复实验次数")
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--device", default="cuda", help="cuda / cpu / mps")
    parser.add_argument("--skip_video", action="store_true", help="跳过视频生成（节省时间）")
    # ★ 新增：模型选择参数
    parser.add_argument(
        "--scene_model", choices=["zimage", "flux", "sdxl"], default="zimage",
        help="场景图模型: zimage(默认,6B,Apache2.0) | flux(12B) | sdxl(兼容旧版)"
    )
    parser.add_argument(
        "--copy_model", choices=["qwen", "llama3"], default="qwen",
        help="文案模型: qwen(默认,中文更强) | llama3(英文更强)"
    )
    parser.add_argument(
        "--video_mode", choices=["local", "kling"], default="local",
        help="视频模式: local(默认,AnimateDiff) | kling(Kling AI API,$10/月)"
    )
    parser.add_argument("--kling_api_key", default="", help="Kling AI API Key（video_mode=kling时必填）")
    return parser.parse_args()


def run_experiment(args):
    output_dir = Path(args.output_dir) / (
        f"self_{args.category}_{args.scene_model}_{args.copy_model}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    product_attrs = PRODUCT_PRESETS[args.category]
    image_paths = SAMPLE_IMAGES[args.category]

    pipeline = SelfPipeline(
        device=args.device,
        skip_video=args.skip_video,
        scene_model=args.scene_model,
        copy_model=args.copy_model,
        video_mode=args.video_mode,
        kling_api_key=args.kling_api_key,
    )
    evaluator = Evaluator()
    logger = CostLogger(pipeline="self", category=args.category)

    rows = []

    for i in range(1, args.iter + 1):
        print(f"\n{'='*50}")
        print(f"第 {i}/{args.iter} 次实验 | 商品: {args.category}")
        print(f"{'='*50}")

        t_start = time.time()
        result = pipeline.run(image_paths, product_attrs, run_id=i, output_dir=output_dir)
        latency = round(time.time() - t_start, 2)

        scores = evaluator.evaluate(result, product_attrs)
        cost = logger.compute_cost(result["meta"], latency)

        row = {
            "pipeline": "self",
            "category": args.category,
            "iter": i,
            "white_score": scores["white_bg"],
            "scene_score": scores["scene_img"],
            "copy_score": scores["copywriting"],
            "video_score": scores.get("video", "N/A"),
            "total_cost_usd": cost["usd"],
            "total_cost_cny": cost["cny"],
            "latency_sec": latency,
            "token_in": result["meta"].get("token_in", 0),
            "token_out": result["meta"].get("token_out", 0),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False, indent=2))

    # 写 CSV
    csv_path = output_dir / "results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # 写摘要 JSON
    summary = {
        "pipeline": "self",
        "category": args.category,
        "iterations": args.iter,
        "avg_quality": round(sum(r["white_score"] + r["scene_score"] + r["copy_score"] for r in rows) / (args.iter * 3), 2),
        "avg_cost_usd": round(sum(r["total_cost_usd"] for r in rows) / args.iter, 4),
        "avg_latency_sec": round(sum(r["latency_sec"] for r in rows) / args.iter, 2),
        "results": rows
    }
    summary_path = output_dir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 实验完成！结果保存至: {output_dir}")
    print(f"   CSV:     {csv_path}")
    print(f"   摘要:    {summary_path}")
    return summary


if __name__ == "__main__":
    args = parse_args()
    run_experiment(args)
