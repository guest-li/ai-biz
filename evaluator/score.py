from pathlib import Path
import numpy as np
from PIL import Image


class Evaluator:
    def evaluate(self, result, product_attrs):
        scores = {
            "white_bg": self._score_white_bg(result["white_bg"]),
            "scene_img": self._score_scene_img(result["scene_img"]),
            "copywriting": self._score_copywriting(result["copywriting"], product_attrs),
        }
        if result.get("video"):
            scores["video"] = self._score_video(result["video"])
        return scores

    def _score_white_bg(self, img_path):
        """0–10: measures how white the background corners are."""
        img = Image.open(img_path).convert("RGB")
        arr = np.array(img, dtype=float)
        h, w = arr.shape[:2]
        margin = max(h, w) // 10
        corners = np.concatenate([
            arr[:margin, :margin].reshape(-1, 3),
            arr[:margin, -margin:].reshape(-1, 3),
            arr[-margin:, :margin].reshape(-1, 3),
            arr[-margin:, -margin:].reshape(-1, 3),
        ])
        whiteness = np.mean(corners) / 255.0
        return round(whiteness * 10, 1)

    def _score_scene_img(self, img_path):
        """0–10: resolution adequacy + contrast."""
        img = Image.open(img_path)
        w, h = img.size
        res_score = min(w * h / (512 * 512), 1.0)
        grey = np.array(img.convert("L"), dtype=float)
        contrast = min(grey.std() / 60.0, 1.0)
        return round((res_score * 0.4 + contrast * 0.6) * 10, 1)

    def _score_copywriting(self, text, product_attrs):
        """0–10: keyword coverage + length."""
        if not text:
            return 0.0
        features = product_attrs.get("features", [])
        brand = product_attrs.get("brand", "")
        keywords = features + ([brand] if brand else [])
        text_lower = text.lower()
        hits = sum(1 for kw in keywords if kw.lower() in text_lower)
        coverage = hits / max(len(keywords), 1)
        # Ideal length 100–400 chars
        length_score = min(len(text) / 200.0, 1.0) if len(text) < 200 else max(1 - (len(text) - 200) / 800, 0.6)
        return round((coverage * 0.6 + length_score * 0.4) * 10, 1)

    def _score_video(self, video_path):
        """0–10: file exists and has reasonable size."""
        p = Path(video_path)
        if not p.exists():
            return 0.0
        size_mb = p.stat().st_size / 1e6
        return min(round(size_mb * 2, 1), 10.0)
