class CostLogger:
    # Estimated USD cost per pipeline run by component
    _SCENE_COST = {"zimage": 0.0015, "flux": 0.004, "sdxl": 0.002}
    _COPY_COST  = {"qwen": 0.0008, "llama3": 0.0008}
    _VIDEO_COST = {"local": 0.003, "kling": 0.10, "skipped": 0.0}
    CNY_RATE = 7.25

    def __init__(self, pipeline, category):
        self.pipeline = pipeline
        self.category = category

    def compute_cost(self, meta, latency):
        scene  = meta.get("scene_model", "zimage")
        copy   = meta.get("copy_model",  "qwen")
        video  = meta.get("video_mode",  "skipped")
        usd = (
            self._SCENE_COST.get(scene, 0.002)
            + self._COPY_COST.get(copy, 0.001)
            + self._VIDEO_COST.get(video, 0.0)
        )
        return {"usd": round(usd, 4), "cny": round(usd * self.CNY_RATE, 4)}
