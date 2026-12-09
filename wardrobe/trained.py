"""Load locally trained numeric artifacts; no pickle or arbitrary code loading."""
from functools import lru_cache
from math import exp, isfinite
import json
from pathlib import Path

from wardrobe.ml_features import FEATURE_VERSION, HASH_DIM, feature_dict, from_item
from wardrobe.models import Item, Request, Score
from wardrobe.scoring import BaselineScorer


class TrainedScorer:
    def __init__(self, path: Path):
        import numpy as np
        from sklearn.feature_extraction import FeatureHasher

        payload = json.loads(path.read_text())
        if payload.get("feature_version") != FEATURE_VERSION or payload.get("hash_dim") != HASH_DIM:
            raise ValueError("Feature schema của model không khớp phiên bản app.")
        self.weights = np.asarray(payload["weights"], dtype=float)
        self.intercept = float(payload["intercept"])
        if self.weights.shape != (HASH_DIM,) or not np.isfinite(self.weights).all() or not isfinite(self.intercept):
            raise ValueError("Trọng số model không hợp lệ.")
        self.hasher = FeatureHasher(n_features=HASH_DIM, input_type="dict", alternate_sign=False)
        self.name = payload["model_id"] + "+rules-v2"
        self.metadata = payload["metadata"]
        self.baseline = BaselineScorer()

    @lru_cache(maxsize=4096)
    def margin(self, items: tuple[Item, ...]) -> float:
        features = self.hasher.transform([feature_dict(tuple(from_item(item) for item in items))])
        return float((features @ self.weights)[0] + self.intercept)

    def score(self, items: tuple[Item, ...], request: Request) -> Score:
        baseline = self.baseline.score(items, request)
        margin = self.margin(items)
        learned = 60 / (1 + exp(-max(-50, min(50, margin))))
        components = {"ML tương thích metadata": learned,
                      **{label: value * 0.4 for label, value in baseline.components.items()}}
        reasons = ("Model đã train từ outfit Polyvore thật và mẫu thay một món cùng loại; chỉ đọc tên/thuộc tính, chưa phân tích ảnh.",
                   "Điểm ghép 60 điểm ML với tối đa 40 điểm quy tắc hoàn cảnh/thuộc tính; chưa hiệu chuẩn thành xác suất mặc đẹp.") + baseline.reasons
        return Score(round(sum(components.values()), 2), components, reasons)
