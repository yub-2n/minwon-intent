"""민원 분야 분류기: 모델 불러오기, 분류, 근거 단어, 여러 건 처리.

모델: Colab에서 미세조정한 대분류 RoBERTa(category_roberta_e2_lr3e-05)의 체크포인트 중
config.json과 model.safetensors만 models/category/에 둔다(git 제외). 토크나이저는 학습 때와 같은
klue/roberta-base를 Hugging Face에서 받는다.

자동 처리 기준(확신 임계값)은 src/handoff_analysis.py가 검증셋에서 고른 값(outputs/05_handoff/summary.json)을 쓴다.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "category"
TOKENIZER = "klue/roberta-base"
MAX_LEN = 64            # 학습 때와 같음
DEFAULT_THRESHOLD = 0.96


def load_threshold() -> float:
    try:
        s = json.loads((ROOT / "outputs" / "05_handoff" / "summary.json").read_text(encoding="utf-8"))
        return float(s["category"]["roberta"]["val_chosen"]["threshold"])
    except (OSError, KeyError, ValueError):
        return DEFAULT_THRESHOLD


def load_threshold_curve() -> list[dict]:
    """검증셋에서 잰 임계값별 자동 처리 비율·정확도 (숫자만)."""
    import csv
    path = ROOT / "outputs" / "05_handoff" / "category_roberta_val_thresholds.csv"
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig") as f:
        return [{"threshold": float(r["threshold"]), "auto_rate": float(r["auto_rate"]), "auto_acc": float(r["auto_acc"])}
                for r in csv.DictReader(f)]


@dataclass
class Result:
    text: str
    label: str
    confidence: float
    auto: bool
    top: list[tuple[str, float]]

    def as_dict(self) -> dict:
        return {"text": self.text, "label": self.label, "confidence": round(self.confidence, 4), "auto": self.auto,
                "top": [{"label": l, "prob": round(p, 4)} for l, p in self.top]}


class Classifier:
    def __init__(self, model_dir: Path = MODEL_DIR, device: str | None = None):
        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(f"{model_dir} 에 config.json·model.safetensors가 없습니다. app/README.md를 보세요.")
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(TOKENIZER)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(self.device).eval()
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.threshold = load_threshold()

    @torch.inference_mode()
    def probs(self, texts: list[str], batch_size: int = 32) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tok(texts[i:i + batch_size], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
            logits = self.model(**enc.to(self.device)).logits
            out.append(torch.softmax(logits.float(), -1).cpu())
        return torch.cat(out) if out else torch.empty(0, len(self.labels))

    def _result(self, text: str, p: torch.Tensor, threshold: float) -> Result:
        vals, idx = p.topk(3)
        top = [(self.labels[i], float(v)) for v, i in zip(vals, idx)]
        return Result(text=text, label=top[0][0], confidence=top[0][1], auto=top[0][1] >= threshold, top=top)

    def classify(self, text: str, threshold: float | None = None) -> Result:
        return self._result(text, self.probs([text])[0], self.threshold if threshold is None else threshold)

    def classify_many(self, texts: list[str], threshold: float | None = None) -> list[Result]:
        th = self.threshold if threshold is None else threshold
        return [self._result(t, p, th) for t, p in zip(texts, self.probs(texts))]

    def explain(self, text: str, label: str | None = None) -> list[dict]:
        """근거 단어: 어절(띄어쓰기 단위)을 하나씩 지워 보고, 예측 분야의 확률이 얼마나 떨어지는지 잰다.

        많이 떨어질수록 모델이 그 단어를 근거로 썼다는 뜻이다(occlusion 방식).
        score는 로그 확률이 떨어진 정도다. 확신이 0.99처럼 높으면 확률 차이(drop)는 작게 나와서
        어떤 단어가 중요한지 구분이 안 되기 때문에, 화면 강조에는 score를 쓴다.
        """
        words = text.split()
        if not words:
            return []
        base = self.probs([text])[0]
        k = self.labels.index(label) if label else int(base.argmax())
        variants = [" ".join(words[:i] + words[i + 1:]) for i in range(len(words))]
        after = self.probs(variants)[:, k]
        eps = 1e-6
        scores = torch.log(base[k] + eps) - torch.log(after + eps)
        return [{"word": w, "drop": round(float(base[k] - a), 4), "score": round(float(s), 4)}
                for w, a, s in zip(words, after, scores)]


def summarize(results: list[Result]) -> dict:
    by_label: dict[str, dict] = {}
    for r in results:
        b = by_label.setdefault(r.label, {"label": r.label, "count": 0, "auto": 0})
        b["count"] += 1
        b["auto"] += int(r.auto)
    return {
        "total": len(results),
        "auto": sum(r.auto for r in results),
        "review": sum(not r.auto for r in results),
        "by_label": sorted(by_label.values(), key=lambda b: -b["count"]),
    }
