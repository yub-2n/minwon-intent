"""같은 306개 문장으로 LLM(zero/few-shot)과 기존 모델(RoBERTa·TF-IDF·키워드 규칙)을 채점한다. 대분류 18개.

입력
  data/llm/sample_306.parquet              (src/make_llm_sample.py)
  data/llm/preds_zero.parquet, preds_few.parquet   (notebooks/02_llm_compare.ipynb, 없으면 LLM은 건너뜀)
  data/probs/category_roberta_e2_lr3e-05/probs.npz (RoBERTa 평가셋 확률)
기존 모델 설정은 src/baselines.py와 같다(TF-IDF·규칙은 전체 학습셋으로 다시 학습, 약 6분).

출력(숫자만): outputs/07_llm/metrics.csv, per_label_f1.csv, summary.json
실행: python src/llm_compare.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

from baselines import KeywordRule
from common import ROOT

OUT = ROOT / "outputs" / "07_llm"
RUN = "category_roberta_e2_lr3e-05"


def score(y, pred, labels) -> dict:
    pred = pd.Series(pred).fillna("INVALID")
    return {
        "n": len(y),
        "macro_f1": round(float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "invalid": int((pred == "INVALID").sum()),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sample = pd.read_parquet(ROOT / "data" / "llm" / "sample_306.parquet")
    df = pd.read_parquet(ROOT / "data" / "colab" / "minwon_splits.parquet")
    train, test = df[df.split == "train"], df[df.split == "test"].reset_index(drop=True)
    labels = sorted(train["category"].unique())
    y = sample["category"].tolist()
    preds = {}

    # RoBERTa: 평가셋 확률에서 이 306개만
    z = np.load(ROOT / "data" / "probs" / RUN / "probs.npz", allow_pickle=False)
    names = np.array(z["labels"])
    # 순서 확인은 정답 라벨로만 한다. probs.npz의 id 배열은 Colab(numpy 2)에서 저장돼 로컬 numpy 1.x가 못 읽기 때문.
    # (2026-12-06 교차검증에서 id로 따로 확인해 val·test·official_val_leak 모두 순서가 같았음)
    assert (names[z["test_y"]] == test["category"].to_numpy()).all(), "확률 파일과 평가셋 순서가 다름"
    rob = dict(zip(test["id"], names[z["test_probs"].astype(np.float32).argmax(1)]))
    preds["roberta"] = [rob[i] for i in sample["id"]]

    # 키워드 규칙 · TF-IDF (src/baselines.py와 같은 설정)
    rule = KeywordRule().fit(train["text"].tolist(), train["category"].tolist())
    preds["keyword_rule"] = rule.predict(sample["text"].tolist())
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3, max_features=300_000, sublinear_tf=True)
    svm = LinearSVC(C=0.5, class_weight="balanced", random_state=42).fit(vec.fit_transform(train["text"]), train["category"])
    preds["tfidf_svm"] = svm.predict(vec.transform(sample["text"])).tolist()

    # LLM
    sec = {}
    for mode in ["zero", "few"]:
        p = ROOT / "data" / "llm" / f"preds_{mode}.parquet"
        if p.exists():
            r = pd.read_parquet(p).set_index("id")
            assert set(sample["id"]) <= set(r.index), f"{mode}: 표본 일부가 빠짐"
            preds[f"llm_{mode}"] = r.loc[sample["id"], "pred"].tolist()
            sec[f"llm_{mode}"] = round(float(r["sec"].mean()), 3)
        else:
            print(f"(LLM {mode} 결과 없음: {p.relative_to(ROOT)})")

    rows = [{"model": m, **score(y, p, labels), "sec_per_item": sec.get(m)} for m, p in preds.items()]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    per = {m: f1_score(y, pd.Series(p).fillna("INVALID"), labels=labels, average=None, zero_division=0) for m, p in preds.items()}
    pd.DataFrame(per, index=labels).round(3).to_csv(OUT / "per_label_f1.csv", encoding="utf-8-sig")
    (OUT / "summary.json").write_text(json.dumps({"n": len(sample), "per_label": 17, "rows": rows}, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
