"""'확신 낮으면 사람에게 넘기기' 분석.

모델이 자신 있는 문장만 자동 처리하고 나머지는 사람에게 넘길 때,
몇 %를 자동 처리할 수 있고 그때 정확도가 얼마인지 잰다.

규칙
- 임계값은 검증셋(val)에서만 고른다. 평가셋(test)은 고른 임계값으로 마지막에 한 번만 채점한다.
- 고르는 기준: 자동 처리분 정확도 >= 95% 중 자동 처리 비율이 가장 큰 임계값.
- RoBERTa 확신도 = 가장 높은 확률. 임계값 0.50~0.95(0.05 간격)에서 고르고,
  95%를 넘는 게 없으면 0.96~0.99(0.01 간격)까지 넓힌다(대분류가 이 경우, 2026-12-06).
- TF-IDF + SVM 확신도 = 1등과 2등 결정 점수 차이(margin). 값의 범위가 확률과 달라서
  검증셋 margin의 분위수(자동 처리 비율 100%~10%, 1% 간격)를 임계값 후보로 쓴다.
  TF-IDF 설정은 src/baselines.py와 같다.

입력: data/probs/<RUN>/probs.npz (Colab 노트북이 저장), data/splits, data/texts.parquet
출력: outputs/05_handoff/ (숫자만, 문장은 저장하지 않음)
실행: python src/handoff_analysis.py   (TF-IDF 재학습 때문에 약 10분)
"""
from __future__ import annotations  # 로컬 파이썬 3.9에서 `dict | None` 표기 쓰려고

import json
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from common import ROOT, load_dataset, task_frame

OUT = ROOT / "outputs" / "05_handoff"
TARGET_ACC = 0.95
# 대표 모델은 검증셋 점수로 고른다. 하위분류는 가중치 없는 실행이 val Macro-F1 0.5908로 가중치 실행(0.5865)보다 높아 대표다.
# (처음엔 test 점수가 높은 _cw를 썼는데, 2026-12-06 교차검증에서 "test를 보고 고른 셈"이라는 지적을 받고 바꿈)
RUNS = {"category": "category_roberta_e2_lr3e-05", "label70": "label70_roberta_e2_lr3e-05"}
GRID = np.round(np.arange(0.50, 0.951, 0.05), 2)
GRID_EXT = np.round(np.arange(0.96, 0.991, 0.01), 2)


def at_threshold(conf, pred, y, t) -> dict:
    m = conf >= t
    auto = m.any()
    return {
        "threshold": float(t),
        "auto_rate": round(float(m.mean()), 4),
        "auto_acc": round(float((pred[m] == y[m]).mean()), 4) if auto else None,
        # 자동 처리된 문장에 남은 라벨만 평균. 전체 Macro-F1과 직접 비교하지 않는다.
        "auto_macro_f1": round(float(f1_score(y[m], pred[m], labels=np.unique(y[m]), average="macro", zero_division=0)), 4) if auto else None,
        "handed_acc_if_model": round(float((pred[~m] == y[~m]).mean()), 4) if (~m).any() else None,
    }


def choose(rows: list[dict]) -> dict | None:
    ok = [r for r in rows if r["auto_acc"] is not None and r["auto_acc"] >= TARGET_ACC]
    return max(ok, key=lambda r: r["auto_rate"]) if ok else None


def by_label(conf, pred, y, t, label_names) -> pd.DataFrame:
    m = conf >= t
    df = pd.DataFrame({"label": label_names[y], "handed": ~m, "correct": pred == y})
    g = df.groupby("label").agg(n=("handed", "size"), handed_rate=("handed", "mean"), handed_n=("handed", "sum"),
                                model_acc=("correct", "mean"))
    return g.sort_values("handed_rate", ascending=False).round(4)


def analyze(name, conf_val, pred_val, y_val, conf_test, pred_test, y_test, grid, label_names, ext_grid=None) -> dict:
    rows = [at_threshold(conf_val, pred_val, y_val, t) for t in grid]
    chosen, extended = choose(rows), False
    if chosen is None and ext_grid is not None:
        rows += [at_threshold(conf_val, pred_val, y_val, t) for t in ext_grid]
        chosen, extended = choose(rows), True
    pd.DataFrame(rows).to_csv(OUT / f"{name}_val_thresholds.csv", index=False, encoding="utf-8-sig")
    if chosen is None:  # 그래도 없으면 정확도가 가장 높은 임계값
        chosen = max(rows, key=lambda r: r["auto_acc"] or 0)
    t = chosen["threshold"]
    test = at_threshold(conf_test, pred_test, y_test, t)
    by_label(conf_test, pred_test, y_test, t, label_names).to_csv(OUT / f"{name}_test_by_label.csv", encoding="utf-8-sig")
    return {
        "val_chosen": chosen,
        "range_extended": extended,
        "test": test,
        "test_all_auto_acc": round(float((pred_test == y_test).mean()), 4),
    }


def roberta(task: str) -> tuple[dict, dict]:
    path = ROOT / "data" / "probs" / RUNS[task] / "probs.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path.relative_to(ROOT)} 없음: Colab 노트북 01의 부록 1로 이 실행의 확률을 먼저 뽑을 것")
    z = np.load(path, allow_pickle=False)
    names = z["labels"]
    pv, pt = z["val_probs"].astype(np.float32), z["test_probs"].astype(np.float32)
    res = analyze(f"{task}_roberta", pv.max(1), pv.argmax(1), z["val_y"], pt.max(1), pt.argmax(1), z["test_y"],
                  GRID, names, GRID_EXT)
    res["run"] = RUNS[task]
    return res, {"val_n": len(z["val_y"]), "test_n": len(z["test_y"])}


def tfidf(df: pd.DataFrame, task: str) -> dict:
    d, col = task_frame(df, task)
    tr, va, te = (d[d.split == s] for s in ["train", "val", "test"])
    labels = np.array(sorted(tr[col].unique()))
    t0 = time.time()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3, max_features=300_000, sublinear_tf=True)
    clf = LinearSVC(C=0.5, class_weight="balanced", random_state=42).fit(vec.fit_transform(tr["text"]), tr[col])
    assert list(clf.classes_) == list(labels)

    def margin_pred(frame):
        s = clf.decision_function(vec.transform(frame["text"]))
        top2 = np.sort(s, axis=1)[:, -2:]
        return top2[:, 1] - top2[:, 0], s.argmax(1)

    lab2id = {l: i for i, l in enumerate(labels)}
    mv, pv = margin_pred(va)
    mt, pt = margin_pred(te)
    yv, yt = va[col].map(lab2id).to_numpy(), te[col].map(lab2id).to_numpy()
    # margin 분위수: 자동 처리 비율 100%, 99%, ..., 10%가 되는 값
    grid = np.quantile(mv, np.round(np.arange(0.0, 0.901, 0.01), 2))
    res = analyze(f"{task}_tfidf", mv, pv, yv, mt, pt, yt, grid, labels)
    res["train_sec"] = round(time.time() - t0, 1)
    res["note"] = "threshold = SVM margin(1등-2등), 검증셋 분위수에서 고름"
    return res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_dataset()
    summary = {"target_acc": TARGET_ACC, "rule": "임계값은 val에서만 선택, test는 한 번만 채점"}
    for task in ["category", "label70"]:
        rob, sizes = roberta(task)
        tf = tfidf(df, task)
        assert sizes["test_n"] == len(task_frame(df, task)[0].query("split == 'test'")), "평가셋 크기가 다름"
        summary[task] = {"roberta": rob, "tfidf": tf}
        print(task, "RoBERTa", rob["test"], "| TF-IDF", tf["test"])
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
