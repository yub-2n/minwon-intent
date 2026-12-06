"""기준선 3개: 다수 클래스, 키워드 규칙, TF-IDF + 선형 SVM.

과제 2개(대분류 18, 하위분류 70) × 평가셋 3개에서 채점한다.
  - test                 우리 평가셋 (원문 단위로 나눠서 누수 없음)
  - test_unseen          그중 학습셋에 똑같은 문장이 없는 것만 (더 엄격)
  - official_val_leak    AI Hub 공식 검증셋 (원문이 학습셋에 있음, 누수 비교용)

키워드 규칙: 학습셋에서 라벨마다 "그 단어가 나오면 이 라벨일 확률이 50% 이상"인 단어 중
많이 나오는 100개를 골라 목록을 만들고, 문장에 나온 키워드 점수가 가장 큰 라벨을 고른다.
키워드가 하나도 없으면 가장 많은 라벨로 찍는다. 사람이 손으로 만든 규칙 대신
데이터에서 자동으로 뽑은 규칙이라, 규칙 방식이 낼 수 있는 점수의 대략적인 위쪽을 본다.

출력: outputs/03_baselines/ (지표 json, 라벨별 점수, 혼동행렬, 키워드 목록)
실행: python src/baselines.py
"""
import json
import re
import time
from collections import Counter, defaultdict

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from common import ROOT, evaluate, load_dataset, save_details, seed_everything, task_frame

OUT = ROOT / "outputs" / "03_baselines"
TOKEN = re.compile(r"[가-힣A-Za-z0-9]{2,}")
# 키워드 고르는 설정은 검증셋(val)에서 정했다(2026-12-05). 평가셋은 보지 않았다.
# 처음 설정(확률 높은 순 30개)은 드물게만 나오는 단어만 골라서 정확도가 다수 클래스보다
# 낮았다(대분류 val 정확도 약 0.11). 그래서 "확률 0.5 이상인 단어 중 많이 나오는 순"으로 바꿨다.
# val 대분류 Macro-F1: 최소확률 0.5 × 30개 0.395 / 100개 0.445 / 300개 0.460, 0.7·0.9는 더 낮음.
# 300개는 사람이 관리하는 규칙이라 보기 어려워 100개를 쓴다.
KW_PER_LABEL = 100
KW_MIN_PRECISION = 0.5
KW_MIN_DOCS = 20


def tokens(text: str) -> set[str]:
    return set(TOKEN.findall(text))


class KeywordRule:
    def fit(self, texts, labels):
        df_tok = Counter()
        df_tok_lab = defaultdict(Counter)
        for t, y in zip(texts, labels):
            for w in tokens(t):
                df_tok[w] += 1
                df_tok_lab[y][w] += 1
        self.default = Counter(labels).most_common(1)[0][0]
        self.keywords = {}
        for y, cnt in df_tok_lab.items():
            cands = [
                (w, c / df_tok[w]) for w, c in cnt.items() if c >= KW_MIN_DOCS and c / df_tok[w] >= KW_MIN_PRECISION
            ]
            cands.sort(key=lambda x: -cnt[x[0]])  # 많이 나오는 단어 먼저
            self.keywords[y] = dict(cands[:KW_PER_LABEL])
        self.index = defaultdict(list)
        for y, kws in self.keywords.items():
            for w, p in kws.items():
                self.index[w].append((y, p))
        return self

    def predict(self, texts):
        out = []
        for t in texts:
            score = Counter()
            for w in tokens(t):
                for y, p in self.index.get(w, ()):
                    score[y] += p
            out.append(score.most_common(1)[0][0] if score else self.default)
        return out


def make_eval_sets(d: pd.DataFrame) -> dict:
    train_texts = set(d.loc[d.split == "train", "text"])
    test = d[d.split == "test"]
    return {
        "test": test,
        "test_unseen": test[~test["text"].isin(train_texts)],
        "official_val_leak": d[d.split == "official_val_leak"],
    }


def run_task(df: pd.DataFrame, task: str) -> dict:
    d, col = task_frame(df, task)
    tr = d[d.split == "train"]
    labels = sorted(tr[col].unique())
    evals = make_eval_sets(d)
    res = {"labels": len(labels), "train_n": len(tr), "models": {}}

    def score(name, predict):
        res["models"][name] = {}
        for ename, e in evals.items():
            pred = predict(e["text"].tolist())
            res["models"][name][ename] = evaluate(e[col].tolist(), pred, labels)
            if ename == "test":
                save_details(OUT / task, name, e[col].tolist(), pred, labels)

    majority = tr[col].value_counts().index[0]
    score("majority", lambda xs: [majority] * len(xs))

    t0 = time.time()
    rule = KeywordRule().fit(tr["text"].tolist(), tr[col].tolist())
    score("keyword_rule", rule.predict)
    res["keyword_rule_sec"] = round(time.time() - t0, 1)
    (OUT / task).mkdir(parents=True, exist_ok=True)
    (OUT / task / "keywords.json").write_text(json.dumps(rule.keywords, ensure_ascii=False, indent=1), encoding="utf-8")

    t0 = time.time()
    # TF-IDF·SVM 설정은 처음에 흔히 쓰는 값으로 미리 정했고, 검증셋·평가셋을 보고 조정하지 않았다(2026-12-06 기록).
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3), min_df=3, max_features=300_000, sublinear_tf=True)
    X = vec.fit_transform(tr["text"])
    clf = LinearSVC(C=0.5, class_weight="balanced", random_state=42).fit(X, tr[col])
    score("tfidf_svm", lambda xs: clf.predict(vec.transform(xs)).tolist())
    res["tfidf_svm_sec"] = round(time.time() - t0, 1)
    return res


def main() -> None:
    seed_everything()
    df = load_dataset()
    results = {t: run_task(df, t) for t in ["category", "label70"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    rows = []
    for task, r in results.items():
        for m, sets in r["models"].items():
            for e, v in sets.items():
                rows.append({"task": task, "model": m, "eval": e, **v})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "metrics_table.csv", index=False, encoding="utf-8-sig")
    print(table.pivot_table(index=["task", "model"], columns="eval", values="macro_f1").round(3).to_string())
    print(json.dumps({t: {k: v for k, v in r.items() if k != "models"} for t, r in results.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
