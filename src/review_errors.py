"""대분류 RoBERTa 오류 사례 10개 표와 '담당 부서로 확인' 숫자를 만든다.

고르는 법 ('공통'은 src/review_common.py에서 따로 봤으므로 뺌)
- 평가셋 오류를 원문 하나당 한 개만 남긴다.
- 가장 자주 헷갈린 라벨 쌍 9개(PAIRS)에서 1개씩 무작위(seed 42).
- '공통'이 아닌 오류 중 확신이 가장 높은 1개.

판정(JUDGMENTS)은 Claude가 2026-12-06에 문장을 읽고 한 1차 판정이다. 사람 검토 전.
    model_error   = 진짜 모델 실수
    label_error   = 라벨이 틀려 보임(모델 예측이 더 맞아 보임)
    overlap       = 두 분야가 겹침(둘 다 맞을 수 있음)
    missing_info  = 문장에 판단할 정보가 부족

담당 부서로 확인: 부서마다 학습셋에서 가장 많은 대분류를 '부서의 주 분야'로 정하고
(원문 단위, 학습셋만 사용), 평가셋 오류에서 그 분야가 모델 예측/정답 라벨 중 어느 쪽과 같은지 센다.
부서 표본 30개 이상만. 한 부서가 여러 분야를 맡기도 해서 대략적인 확인이다.

출력: data/review/error_10.csv (민원 문장이 들어가서 data/ 안. git 제외)
실행: python src/review_errors.py
"""
import numpy as np
import pandas as pd

from common import ROOT

RUN = "category_roberta_e2_lr3e-05"
SEED = 42
MIN_DEPT = 30
PAIRS = [("교통", "자동차"), ("교통", "안전건설"), ("안전건설", "교통"), ("자동차", "교통"), ("건축허가", "안전건설"),
         ("문화_체육_관광", "산림"), ("안전건설", "건축허가"), ("산림", "안전건설"), ("보건소", "위생")]

JUDGMENTS = [
    ("label_error", "번호판 미부착 차량 단속 → 자동차. 담당도 차량등록과"),
    ("overlap", "차선 규제봉 파손: 교통이면서 도로 시설(안전건설)"),
    ("overlap", "도로 위 장애물(마대): 도로 관리(안전건설)이면서 교통"),
    ("model_error", "횡단보도 불법주정차 신고 → 자동차가 맞음. '횡단보도' 단어에 끌려 교통"),
    ("overlap", "구름다리·도로 정비 요청: 건축허가 언급이 있지만 담당은 건설도로과"),
    ("label_error", "산 옆 운동기구 고장: 담당이 산림농정과, 모델 산림이 맞아 보임"),
    ("label_error", "인도 위 입간판: 하위분류 '건축허가/옥외광고물'이 있고 담당도 건축과"),
    ("missing_info", "의자 시설 정비: 장소가 없어 공원(산림)인지 알 수 없음"),
    ("overlap", "코로나 집합금지 위반: 보건소/위생 둘 다 맡음, 담당은 문화위생과"),
    ("label_error", "불법주정차 과태료 → 자동차. 모델 확신 1.00으로 가장 자신 있게 '틀린' 오류"),
]


def main() -> None:
    z = np.load(ROOT / "data" / "probs" / RUN / "probs.npz", allow_pickle=False)
    labels = np.array(z["labels"])
    probs, y = z["test_probs"].astype(np.float32), z["test_y"]
    col = pd.read_parquet(ROOT / "data" / "colab" / "minwon_splits.parquet")
    test = col[col.split == "test"].reset_index(drop=True)
    assert (labels[y] == test["category"].to_numpy()).all(), "확률 파일과 평가셋 순서가 다름"

    lab_idx = {l: i for i, l in enumerate(labels)}
    test = test.assign(pred=labels[probs.argmax(1)], conf=probs.max(1).round(3),
                       p_true=probs[np.arange(len(test)), test["category"].map(lab_idx)].round(3))
    meta = pd.read_parquet(ROOT / "data" / "labels.parquet")[["id", "subcategory", "department"]]
    test = test.merge(meta, on="id", how="left")

    # ---- 오류 10개 ----
    err = test[test["pred"] != test["category"]].drop_duplicates("group")
    picks = [err[(err.category == a) & (err.pred == b)].sample(1, random_state=SEED) for a, b in PAIRS]
    rest = err[(err.category != "공통") & (err.pred != "공통")]
    picks.append(rest.sort_values("conf", ascending=False).head(1))
    sample = pd.concat(picks).reset_index(drop=True)
    assert len(sample) == len(JUDGMENTS)
    sample["no"] = range(1, len(sample) + 1)
    sample["judgment"] = [j for j, _ in JUDGMENTS]
    sample["reason"] = [r for _, r in JUDGMENTS]
    sample["judge"] = "Claude 1차(2026-12-06)"

    out = ROOT / "data" / "review"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["no", "id", "category", "subcategory", "pred", "conf", "p_true", "department", "judgment", "reason", "judge", "text"]
    sample[cols].to_csv(out / "error_10.csv", index=False, encoding="utf-8-sig")

    # ---- 담당 부서로 확인 ----
    train = col[col.split == "train"][["id", "group", "category"]].merge(meta, on="id").drop_duplicates("group")
    dept_main = train.groupby("department")["category"].agg(lambda s: s.value_counts().index[0])
    dept_n = train["department"].value_counts()
    t = test.assign(dept_main=test["department"].map(dept_main), dept_n=test["department"].map(dept_n))
    t = t[t["dept_n"] >= MIN_DEPT]
    e, c = t[t.pred != t.category], t[t.pred == t.category]

    print("평가셋 오류", int((test.pred != test.category).sum()), "/", len(test))
    print("판정", sample["judgment"].value_counts().to_dict())
    print(f"부서 확인(오류 {len(e)}개): 부서 주 분야 = 모델 예측 {(e.dept_main == e.pred).mean():.3f} | "
          f"= 정답 라벨 {(e.dept_main == e.category).mean():.3f} | 맞힌 문장에서 = 정답 {(c.dept_main == c.category).mean():.3f}")
    print("저장:", (out / "error_10.csv").relative_to(ROOT))


if __name__ == "__main__":
    main()
