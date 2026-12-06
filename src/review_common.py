"""대분류 '공통' 라벨 50개 직접 확인용 표를 만든다.

- 평가셋(test)에서 정답이 '공통'인 문장을 원문 하나당 한 개만 남기고 무작위 50개(seed 42).
- 대분류 RoBERTa 예측·확신도, 하위분류, 담당 부서를 붙인다.
- 판정(JUDGMENTS)은 Claude가 2026-12-06에 문장을 읽고 한 1차 판정이다. 사람 검토 전.
    A = 특정 분야가 분명(모델 예측이 더 맞아 보임)
    B = '공통'이 맞아 보임(여러 분야가 섞이거나 맞는 분야가 없음)
    C = 애매
- 출력: data/review/common_50.csv (민원 문장이 들어가서 data/ 안에 둔다. git 제외)

참고: Colab에서 저장한 probs.npz의 문장 id 배열은 numpy 2로 저장돼서 로컬 numpy 1.x가 못 읽는다.
그래서 같은 순서인 data/colab/minwon_splits.parquet의 test 행으로 id를 붙이고, 정답 라벨이
줄마다 같은지로 순서를 확인한다.

실행: python src/review_common.py
"""
import numpy as np
import pandas as pd

from common import ROOT

RUN = "category_roberta_e2_lr3e-05"
SEED = 42
N = 50

# (판정, 짧은 이유) — 표본 순서(1~50)대로
JUDGMENTS = [
    ("A", "노상주차 개인 사용 계도 → 자동차"),
    ("C", "주차 관련 법 개정 건의, 분야 애매"),
    ("B", "법원 통지 문의, 맞는 분야 없음"),
    ("A", "주민등록증 분실 확인 → 행정"),
    ("C", "부설주차장 요금 문의, 교통/건축 애매"),
    ("A", "안전체험관 설립 요청 → 안전건설"),
    ("A", "문화재 관리 급여 → 문화_체육_관광"),
    ("B", "홍보용 차량 지원 제안, 맞는 분야 없음"),
    ("A", "교량 허가 → 건축허가"),
    ("B", "초등학교 신축 요청(교육), 맞는 분야 없음"),
    ("A", "공원 사고 보상 → 산림(공원)"),
    ("A", "재건축 공사 소음·분진 → 환경미화"),
    ("A", "신축 공사 소음·분진 → 건축허가/환경"),
    ("A", "공무원 징계 문의 → 행정"),
    ("A", "택시 기사 고발 → 교통"),
    ("C", "산의 무덤 증가, 모델은 복지로 틀림"),
    ("A", "호텔 용도 변경 → 건축허가"),
    ("A", "화단 훼손·나무 쓰러짐 → 산림"),
    ("A", "시 예산 문의 → 경제"),
    ("A", "공사 소음 → 환경미화"),
    ("A", "구청장 부속실 연결 → 행정"),
    ("A", "가로등 보수 → 안전건설"),
    ("A", "방역 수칙 위반 신고 → 위생"),
    ("A", "수원지 주차시설 → 문화_체육_관광"),
    ("A", "청소 차량 운행시간 → 환경미화"),
    ("A", "쇼핑몰 유치·일자리 → 경제"),
    ("A", "투기과열지구 해제 → 토지"),
    ("C", "공사 차량 사고 위험, 교통/건축 애매"),
    ("A", "결격사유 조회 → 행정"),
    ("A", "마스크 미착용·노상방뇨 → 위생"),
    ("C", "교통영향평가 서류, 교통/건축 애매"),
    ("B", "관공서 알바 선발 문의, 맞는 분야 없음"),
    ("C", "공원 화장실 전망 불만, 산림/건축 애매"),
    ("A", "상가 지붕 미끄럼 위험 → 안전건설"),
    ("A", "군항제 개선 → 문화_체육_관광"),
    ("A", "아파트 하자 → 건축허가"),
    ("C", "벌집 제거(소방), 모델은 산림"),
    ("C", "이삿짐센터 신고, 분야 애매"),
    ("A", "차량 운행 정지 → 자동차"),
    ("A", "부동산중개업 담당 → 토지"),
    ("A", "재건축 상가 소유자 자격 → 건축허가"),
    ("C", "환경미화원 채용 문의, 모델은 단어만 보고 환경미화"),
    ("A", "입주 사전점검 → 건축허가"),
    ("C", "경로당 국기게양대, 분야 애매"),
    ("A", "구청 화분 교체 → 안전건설"),
    ("C", "쇼핑몰 유치 건의, 모델은 건축허가로 틀림"),
    ("A", "여권 발급 문의 → 행정(하위분류 '행정/여권'이 따로 있음)"),
    ("A", "정신건강복지센터 불친절 → 보건소"),
    ("A", "유흥업소 집합금지 위반 → 위생"),
    ("B", "전봇대·가로등·신호등 관리부서, 여러 부서가 섞임"),
]


def main() -> None:
    z = np.load(ROOT / "data" / "probs" / RUN / "probs.npz", allow_pickle=False)
    labels, probs, y = z["labels"], z["test_probs"].astype(np.float32), z["test_y"]
    col = pd.read_parquet(ROOT / "data" / "colab" / "minwon_splits.parquet")
    test = col[col.split == "test"].reset_index(drop=True)
    assert (labels[y] == test["category"].to_numpy()).all(), "확률 파일과 평가셋 순서가 다름"

    test = test.assign(pred=labels[probs.argmax(1)], conf=probs.max(1).round(3))
    meta = pd.read_parquet(ROOT / "data" / "labels.parquet")[["id", "subcategory", "department"]]
    test = test.merge(meta, on="id", how="left")

    common = test[test["category"] == "공통"]
    sample = common.drop_duplicates("group").sample(N, random_state=SEED).reset_index(drop=True)
    assert len(JUDGMENTS) == N
    sample["no"] = range(1, N + 1)
    sample["judgment"] = [j for j, _ in JUDGMENTS]
    sample["reason"] = [r for _, r in JUDGMENTS]
    sample["judge"] = "Claude 1차(2026-12-06)"

    out = ROOT / "data" / "review"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["no", "id", "pred", "conf", "subcategory", "department", "judgment", "reason", "judge", "text"]
    sample[cols].to_csv(out / "common_50.csv", index=False, encoding="utf-8-sig")

    counts = sample["judgment"].value_counts().reindex(["A", "B", "C"]).to_dict()
    pred_common = sample[sample["pred"] == "공통"]
    print("평가셋 공통", len(common), "| 공통으로 맞힌 비율", round((common["pred"] == "공통").mean(), 3))
    print("판정", counts, "| 모델이 공통으로 맞힌", len(pred_common), "중 B", int((pred_common["judgment"] == "B").sum()))
    print("저장:", (out / "common_50.csv").relative_to(ROOT))


if __name__ == "__main__":
    main()
