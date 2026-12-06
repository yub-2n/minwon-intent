"""원문 기준 그룹 분할을 만든다 (학습 80% / 검증 10% / 평가 10%).

- AI Hub 학습용 원문 20만 개를 원문(group) 단위로 나눈다. 같은 원문에서 나온
  문장은 항상 같은 쪽에 들어간다.
- 층화 기준: 도전 과제 라벨(하위분류 70개)이 있으면 그것, 없으면 대분류.
  그래서 대분류 18개와 하위분류 70개 비율이 세 셋에서 비슷하게 유지된다.
- 원문 묶음 안에서 라벨이 갈리면 다수 라벨을 쓴다.
- AI Hub 공식 검증셋(val)은 원문이 전부 학습용에도 있어서 평가에 쓰지 않는다.
  대신 "우리 학습셋에 원문이 들어 있는 공식 검증 문장"을 누수 비교용 셋으로 표시한다.

입력: data/labels.parquet (src/explore_counts.py가 만든다)
출력:
  data/splits/sentences.parquet  문장별 id, group, split, category, label70
  outputs/02_split/summary.json  셋별 건수·누수 확인 결과 (숫자만)
  outputs/02_split/label70.txt   도전 과제 라벨 70개 목록

실행: python src/make_split.py
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MIN_GROUPS = 50  # 도전 과제 라벨로 쓰려면 원문이 이만큼은 있어야 한다


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "labels.parquet")
    df["sub_label"] = df["category"] + "/" + df["subcategory"].fillna("기타")
    df["is_etc"] = df["subcategory"].fillna("기타").eq("기타")

    tr = df[df.split == "train"].copy()

    # 원문 묶음별 다수 라벨 (대분류, 하위분류)
    def majority(s: pd.Series) -> str:
        return s.value_counts().index[0]

    groups = tr.groupby("group").agg(category=("category", majority), sub_label=("sub_label", majority))
    groups["is_etc"] = groups["sub_label"].str.endswith("/기타")

    # 도전 과제 라벨 70개: 기타 제외, 원문 50개 이상
    sub_counts = groups.loc[~groups.is_etc, "sub_label"].value_counts()
    label70 = sorted(sub_counts[sub_counts >= MIN_GROUPS].index)
    groups["label70"] = groups["sub_label"].where(groups["sub_label"].isin(label70))

    # 층화 키: label70이 있으면 그것, 없으면 대분류
    strat = groups["label70"].fillna("대분류:" + groups["category"])
    g_train, g_rest = train_test_split(groups.index, test_size=0.2, stratify=strat, random_state=SEED)
    g_val, g_test = train_test_split(g_rest, test_size=0.5, stratify=strat.loc[g_rest], random_state=SEED)
    groups["split"] = "train"
    groups.loc[g_val, "split"] = "val"
    groups.loc[g_test, "split"] = "test"

    # 문장에 붙이기 (라벨은 묶음 다수 라벨로 통일)
    cols = ["category", "label70", "split"]
    sent = tr[["id", "group"]].join(groups[cols], on="group")

    # 공식 검증셋: 원문이 우리 학습셋에 있는 문장만 누수 비교용으로 표시
    off = df[df.split == "val"][["id", "group"]].join(groups[cols], on="group")
    off = off[off["split"] == "train"].assign(split="official_val_leak")
    sent = pd.concat([sent, off], ignore_index=True)

    out_dir = ROOT / "data" / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    sent.to_parquet(out_dir / "sentences.parquet", index=False)

    # ---- 확인 ----
    gsets = {k: set(v) for k, v in groups.groupby("split").groups.items()}
    overlap = {
        "train∩val": len(gsets["train"] & gsets["val"]),
        "train∩test": len(gsets["train"] & gsets["test"]),
        "val∩test": len(gsets["val"] & gsets["test"]),
    }
    assert sum(overlap.values()) == 0, overlap
    assert sent.loc[sent.split == "official_val_leak", "group"].isin(gsets["train"]).all()

    def share(col: str) -> pd.DataFrame:
        return groups.groupby("split")[col].value_counts(normalize=True).unstack(0)

    cat_share = share("category")
    l70 = groups.dropna(subset=["label70"])
    l70_min = l70.groupby("split")["label70"].value_counts().unstack(0).min()

    summary = {
        "seed": SEED,
        "원문 수": groups["split"].value_counts().to_dict(),
        "문장 수": sent["split"].value_counts().to_dict(),
        "원문 겹침(0이어야 함)": overlap,
        "도전 과제": {
            "라벨 수": len(label70),
            "라벨이 있는 원문 수": l70["split"].value_counts().to_dict(),
            "셋별 라벨당 최소 원문 수": l70_min.astype(int).to_dict(),
        },
        "대분류 비율 최대 차이(학습 vs 평가, %p)": round(float((cat_share["train"] - cat_share["test"]).abs().max() * 100), 3),
        "라벨이 갈려 다수 라벨로 정한 원문 수": int((tr.groupby("group")["sub_label"].nunique() > 1).sum()),
    }
    out = ROOT / "outputs" / "02_split"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "label70.txt").write_text("\n".join(label70) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
