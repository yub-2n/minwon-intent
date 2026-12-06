"""데이터 첫 탐색: 건수, 원문 묶음, 하위분류 분포, 학습·검증 사이 누수.

- 문장 id는 "B612-0"처럼 "원문 id-번호" 꼴이다. "-" 앞을 원문 묶음(group)으로 본다.
- 결과는 outputs/01_explore/ 에 숫자만 저장한다(민원 원문은 저장하지 않음).

실행: python src/explore_counts.py
"""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs" / "01_explore"


def load(split: str) -> pd.DataFrame:
    rows = []
    for f in sorted((RAW / f"{split}_label").glob("*/*.json")):
        for d in json.loads(f.read_text(encoding="utf-8"))["documents"]:
            it = d["labeling"]["intent"]
            rows.append(
                {
                    "split": split,
                    "id": d["id"],
                    "group": d["id"].rsplit("-", 1)[0],
                    "category": it["category"],
                    "subcategory": it.get("subcategory"),
                    "predication": it["predication"],
                    "department": d["labeling"].get("department"),
                    "n_chars": len(d["Q_refined"]),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.concat([load("train"), load("val")], ignore_index=True)
    df["label"] = df["category"] + "/" + df["subcategory"].fillna("(없음)")
    df.to_parquet(ROOT / "data" / "labels.parquet", index=False)  # data/ 안이라 커밋 안 됨

    s = {}
    for split, g in df.groupby("split"):
        s[split] = {
            "문장 수": len(g),
            "원문 묶음 수": g["group"].nunique(),
            "묶음당 문장 수(중앙값)": float(g.groupby("group").size().median()),
        }
    tr = set(df.loc[df.split == "train", "group"])
    va = set(df.loc[df.split == "val", "group"])
    s["누수"] = {
        "학습·검증에 같이 있는 원문 묶음 수": len(tr & va),
        "검증 묶음 중 그 비율": round(len(tr & va) / len(va), 4),
    }
    mixed = df.groupby("group")["label"].nunique()
    s["라벨 일관성"] = {"묶음 안에서 하위분류가 갈리는 묶음 수": int((mixed > 1).sum())}

    lab = df["label"].value_counts()
    s["하위분류"] = {
        "고유 개수": int(lab.size),
        "'기타' 하위분류 비율": round(float((df["subcategory"] == "기타").mean()), 4),
        "하위분류 없음 비율": round(float(df["subcategory"].isna().mean()), 4),
        "100문장 미만 하위분류 수": int((lab < 100).sum()),
        "상위 10개가 차지하는 비율": round(float(lab.head(10).sum() / len(df)), 4),
    }
    grp_lab = df.drop_duplicates("group")["label"].value_counts()
    s["하위분류(원문 기준)"] = {
        "원문 50개 미만 하위분류 수": int((grp_lab < 50).sum()),
        "원문 10개 미만 하위분류 수": int((grp_lab < 10).sum()),
        "가장 적은 하위분류 원문 수": int(grp_lab.min()),
    }

    (OUT / "summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame({"문장 수": lab, "원문 수": grp_lab}).fillna(0).astype(int).to_csv(OUT / "subcategory_counts.csv", encoding="utf-8-sig")
    df["category"].value_counts().to_csv(OUT / "category_counts.csv", encoding="utf-8-sig")
    print(json.dumps(s, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
