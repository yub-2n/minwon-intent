"""여러 스크립트가 같이 쓰는 데이터 불러오기·평가 함수."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
TEXTS = ROOT / "data" / "texts.parquet"
SPLITS = ROOT / "data" / "splits" / "sentences.parquet"

# 평가에 쓰는 셋: 우리 평가셋(누수 없음)과 공식 검증셋(누수 있음)
EVAL_SETS = ["test", "official_val_leak"]


def build_texts() -> pd.DataFrame:
    """라벨 파일에서 문장 id와 문장(Q_refined)만 뽑아 data/texts.parquet에 저장한다."""
    rows = []
    for split in ["train", "val"]:
        for f in sorted((RAW / f"{split}_label").glob("*/*.json")):
            for d in json.loads(f.read_text(encoding="utf-8"))["documents"]:
                rows.append((d["id"], d["Q_refined"]))
    t = pd.DataFrame(rows, columns=["id", "text"]).drop_duplicates("id")
    t.to_parquet(TEXTS, index=False)
    return t


def load_dataset() -> pd.DataFrame:
    """분할 표(src/make_split.py)에 문장을 붙여 돌려준다."""
    texts = pd.read_parquet(TEXTS) if TEXTS.exists() else build_texts()
    df = pd.read_parquet(SPLITS).merge(texts, on="id", how="left", validate="one_to_one")
    assert df["text"].notna().all()
    return df


def task_frame(df: pd.DataFrame, task: str) -> tuple[pd.DataFrame, str]:
    """task='category'(대분류 18) 또는 'label70'(하위분류 70)에 맞는 행과 라벨 열."""
    if task == "category":
        return df, "category"
    if task == "label70":
        return df[df["label70"].notna()], "label70"
    raise ValueError(task)


def evaluate(y_true, y_pred, labels) -> dict:
    return {
        "n": int(len(y_true)),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
    }


def save_details(out_dir: Path, name: str, y_true, y_pred, labels) -> None:
    """라벨별 점수와 혼동행렬을 저장한다 (숫자만, 문장은 저장하지 않음)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    pd.DataFrame(rep).T.round(4).to_csv(out_dir / f"{name}_per_label.csv", encoding="utf-8-sig")
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(out_dir / f"{name}_confusion.csv", encoding="utf-8-sig")


def seed_everything(seed: int = 42) -> None:
    np.random.seed(seed)
