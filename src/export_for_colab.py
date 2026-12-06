"""Colab 미세조정에 쓸 파일 하나를 만든다.

출력: data/colab/minwon_splits.parquet
  열: id, group, split, category, label70, text, is_unseen
  - split: train / val / test / official_val_leak
  - is_unseen: 평가셋(test) 문장 중 학습셋에 똑같은 문장이 없으면 True

이 파일은 본인 Google Drive에만 올린다(다른 사람과 공유 금지, AI Hub 이용 규칙).
실행: python src/export_for_colab.py
"""
from common import ROOT, load_dataset


def main() -> None:
    df = load_dataset()
    train_texts = set(df.loc[df.split == "train", "text"])
    df["is_unseen"] = (df["split"] == "test") & ~df["text"].isin(train_texts)
    out = ROOT / "data" / "colab"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "minwon_splits.parquet"
    df.to_parquet(path, index=False)
    print(path.relative_to(ROOT), f"{path.stat().st_size / 1e6:.1f} MB", df["split"].value_counts().to_dict())


if __name__ == "__main__":
    main()
