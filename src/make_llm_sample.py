"""LLM 비교용 표본(평가셋 306개)과 few-shot 예시(학습셋 36개)를 만든다.

- 평가 표본: 평가셋(test)에서 대분류 18개 라벨마다 원문 17개씩(정보통신이 원문 18개라 17로 맞춤).
  원문 하나에서 문장 하나만 무작위로 고른다. 작은 라벨도 똑같이 채점하려고 라벨별 같은 수로 뽑는다.
- few-shot 예시: 학습셋(train)에서 라벨마다 원문 2개, 문장 하나씩. 지시문이 너무 길어지지 않게
  80자 이하 문장에서만 고른다. 평가셋 문장은 예시로 쓰지 않는다.
- seed 42. 다시 돌려도 같은 표본이 나온다.

출력(민원 문장이 들어가서 data/ 안. git 제외)
  data/llm/sample_306.parquet  id, group, category, text
  data/llm/fewshot.parquet     category, text, id
이 두 파일을 본인 Google Drive `MyDrive/minwon-intent/llm/`에 올려 notebooks/02_llm_compare.ipynb에서 쓴다.

실행: python src/make_llm_sample.py
"""
import pandas as pd

from common import ROOT

SEED = 42
PER_LABEL = 17
SHOTS = 2
SHOT_MAX_CHARS = 80


def one_per_group(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sample(frac=1, random_state=SEED).drop_duplicates("group")


def main() -> None:
    df = pd.read_parquet(ROOT / "data" / "colab" / "minwon_splits.parquet")
    test = one_per_group(df[df.split == "test"])
    sample = (test.groupby("category", group_keys=False)
                  .apply(lambda g: g.sample(PER_LABEL, random_state=SEED))
                  .sort_values(["category", "id"]).reset_index(drop=True))

    train = one_per_group(df[df.split == "train"])
    train = train[train["text"].str.len() <= SHOT_MAX_CHARS]
    shots = (train.groupby("category", group_keys=False)
                  .apply(lambda g: g.sample(SHOTS, random_state=SEED))
                  .sort_values("category").reset_index(drop=True))

    assert not set(sample["group"]) & set(df.loc[df.split == "train", "group"]), "평가 표본 원문이 학습셋에 있음"
    assert sample["category"].value_counts().eq(PER_LABEL).all() and sample["category"].nunique() == 18

    out = ROOT / "data" / "llm"
    out.mkdir(parents=True, exist_ok=True)
    sample[["id", "group", "category", "text"]].to_parquet(out / "sample_306.parquet", index=False)
    shots[["category", "text", "id"]].to_parquet(out / "fewshot.parquet", index=False)
    print("평가 표본", len(sample), "| 라벨", sample["category"].nunique(), "| 평균 글자", round(sample["text"].str.len().mean(), 1))
    print("few-shot 예시", len(shots), "| 평균 글자", round(shots["text"].str.len().mean(), 1))


if __name__ == "__main__":
    main()
