"""2단계(RAG) 데이터 정리: AI Hub '공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터'(dataSetSn=71852).

압축을 풀지 않고 zip 안의 JSON을 바로 읽어서 표 두 개로 만든다.

- data/rag/consults.parquet : 상담 1건 = 1줄. 민원인 질문(question)과 담당자 답변(answer)을 나눠 둔다.
    kind = "qa"   : "제목 / Q: / A:" 꼴의 서면 민원 (답변 초안 평가에 쓴다)
           "call" : 국립아시아문화전당 전화 상담 녹취 (상담원·고객 대화, Q/A로 안 나뉨)
           "other": Q나 A 표시가 없어 나누지 못한 것
- data/rag/qa.parquet       : 질의응답 라벨 1문항 = 1줄. source_id로 어느 상담에서 나온 질문인지 안다.
                              검색 채점(Hit@k)에 쓴다: 이 질문으로 찾았을 때 원래 상담이 상위 k개에 드는가.
- outputs/08_rag/prepare_summary.json : 건수만 (문장 원문은 넣지 않는다).

train/val은 AI Hub가 나눈 그대로 쓴다. 두 셋 사이에 같은 source_id나 같은 본문은 없다(2026-12-07 확인, 아래에서 다시 확인).

실행: python src/rag_prepare.py
"""
from __future__ import annotations

import json
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "24.공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터" / "3.개방데이터" / "1.데이터"
OUT_DATA = ROOT / "data" / "rag"
OUT_NUM = ROOT / "outputs" / "08_rag"

TITLE = re.compile(r"^\s*제목\s*:\s*(.*)$", re.M)
Q_MARK = re.compile(r"^\s*Q\s*:\s*", re.M)
A_MARK = re.compile(r"^\s*A\s*:\s*", re.M)


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def read_zip(path: Path):
    """zip 안의 JSON 파일마다 상담 목록을 돌려준다."""
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".json"):
                continue
            with zf.open(info) as f:
                yield from json.load(f)


def split_qa(text: str) -> tuple[str, str, str, str]:
    """본문을 (kind, title, question, answer)로 나눈다.

    첫 'Q :'부터 첫 'A :' 전까지가 질문, 첫 'A :' 뒤 전부가 답변이다.
    (Q/A가 두 번 이상 나오는 상담 몇 건은 두 번째 Q부터 답변 쪽에 붙는다.)
    """
    t = TITLE.search(text)
    title = t.group(1).strip() if t else ""
    q, a = Q_MARK.search(text), A_MARK.search(text)
    if q and a and q.start() < a.start():
        return "qa", title, text[q.end():a.start()].strip(), text[a.end():].strip()
    head = text.lstrip()[:300]
    if head.startswith("상담원") or "\n고객" in head:
        return "call", title, "", ""
    return "other", title, "", ""


def main() -> None:
    consults, qas = [], []
    for zp in sorted(SRC.rglob("*.zip")):
        name = nfc(zp.stem)                       # 예: TS_중앙행정기관, VL_지방행정기관_질의응답
        prefix, org = name.split("_")[0], name.split("_")[1]
        split = "train" if prefix.startswith("T") else "val"
        if prefix in ("TS", "VS"):
            for r in read_zip(zp):
                kind, title, question, answer = split_qa(r["consulting_content"])
                consults.append({
                    "split": split, "org": org, "source_id": r["source_id"], "source": r["source"],
                    "date": r.get("consulting_date", ""), "category": r.get("consulting_category", ""),
                    "kind": kind, "title": title, "question": question, "answer": answer,
                    "content": r["consulting_content"],
                })
        elif name.endswith("_질의응답"):
            for r in read_zip(zp):
                for ins in r["instructions"]:
                    for d in ins["data"]:
                        qas.append({
                            "split": split, "org": org, "source_id": r["source_id"],
                            "instruction_id": d.get("instruction_id"), "task_category": d.get("task_category", ""),
                            "question": d["instruction"], "answer": d.get("output", ""),
                        })

    c = pd.DataFrame(consults)
    q = pd.DataFrame(qas)

    # 확인: source_id는 상담마다 하나, train/val 사이에 겹침 없음, 질의응답의 원래 상담이 모두 있음
    assert not c.duplicated(["split", "source_id"]).any(), "같은 셋 안에 source_id가 겹친다"
    tr, va = c[c.split == "train"], c[c.split == "val"]
    overlap_id = len(set(tr.source_id) & set(va.source_id))
    overlap_text = int(va.content.isin(set(tr.content)).sum())
    missing = q.merge(c[["split", "source_id"]], how="left", on=["split", "source_id"], indicator=True)
    n_missing = int((missing["_merge"] == "left_only").sum())

    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_NUM.mkdir(parents=True, exist_ok=True)
    c.to_parquet(OUT_DATA / "consults.parquet", index=False)
    q.to_parquet(OUT_DATA / "qa.parquet", index=False)

    lens = c.content.str.len()
    summary = {
        "dataset": "AI Hub 공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터 (dataSetSn=71852)",
        "consults": {s: int(n) for s, n in c.split.value_counts().items()},
        "consults_by_kind": {f"{s}/{k}": int(n) for (s, k), n in c.groupby(["split", "kind"]).size().items()},
        "consults_by_org": {f"{s}/{o}": int(n) for (s, o), n in c.groupby(["split", "org"]).size().items()},
        "top_sources_train": dict(Counter(tr.source).most_common(10)),
        "content_len_median": int(lens.median()),
        "content_len_p90": int(lens.quantile(0.9)),
        "qa_items": {s: int(n) for s, n in q.split.value_counts().items()},
        "qa_by_type": {f"{s}/{t}": int(n) for (s, t), n in q.groupby(["split", "task_category"]).size().items()},
        "qa_consults_covered": {s: int(g.source_id.nunique()) for s, g in q.groupby("split")},
        "checks": {"train_val_same_source_id": overlap_id, "val_content_in_train": overlap_text,
                   "qa_without_consult": n_missing},
    }
    (OUT_NUM / "prepare_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
