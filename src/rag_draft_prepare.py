"""2단계(RAG) 답변 초안 준비: 평가할 민원 50건을 고르고, 각각 비슷한 과거 상담 3건을 찾아 Colab용 파일을 만든다.

- 평가 민원: val 상담 중 서면 민원(kind=qa) 941건에서 무작위 50건(seed 42).
  민원인 질문(제목 + Q)만 LLM에 주고, 실제 공무원 답변(A)은 채점 때만 쓴다.
- 찾는 곳: train 상담 8,085건만 (자기 자신이나 val 상담은 못 찾게 해서 새 민원이 들어온 상황처럼).
- 찾는 법: src/rag_search.py에서 dev로 고른 하이브리드(BM25 + bge-m3, RRF). 조각 점수 최댓값으로 상담 순위.
- 참고 상담은 질문 400자, 답변 900자까지만 넣는다(지시문 길이를 T4에 맞추려고, 미리 정한 값).

결과
- data/rag/draft_input.parquet : Colab에 올릴 파일 (eval_id, 질문, 참고 상담 3건 JSON). 실제 답변은 넣지 않는다.
- data/rag/draft_gold.parquet  : 채점용 실제 답변 (로컬에만).
- outputs/08_rag/draft_prepare_summary.json : 건수·설정만.

실행: .venv/bin/python src/rag_draft_prepare.py   (bge-m3 조각 임베딩이 data/rag/index/bgem3/에 있어야 함)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_search import BM25, DATA, OUT, Embedder, INDEX, doc_ranking, make_chunks, rrf  # noqa: E402

N_EVAL, SEED, TOP = 50, 42, 3
Q_CHARS, A_CHARS = 400, 900


def main() -> None:
    consults = pd.read_parquet(DATA / "consults.parquet")
    chunks = make_chunks(consults)
    emb = np.load(INDEX / "bgem3" / "chunks.npy")
    assert len(emb) == len(chunks), "조각 수가 다르다. src/rag_search.py를 먼저 돌려 주세요"

    # 찾는 곳: train 상담의 조각만
    train_docs = np.where(consults.split.to_numpy() == "train")[0]
    keep = np.isin(chunks.doc.to_numpy(), train_docs)
    t_chunks, t_emb = chunks[keep].reset_index(drop=True), emb[keep]
    t_doc = t_chunks.doc.to_numpy()

    pool = consults[(consults.split == "val") & (consults.kind == "qa")]
    ev = pool.sample(N_EVAL, random_state=SEED).reset_index()          # index = consults의 행 번호
    queries = [f"{t}\n{q}" if t else q for t, q in zip(ev.title, ev.question)]

    bm = BM25(t_chunks.text.tolist())
    r_bm = doc_ranking(bm.scores(queries), t_doc, len(consults))
    qv = Embedder("bgem3").encode(queries, "q", batch_size=8, max_len=512)
    r_emb = doc_ranking(qv @ t_emb.T, t_doc, len(consults))
    ranked = rrf(r_bm, r_emb)[:, :TOP]
    assert np.isin(ranked, train_docs).all()

    rows, gold = [], []
    for i, r in ev.iterrows():
        ctx = []
        for k, d in enumerate(ranked[i], 1):
            c = consults.iloc[int(d)]
            ctx.append({"no": k, "source_id": c.source_id, "source": c.source, "title": c.title,
                        "question": c.question[:Q_CHARS], "answer": c.answer[:A_CHARS]})
        eid = f"d{i + 1:02d}"
        rows.append({"eval_id": eid, "source": r.source, "title": r.title, "question": r.question,
                     "context": json.dumps(ctx, ensure_ascii=False)})
        gold.append({"eval_id": eid, "source_id": r.source_id, "org": r.org, "source": r.source,
                     "answer": r.answer, "ctx_ids": [c["source_id"] for c in ctx],
                     "ctx_sources": [c["source"] for c in ctx]})

    inp, gold = pd.DataFrame(rows), pd.DataFrame(gold)
    inp.to_parquet(DATA / "draft_input.parquet", index=False)
    gold.to_parquet(DATA / "draft_gold.parquet", index=False)
    summary = {
        "n_eval": N_EVAL, "seed": SEED, "pool": "val 서면 민원(kind=qa)", "pool_size": int(len(pool)),
        "retrieval": "hybrid (BM25 + bge-m3, RRF), train 상담만", "top": TOP,
        "context_chars": {"question": Q_CHARS, "answer": A_CHARS},
        "eval_by_org": {k: int(v) for k, v in gold.org.value_counts().items()},
        "top1_same_source": round(float(np.mean([s[0] == g for s, g in zip(gold.ctx_sources, gold.source)])), 3),
        "any_same_source": round(float(np.mean([g in s for s, g in zip(gold.ctx_sources, gold.source)])), 3),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "draft_prepare_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
