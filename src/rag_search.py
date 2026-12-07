"""2단계(RAG) 검색: 비슷한 과거 상담 찾기 + Hit@k 채점.

검색 방법 4가지를 같은 조건에서 비교한다.
- bm25      : 단어 검색. kiwi 형태소(명사·동사·형용사 어간 등)로 쪼개서 BM25(k1=1.5, b=0.75, 흔히 쓰는 값).
- e5small   : 임베딩 검색. intfloat/multilingual-e5-small (약 1.2억 파라미터).
- bgem3     : 임베딩 검색. BAAI/bge-m3 (약 5.7억 파라미터, 다국어).
- hybrid    : bm25와 bgem3의 순위를 RRF(1/(60+순위)의 합, 흔히 쓰는 값)로 섞음.

상담 본문은 길어서(중앙값 990자) 500자씩 자르고(앞 조각과 100자 겹침) 조각마다 제목을 붙인다.
상담 점수 = 그 상담 조각들 중 가장 높은 점수.

채점(Hit@k): 질의응답 라벨의 질문으로 검색해서, 그 질문이 나온 원래 상담이 상위 k개 안에 드는지 본다.
검색 대상은 train+val 상담 9,132건 전부(정답 1건 + 나머지는 방해물).
- 개발(dev): train 질문 중 무작위 2,000개(seed 42). 방법을 고르는 데 쓴다.
- 평가(test): val 질문 3,066개 전부. 고른 뒤 한 번만 본다.
설정(조각 길이, BM25·RRF 값)은 미리 정했고 점수를 보고 바꾸지 않는다.

실행: .venv/bin/python src/rag_search.py            (임베딩은 data/rag/index/에 저장해 두고 다시 쓴다)
결과: outputs/08_rag/retrieval_metrics.json, retrieval_by_type.csv
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "rag"
INDEX = DATA / "index"
OUT = ROOT / "outputs" / "08_rag"

CHUNK, OVERLAP = 500, 100
BM25_K1, BM25_B = 1.5, 0.75
RRF_K = 60
KS = (1, 3, 5, 10)
DEV_N, SEED = 2000, 42

MODELS = {
    "e5small": {"name": "intfloat/multilingual-e5-small", "pool": "mean", "q": "query: ", "p": "passage: "},
    "bgem3": {"name": "BAAI/bge-m3", "pool": "cls", "q": "", "p": ""},
}
KEEP_TAGS = ("NN", "NR", "NP", "VV", "VA", "XR", "SL", "SH", "SN", "MAG")


# ---------- 조각 나누기 ----------
def make_chunks(consults: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for i, r in enumerate(consults.itertuples(index=False)):
        body = f"{r.question}\n{r.answer}" if r.kind == "qa" else r.content
        head = f"{r.title}\n" if r.title else ""
        start = 0
        while True:
            rows.append({"doc": i, "text": head + body[start:start + CHUNK]})
            if start + CHUNK >= len(body):
                break
            start += CHUNK - OVERLAP
    return pd.DataFrame(rows)


# ---------- BM25 ----------
class BM25:
    def __init__(self, texts: list[str]):
        from kiwipiepy import Kiwi
        self.kiwi = Kiwi()
        docs = [self.tokens(t) for t in self._tok_all(texts)]
        self.vocab: dict[str, int] = {}
        ind, ptr, data = [], [0], []
        for d in docs:
            counts: dict[int, int] = {}
            for w in d:
                j = self.vocab.setdefault(w, len(self.vocab))
                counts[j] = counts.get(j, 0) + 1
            ind += counts.keys()
            data += counts.values()
            ptr.append(len(ind))
        tf = sp.csr_matrix((np.array(data, dtype=np.float32), ind, ptr), shape=(len(docs), len(self.vocab)))
        dl = np.asarray(tf.sum(1)).ravel()
        df = np.bincount(tf.indices, minlength=len(self.vocab))
        self.idf = np.log(1 + (len(docs) - df + 0.5) / (df + 0.5)).astype(np.float32)
        tf = tf.tocoo()
        norm = BM25_K1 * (1 - BM25_B + BM25_B * dl / dl.mean())
        w = tf.data * (BM25_K1 + 1) / (tf.data + norm[tf.row])
        self.w = sp.csr_matrix((w * self.idf[tf.col], (tf.row, tf.col)), shape=tf.shape).T.tocsr()  # 단어 × 조각

    def _tok_all(self, texts):
        return self.kiwi.tokenize(texts)

    @staticmethod
    def tokens(toks) -> list[str]:
        return [t.form for t in toks if t.tag.startswith(KEEP_TAGS)]

    def scores(self, queries: list[str]) -> np.ndarray:
        rows, cols = [], []
        for i, toks in enumerate(self._tok_all(queries)):
            for w in set(self.tokens(toks)):
                if w in self.vocab:
                    rows.append(i)
                    cols.append(self.vocab[w])
        q = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(len(queries), len(self.vocab)))
        return (q @ self.w).toarray()


# ---------- 임베딩 ----------
class Embedder:
    def __init__(self, key: str):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.cfg = torch, MODELS[key]
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(self.cfg["name"])
        self.model = AutoModel.from_pretrained(self.cfg["name"]).to(self.device).eval()

    def encode(self, texts: list[str], kind: str, batch_size: int = 16, max_len: int = 512, log_every: int = 0) -> np.ndarray:
        torch = self.torch
        prefix = self.cfg["q"] if kind == "q" else self.cfg["p"]
        order = np.argsort([-len(t) for t in texts])        # 길이가 비슷한 것끼리 묶어 빠르게
        out = np.zeros((len(texts), self.model.config.hidden_size), dtype=np.float32)
        t0 = time.time()
        with torch.inference_mode():
            for b in range(0, len(texts), batch_size):
                idx = order[b:b + batch_size]
                enc = self.tok([prefix + texts[i] for i in idx], truncation=True, max_length=max_len,
                               padding=True, return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state
                if self.cfg["pool"] == "cls":
                    v = h[:, 0]
                else:
                    m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
                    v = (h * m).sum(1) / m.sum(1)
                v = torch.nn.functional.normalize(v.float(), dim=-1)
                out[idx] = v.cpu().numpy()
                if log_every and (b // batch_size) % log_every == 0:
                    print(f"  {b + len(idx)}/{len(texts)} ({time.time() - t0:.0f}s)", flush=True)
        return out


def chunk_embeddings(key: str, chunks: pd.DataFrame) -> np.ndarray:
    path = INDEX / key / "chunks.npy"
    if path.exists():
        emb = np.load(path)
        if len(emb) == len(chunks):
            return emb
    print(f"[{key}] 조각 {len(chunks)}개 임베딩 중", flush=True)
    t0 = time.time()
    emb = Embedder(key).encode(chunks.text.tolist(), "p", log_every=200)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, emb)
    (path.parent / "info.json").write_text(json.dumps({"model": MODELS[key]["name"], "chunks": len(chunks),
                                                       "seconds": round(time.time() - t0)}, ensure_ascii=False))
    return emb


# ---------- 순위·채점 ----------
def doc_ranking(chunk_scores: np.ndarray, chunk_doc: np.ndarray, n_docs: int, top: int = 10) -> np.ndarray:
    """조각 점수 → 상담 점수(최댓값) → 상위 top개 상담 번호."""
    out = np.zeros((len(chunk_scores), top), dtype=np.int64)
    for i, s in enumerate(chunk_scores):
        d = np.full(n_docs, -np.inf, dtype=np.float32)
        np.maximum.at(d, chunk_doc, s)
        best = np.argpartition(-d, top)[:top]
        out[i] = best[np.argsort(-d[best])]
    return out


def rrf(*rankings: np.ndarray, top: int = 10) -> np.ndarray:
    out = np.zeros((len(rankings[0]), top), dtype=np.int64)
    for i in range(len(out)):
        score: dict[int, float] = {}
        for rk in rankings:
            for r, d in enumerate(rk[i]):
                score[int(d)] = score.get(int(d), 0.0) + 1.0 / (RRF_K + r + 1)
        out[i] = sorted(score, key=lambda d: -score[d])[:top]
    return out


def hit_metrics(ranking: np.ndarray, gold: np.ndarray) -> dict:
    pos = np.array([np.where(r == g)[0][0] + 1 if g in r else 0 for r, g in zip(ranking, gold)])
    m = {f"hit@{k}": round(float(((pos > 0) & (pos <= k)).mean()), 4) for k in KS}
    m["mrr@10"] = round(float(np.where(pos > 0, 1.0 / np.maximum(pos, 1), 0).mean()), 4)
    m["n"] = int(len(gold))
    return m


def main() -> None:
    consults = pd.read_parquet(DATA / "consults.parquet")
    qa = pd.read_parquet(DATA / "qa.parquet")
    doc_of = {(s, i): n for n, (s, i) in enumerate(zip(consults.split, consults.source_id))}
    qa["gold"] = [doc_of[(s, i)] for s, i in zip(qa.split, qa.source_id)]
    dev = qa[qa.split == "train"].sample(DEV_N, random_state=SEED)
    test = qa[qa.split == "val"]
    sets = {"dev": dev, "test": test}

    chunks = make_chunks(consults)
    chunk_doc = chunks.doc.to_numpy()
    print(f"상담 {len(consults)}건 → 조각 {len(chunks)}개", flush=True)

    rankings: dict[str, dict[str, np.ndarray]] = {s: {} for s in sets}
    timing = {}

    t0 = time.time()
    bm = BM25(chunks.text.tolist())
    timing["bm25_index_s"] = round(time.time() - t0, 1)
    for s, df in sets.items():
        rankings[s]["bm25"] = doc_ranking(bm.scores(df.question.tolist()), chunk_doc, len(consults))
    print("bm25 끝", flush=True)

    for key in MODELS:
        emb = chunk_embeddings(key, chunks)
        enc = Embedder(key)
        for s, df in sets.items():
            t0 = time.time()
            q = enc.encode(df.question.tolist(), "q", batch_size=64, max_len=128)
            timing[f"{key}_{s}_query_s"] = round(time.time() - t0, 1)
            rankings[s][key] = doc_ranking(q @ emb.T, chunk_doc, len(consults))
        print(f"{key} 끝", flush=True)

    for s in sets:
        rankings[s]["hybrid"] = rrf(rankings[s]["bm25"], rankings[s]["bgem3"])

    metrics = {s: {m: hit_metrics(rk, sets[s].gold.to_numpy()) for m, rk in rankings[s].items()} for s in sets}
    best = max(metrics["dev"], key=lambda m: (metrics["dev"][m]["hit@5"], metrics["dev"][m]["mrr@10"]))

    rows = []
    for m, rk in rankings["test"].items():
        for col in ("task_category", "org"):
            for v, idx in test.groupby(col).indices.items():
                rows.append({"method": m, "group": col, "value": v,
                             **hit_metrics(rk[idx], test.gold.to_numpy()[idx])})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "retrieval_by_type.csv", index=False, encoding="utf-8-sig")
    result = {
        "setup": {"corpus_consults": len(consults), "chunks": len(chunks), "chunk_chars": CHUNK, "overlap": OVERLAP,
                  "bm25": {"k1": BM25_K1, "b": BM25_B, "tokenizer": "kiwi", "tags": list(KEEP_TAGS)},
                  "rrf_k": RRF_K, "models": {k: v["name"] for k, v in MODELS.items()},
                  "dev": f"train 질의응답 {DEV_N}개 (seed {SEED})", "test": f"val 질의응답 {len(test)}개 전부"},
        "chosen_on_dev": best,
        "dev": metrics["dev"],
        "test": metrics["test"],
        "timing": timing,
    }
    (OUT / "retrieval_metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("chosen_on_dev", "dev", "test", "timing")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
