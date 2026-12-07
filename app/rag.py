"""데모용 RAG: 비슷한 과거 상담 찾기 + 답변 초안 만들기.

- 찾기: src/rag_search.py와 같은 하이브리드(BM25 + bge-m3, RRF). 조각 임베딩은 data/rag/index/bgem3/chunks.npy를 그대로 쓴다.
  찾는 곳은 답변이 있는 서면 상담(kind=qa) 전부(train+val, 8,182건). 평가 때(train만)와 달리 데모는 가진 상담을 다 쓴다.
- 참고 상담은 평가 때처럼 질문 400자, 답변 900자까지만 LLM에 넣는다.
- 초안: 맥에서 MLX로 Qwen2.5-7B-Instruct 4비트를 돌리는 별도 프로세스(app/draft_mlx.py, 파이썬 3.11 .venv-mlx).
  지시문은 평가 때(src/rag_draft_local.py)와 똑같다. 글자가 만들어지는 대로 화면에 흘려 보낸다.

데이터(data/rag/)와 인덱스는 AI Hub 데이터라 저장소에 없다. 없으면 이 기능만 꺼지고 분류 데모는 그대로 돈다.
"""
from __future__ import annotations

import codecs
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data" / "rag"
MLX_PY = ROOT / ".venv-mlx" / "bin" / "python"
WORKER = Path(__file__).resolve().parent / "draft_mlx.py"
TOP = 3
Q_CHARS, A_CHARS = 400, 900     # 평가 때와 같음 (src/rag_draft_prepare.py)


class Retriever:
    """처음 한 번 불러오는 데 약 1분(BM25 색인 + bge-m3). 서버가 켜질 때 뒤에서 미리 불러 둔다."""

    def __init__(self):
        self.state = "idle"          # idle → loading → ready / error
        self.error = ""
        self.load_s = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        return (DATA / "consults.parquet").exists() and (DATA / "index" / "bgem3" / "chunks.npy").exists()

    def start(self) -> None:
        if self.state == "idle" and self.available():
            self.state = "loading"
            threading.Thread(target=self._load, daemon=True).start()

    def _load(self) -> None:
        try:
            import pandas as pd
            from rag_search import BM25, Embedder, make_chunks
            t0 = time.time()
            consults = pd.read_parquet(DATA / "consults.parquet")
            chunks = make_chunks(consults)
            emb = np.load(DATA / "index" / "bgem3" / "chunks.npy")
            assert len(emb) == len(chunks), "조각 수가 임베딩과 다릅니다. src/rag_search.py를 다시 돌려 주세요"
            keep = (consults.kind.to_numpy() == "qa")[chunks.doc.to_numpy()]
            self.consults = consults
            self.chunk_doc = chunks.doc.to_numpy()[keep]
            self.emb = emb[keep]
            self.bm25 = BM25(chunks.text[keep].tolist())
            self.embedder = Embedder("bgem3")
            self.n_docs = int((consults.kind == "qa").sum())
            self.load_s = round(time.time() - t0, 1)
            self.state = "ready"
        except Exception as e:  # noqa: BLE001  화면에 이유를 보여주려고
            self.state, self.error = "error", f"{type(e).__name__}: {e}"

    def info(self) -> dict:
        return {"state": self.state, "error": self.error, "load_s": self.load_s,
                "docs": getattr(self, "n_docs", None), "draft_ready": MLX_PY.exists()}

    def search(self, text: str, k: int = TOP) -> list[dict]:
        from rag_search import doc_ranking, rrf
        with self._lock:               # MPS를 여러 요청이 동시에 쓰지 않게
            r_bm = doc_ranking(self.bm25.scores([text]), self.chunk_doc, len(self.consults))
            qv = self.embedder.encode([text], "q", batch_size=1, max_len=512)
            r_emb = doc_ranking(qv @ self.emb.T, self.chunk_doc, len(self.consults))
        ranked = rrf(r_bm, r_emb)[0][:k]
        out = []
        for no, d in enumerate(ranked, 1):
            c = self.consults.iloc[int(d)]
            out.append({"no": no, "source": c.source, "org": c.org, "title": c.title or "",
                        "category": c.category or "", "date": c.date or "",
                        "question": c.question[:Q_CHARS], "answer": c.answer[:A_CHARS],
                        "question_cut": len(c.question) > Q_CHARS, "answer_cut": len(c.answer) > A_CHARS})
        return out


def stream_draft(text: str, source: str, context: list[dict], mode: str = "rag"):
    """초안 글자를 만들어지는 대로 내보낸다(제너레이터). 별도 프로세스라 서버 메모리와 분리된다."""
    if not MLX_PY.exists():
        yield "[초안 기능이 꺼져 있어요: .venv-mlx(파이썬 3.11 + mlx-lm)가 없습니다. app/README.md를 보세요]"
        return
    payload = {"mode": mode, "source": source or "미상", "title": "", "question": text,
               "context": [{k: c[k] for k in ("no", "source", "title", "question", "answer")} for c in context]}
    # 서버 파이썬(.venv)이 인텔(x86_64, Rosetta)이라 그냥 띄우면 자식도 인텔로 떠서 MLX가 안 된다 → arm64로 띄운다
    p = subprocess.Popen(["arch", "-arm64", str(MLX_PY), str(WORKER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, cwd=ROOT, env={**os.environ, "TOKENIZERS_PARALLELISM": "false", "PYTHONIOENCODING": "utf-8"})
    try:
        p.stdin.write(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
        p.stdin.close()
        dec = codecs.getincrementaldecoder("utf-8")()
        while True:
            b = p.stdout.read1(256) if hasattr(p.stdout, "read1") else p.stdout.read(1)
            if not b:
                break
            s = dec.decode(b)
            if s:
                yield s
        tail = dec.decode(b"", final=True)
        if tail:
            yield tail
        p.wait(timeout=10)
    finally:
        if p.poll() is None:       # 화면을 닫아 연결이 끊기면 생성도 멈춘다
            p.kill()
