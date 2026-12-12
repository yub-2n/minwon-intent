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
# 초안 서버 주소. 정해 두면 초안을 그 서버에 부탁한다(Docker 데모). 비우면 맥에서 .venv-mlx로 직접 만든다.
DRAFT_URL = os.environ.get("DRAFT_URL", "").rstrip("/")
TOP = 3
Q_CHARS, A_CHARS = 400, 900     # 평가 때와 같음 (src/rag_draft_prepare.py)


BM25_CACHE = DATA / "index" / "bm25_demo"


def load_bm25(texts: list[str]):
    """저장해 둔 BM25 색인이 있고 조각 내용이 같으면 읽고, 아니면 만들어서 저장한다."""
    import hashlib

    import scipy.sparse as sp
    from rag_search import BM25, BM25_B, BM25_K1, KEEP_TAGS
    key = hashlib.md5(json.dumps([texts, BM25_K1, BM25_B, KEEP_TAGS], ensure_ascii=False).encode("utf-8")).hexdigest()
    meta_p, w_p = BM25_CACHE / "meta.json", BM25_CACHE / "w.npz"
    if meta_p.exists() and w_p.exists():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        if meta.get("key") == key:
            from kiwipiepy import Kiwi
            bm = BM25.__new__(BM25)                       # 형태소 분석은 건너뛰고 저장한 값을 채운다
            bm.kiwi, bm.vocab, bm.w = Kiwi(), meta["vocab"], sp.load_npz(w_p)
            return bm
    bm = BM25(texts)
    try:                                                  # Docker처럼 읽기 전용으로 연결된 경우엔 저장 못 해도 괜찮다
        BM25_CACHE.mkdir(parents=True, exist_ok=True)
        sp.save_npz(w_p, bm.w)
        meta_p.write_text(json.dumps({"key": key, "chunks": len(texts), "vocab": bm.vocab}, ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass
    return bm


class Retriever:
    """서버가 켜질 때 뒤에서 미리 불러 둔다. 오래 걸리는 두 가지를 동시에 한다.
    - BM25 색인: 조각 23,207개를 kiwi로 형태소 분석(맥 약 26초). 한 번 만들면 data/rag/index/bm25_demo/에
      저장해 두고 다음부터는 1초 안에 읽는다(조각 내용이 바뀌면 지문이 달라져 다시 만든다).
    - bge-m3 불러오기: 2.2GB 모델(맥 약 13초). Docker에서는 처음 한 번 Hugging Face에서 받는다.
    """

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
            box = {}
            th = threading.Thread(target=lambda: box.setdefault("emb", Embedder("bgem3")), daemon=True)
            th.start()                                    # bge-m3 불러오기와 BM25 준비를 동시에
            self.bm25 = load_bm25(chunks.text[keep].tolist())
            th.join()
            if "emb" not in box:
                raise RuntimeError("bge-m3를 불러오지 못했습니다")
            self.embedder = box["emb"]
            self.n_docs = int((consults.kind == "qa").sum())
            self.load_s = round(time.time() - t0, 1)
            self.state = "ready"
        except Exception as e:  # noqa: BLE001  화면에 이유를 보여주려고
            self.state, self.error = "error", f"{type(e).__name__}: {e}"

    def info(self) -> dict:
        return {"state": self.state, "error": self.error, "load_s": self.load_s,
                "docs": getattr(self, "n_docs", None), **draft_status()}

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


def draft_status() -> dict:
    """초안을 지금 쓸 수 있는지. 서버 방식이면 서버가 살아 있는지 물어본다."""
    if DRAFT_URL:
        import urllib.request
        try:
            with urllib.request.urlopen(DRAFT_URL + "/health", timeout=1.5) as r:
                ok = json.load(r).get("ok", False)
        except (OSError, ValueError):
            ok = False
        return {"draft_ready": bool(ok), "draft_via": "server",
                "draft_hint": "" if ok else "맥에서 초안 서버를 켜 주세요: .venv-mlx/bin/python app/draft_mlx.py --serve"}
    ok = MLX_PY.exists()
    return {"draft_ready": ok, "draft_via": "local",
            "draft_hint": "" if ok else "초안은 애플 실리콘 맥에서 MLX로 돌립니다(app/README.md)"}


def _stream_from_server(payload: dict):
    import urllib.request
    req = urllib.request.Request(DRAFT_URL + "/draft", data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        resp = urllib.request.urlopen(req, timeout=300)
    except OSError:
        yield "[초안 서버에 연결하지 못했습니다. 맥에서 .venv-mlx/bin/python app/draft_mlx.py --serve 를 켜 주세요]"
        return
    dec = codecs.getincrementaldecoder("utf-8")()
    with resp:
        while True:
            b = resp.read1(256)
            if not b:
                break
            s = dec.decode(b)
            if s:
                yield s
    tail = dec.decode(b"", final=True)
    if tail:
        yield tail


def stream_draft(text: str, source: str, context: list[dict], mode: str = "rag"):
    """초안 글자를 만들어지는 대로 내보낸다(제너레이터). 서버 방식이거나, 맥에서 별도 프로세스로 만든다."""
    payload = {"mode": mode, "source": source or "미상", "title": "", "question": text,
               "context": [{k: c[k] for k in ("no", "source", "title", "question", "answer")} for c in context]}
    if DRAFT_URL:
        yield from _stream_from_server(payload)
        return
    if not MLX_PY.exists():
        yield "[초안 기능이 꺼져 있습니다: .venv-mlx(파이썬 3.11 + mlx-lm)가 없습니다. app/README.md를 보세요]"
        return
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
