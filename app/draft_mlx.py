"""답변 초안 만들기 (맥 전용, MLX). 파이썬 3.11 .venv-mlx로 실행한다.

두 가지로 쓴다.
1) 한 건만 (app/rag.py가 맥에서 직접 띄움): 표준 입력으로 JSON을 받아 초안을 표준 출력으로 흘려 보낸다.
     .venv-mlx/bin/python app/draft_mlx.py < 요청.json
2) 초안 서버 (Docker 데모가 쓰는 방식): 모델을 한 번만 불러 두고 HTTP로 요청을 받는다.
     .venv-mlx/bin/python app/draft_mlx.py --serve            # http://127.0.0.1:8081
   Docker 상자 안에서는 애플 GPU를 못 써서 MLX가 안 돈다. 그래서 초안만 맥에서 돌리고,
   상자 안 데모는 DRAFT_URL 환경변수로 이 서버에 초안을 부탁한다(docker-compose.yml).

요청(JSON): {"mode": "rag"|"norag", "source", "title", "question", "context": [{no, source, title, question, answer}]}
지시문·생성 설정은 평가 때(src/rag_draft_local.py)를 그대로 가져다 쓴다.
"""
import argparse
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_draft_local import MAX_NEW_TOKENS, MODEL_ID, REPETITION_PENALTY, SYSTEM, user_text  # noqa: E402

MAX_BODY = 200_000     # 요청 크기 상한 (민원 1,000자 + 참고 상담 3건이면 수 KB)


def load_model():
    from mlx_lm import load
    return load(MODEL_ID)


def generate(model, tok, req: dict):
    """초안 글자 조각을 만들어지는 대로 내보낸다."""
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler
    mode = req.get("mode", "rag")
    if mode not in SYSTEM:
        raise ValueError("mode는 rag 또는 norag")
    r = SimpleNamespace(source=req.get("source") or "미상", title=req.get("title", ""), question=req["question"],
                        context=json.dumps(req.get("context", []) if mode == "rag" else [], ensure_ascii=False))
    msgs = [{"role": "system", "content": SYSTEM[mode]}, {"role": "user", "content": user_text(r, mode)}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    for resp in stream_generate(model, tok, prompt, max_tokens=MAX_NEW_TOKENS, sampler=make_sampler(temp=0.0),
                                logits_processors=make_logits_processors(repetition_penalty=REPETITION_PENALTY)):
        yield resp.text


def run_once() -> None:
    req = json.loads(sys.stdin.read())
    model, tok = load_model()
    for piece in generate(model, tok, req):
        sys.stdout.write(piece)
        sys.stdout.flush()


def serve(host: str, port: int) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    model, tok = load_model()
    gpu = threading.Lock()          # 한 번에 한 건씩 (동시에 돌리면 메모리만 더 쓰고 빠르지 않다)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._json(200, {"ok": True, "model": MODEL_ID, "busy": gpu.locked()})
            else:
                self._json(404, {"detail": "없는 주소"})

        def do_POST(self):
            if self.path != "/draft":
                return self._json(404, {"detail": "없는 주소"})
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MAX_BODY:
                return self._json(413, {"detail": "요청이 비었거나 너무 큽니다"})
            try:
                req = json.loads(self.rfile.read(n))
                if not str(req.get("question", "")).strip():
                    raise ValueError("question이 비었습니다")
            except (ValueError, KeyError) as e:
                return self._json(422, {"detail": str(e)})
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                with gpu:
                    for piece in generate(model, tok, req):
                        b = piece.encode("utf-8")
                        if b:
                            self.wfile.write(f"{len(b):x}\r\n".encode() + b + b"\r\n")
                            self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass                # 화면을 닫거나 '멈추기'를 누르면 연결이 끊긴다

        def log_message(self, fmt, *args):   # 민원 내용은 남기지 않고 주소·상태만
            sys.stderr.write(f"[draft] {self.command} {self.path} {args[1] if len(args) > 1 else ''}\n")

    print(f"초안 서버 준비됨: http://{host}:{port}  (모델 {MODEL_ID})", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", action="store_true", help="모델을 한 번 불러 두고 HTTP 서버로 띄우기")
    ap.add_argument("--host", default="127.0.0.1", help="기본은 내 맥 안에서만 열림")
    ap.add_argument("--port", type=int, default=8081)
    a = ap.parse_args()
    serve(a.host, a.port) if a.serve else run_once()
