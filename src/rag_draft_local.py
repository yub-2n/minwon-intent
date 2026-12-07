"""2단계(RAG) 답변 초안을 맥(애플 실리콘)에서 만든다. notebooks/03_rag_draft.ipynb의 맥 버전.

Colab 무료 GPU를 못 받을 때(2026-12-07 "GPU가 있는 백엔드를 사용할 수 없습니다") 쓰려고 만들었다.
지시문·생성 설정(sampling 없음, repetition_penalty 1.05, 최대 600토큰)은 노트북과 똑같다.

- 모델: mlx-community/Qwen2.5-7B-Instruct-4bit (같은 Qwen2.5-7B-Instruct를 MLX 방식으로 4비트로 줄인 것).
  Colab의 bitsandbytes nf4 4비트와 줄이는 방식이 달라서 글자 하나까지 같은 결과는 아니다.
- 데이터는 맥 밖으로 나가지 않는다(모델 파일만 Hugging Face에서 받음, 약 4.3GB).
- 한 건마다 저장해서, 멈췄다가 다시 돌리면 이어서 한다.

환경: 파이썬 3.11 가상환경 .venv-mlx (mlx-lm, pandas, pyarrow). 기존 .venv(3.9)에는 mlx-lm이 안 깔린다.
실행: .venv-mlx/bin/python src/rag_draft_local.py [--limit 2]
결과: data/rag/drafts_norag.parquet, drafts_rag.parquet (노트북과 같은 열), outputs/08_rag/draft_run_local.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "rag"
OUT = ROOT / "outputs" / "08_rag"

MODEL_ID = "mlx-community/Qwen2.5-7B-Instruct-4bit"
MODES = ["norag", "rag"]
MAX_NEW_TOKENS = 600
REPETITION_PENALTY = 1.05

# ---- 지시문: notebooks/03_rag_draft.ipynb와 똑같이 ----
COMMON_RULES = (
    "규칙:\n"
    "1) 공손한 공문 말투로 5~10문장 쓴다. 인사말·서명은 빼고 본문만 쓴다.\n"
    "2) 확실하지 않은 법 조항 번호, 금액, 날짜, 전화번호, 부서 이름은 지어내지 않는다.\n"
    "3) 근거가 부족하면 '담당 부서 확인 필요'라고 쓰고, 무엇을 확인해야 하는지 적는다.\n"
)
SYSTEM = {
    "norag": "너는 공공기관 민원 담당 공무원을 돕는 답변 초안 도우미다. 민원을 읽고 담당자가 다듬어 보낼 답변 초안을 쓴다.\n" + COMMON_RULES,
    "rag": (
        "너는 공공기관 민원 담당 공무원을 돕는 답변 초안 도우미다. 민원을 읽고 담당자가 다듬어 보낼 답변 초안을 쓴다.\n"
        "[참고 상담]은 공공기관이 예전에 실제로 답한 비슷한 민원이다.\n" + COMMON_RULES +
        "4) 참고 상담에 근거가 있는 문장 끝에는 근거 상담 번호를 [1]처럼 붙인다.\n"
        "5) 참고 상담이 이 민원과 관련이 없으면 쓰지 않는다. 기관이 달라도 내용이 같으면 참고해도 된다.\n"
    ),
}


def user_text(r, mode: str) -> str:
    q = f"[민원] 기관: {r.source}\n" + (f"제목: {r.title}\n" if r.title else "") + f"내용: {r.question}"
    if mode == "norag":
        return q
    refs = []
    for c in json.loads(r.context):
        head = f"[{c['no']}] 기관: {c['source']}" + (f" / 제목: {c['title']}" if c["title"] else "")
        refs.append(f"{head}\n질문: {c['question']}\n답변: {c['answer']}")
    return "[참고 상담]\n" + "\n\n".join(refs) + "\n\n" + q


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="시험용: 앞에서 몇 건만 (결과는 scratch 파일에 저장)")
    args = ap.parse_args()

    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    data = pd.read_parquet(DATA / "draft_input.parquet")
    assert len(data) == 50
    if args.limit:
        data = data.head(args.limit)
    t0 = time.time()
    model, tok = load(MODEL_ID)
    load_s = round(time.time() - t0, 1)
    print(f"모델 불러오기 {load_s}초", flush=True)
    sampler = make_sampler(temp=0.0)
    procs = make_logits_processors(repetition_penalty=REPETITION_PENALTY)

    log = {"backend": "mlx", "model": MODEL_ID, "max_new_tokens": MAX_NEW_TOKENS,
           "repetition_penalty": REPETITION_PENALTY, "sampling": "greedy (temp 0)",
           "machine": platform.machine(), "load_s": load_s}
    for mode in MODES:
        path = DATA / (f"drafts_{mode}.parquet" if not args.limit else f"_test_drafts_{mode}.parquet")
        done = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=["eval_id", "draft", "new_tokens", "sec"])
        todo = data[~data["eval_id"].isin(done["eval_id"])]
        print(f"[{mode}] 이미 {len(done)}개, 남은 {len(todo)}개", flush=True)
        rows = done.to_dict("records")
        prompt_tokens = []
        for r in todo.itertuples():
            msgs = [{"role": "system", "content": SYSTEM[mode]}, {"role": "user", "content": user_text(r, mode)}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            t1 = time.time()
            text, n_tok, last = "", 0, None
            for resp in stream_generate(model, tok, prompt, max_tokens=MAX_NEW_TOKENS, sampler=sampler, logits_processors=procs):
                text += resp.text
                last = resp
            n_tok = last.generation_tokens if last else 0
            prompt_tokens.append(last.prompt_tokens if last else 0)
            sec = round(time.time() - t1, 2)
            rows.append({"eval_id": r.eval_id, "draft": text.strip(), "new_tokens": int(n_tok), "sec": sec})
            pd.DataFrame(rows).to_parquet(path, index=False)
            print(f"  {len(rows)}/{len(data)} | {sec:.0f}초 | {n_tok}토큰", flush=True)
        res = pd.DataFrame(rows)
        log[mode] = {"n": len(res), "sec_mean": round(float(res.sec.mean()), 2),
                     "truncated": int((res.new_tokens >= MAX_NEW_TOKENS).sum()),
                     "prompt_tokens_median_this_run": int(pd.Series(prompt_tokens).median()) if prompt_tokens else None}
        print(f"[{mode}] 끝 | 한 건 평균 {log[mode]['sec_mean']}초 | 600토큰에서 잘린 것 {log[mode]['truncated']}개", flush=True)
    if not args.limit:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "draft_run_local.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
