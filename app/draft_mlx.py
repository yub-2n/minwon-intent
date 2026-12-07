"""답변 초안 한 건을 만들어 표준 출력으로 흘려 보낸다. app/rag.py가 .venv-mlx 파이썬으로 실행한다.

입력(표준 입력, JSON): {"mode": "rag"|"norag", "source", "title", "question", "context": [{no, source, title, question, answer}]}
지시문·생성 설정은 평가 때(src/rag_draft_local.py)를 그대로 가져다 쓴다.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rag_draft_local import MAX_NEW_TOKENS, MODEL_ID, REPETITION_PENALTY, SYSTEM, user_text  # noqa: E402


def main() -> None:
    req = json.loads(sys.stdin.read())
    mode = req.get("mode", "rag")
    r = SimpleNamespace(source=req["source"], title=req.get("title", ""), question=req["question"],
                        context=json.dumps(req.get("context", []), ensure_ascii=False))

    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    model, tok = load(MODEL_ID)
    msgs = [{"role": "system", "content": SYSTEM[mode]}, {"role": "user", "content": user_text(r, mode)}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    out = sys.stdout
    for resp in stream_generate(model, tok, prompt, max_tokens=MAX_NEW_TOKENS, sampler=make_sampler(temp=0.0),
                                logits_processors=make_logits_processors(repetition_penalty=REPETITION_PENALTY)):
        out.write(resp.text)
        out.flush()


if __name__ == "__main__":
    main()
