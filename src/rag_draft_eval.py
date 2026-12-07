"""2단계(RAG) 답변 초안 채점: 참고 없이(norag) vs 과거 상담 보고(rag).

자동 채점 (50건 × 두 방식)
- 의미 유사도: 초안과 실제 공무원 답변을 bge-m3로 바꿔 코사인 유사도(1에 가까울수록 비슷한 내용).
- 핵심 단어 겹침: kiwi 형태소(명사·동사·형용사 어간 등) 기준 F1. 실제 답변의 단어를 얼마나 썼는지.
- 근거 번호: [1]~[3]을 붙인 초안 수(rag만 의미 있음), 범위를 벗어난 번호([4] 등) 수.
- '확인 필요'라고 쓴 초안 수.
- 구체 정보(법 조항 '제N조', 전화번호, 날짜, 숫자+단위): 초안에 나온 것 중
  민원·참고 상담(rag)에 없는 것 = "근거 없는 구체 정보"(지어냈을 위험). 그중 실제 답변에는 있는 것도 따로 센다.
- 두 방식 차이: 같은 민원끼리 rag − norag, 부트스트랩 95% 구간(2,000번, seed 42).

사람 채점
- data/rag/review_draft_50.csv : 민원·실제 답변·초안 A/B (어느 쪽이 rag인지 숨김, 줄마다 무작위). 이미 있으면 덮어쓰지 않는다.
- data/rag/review_draft_key.csv : A/B가 어느 방식인지 (채점 끝나고 맞춰 봄).
- 판정 칸을 채운 뒤 다시 실행하면 사람 채점 결과도 요약한다.
  판정 값: 정확성 = 맞음/일부/틀림, 지어냄 = 있음/없음, 더나은것 = A/B/비슷

결과: outputs/08_rag/draft_metrics.json, draft_per_item.csv (숫자만, 문장 없음)
실행: .venv/bin/python src/rag_draft_eval.py [--drafts-dir data/rag]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rag_search import DATA, KEEP_TAGS, OUT, Embedder  # noqa: E402

MODES = ("norag", "rag")
SEED, N_BOOT = 42, 2000
SPECIFIC = re.compile(
    r"제\s?\d+\s?조(?:\s?의\s?\d+)?"                      # 법 조항
    r"|\d{2,4}\s?-\s?\d{3,4}\s?-\s?\d{4}"                 # 전화번호
    r"|\d{4}\s?[.\-년]\s?\d{1,2}(?:\s?[.\-월]\s?\d{1,2})?"  # 날짜
    r"|\d[\d,.]*\s?(?:만\s?원|억\s?원|원|%|퍼센트|개월|년|일|세|시간|분|㎡|제곱미터|미터|m)"  # 숫자+단위
)
CITE = re.compile(r"\[(\d+)\]")
REVIEW_COLS = ["A_정확성", "A_지어냄", "B_정확성", "B_지어냄", "더나은것", "메모"]


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s)


def specifics(text: str) -> list[str]:
    return sorted({norm(m.group(0)) for m in SPECIFIC.finditer(text)})


def word_f1(kiwi, a: str, b: str) -> float:
    def bag(t):
        return {x.form for x in kiwi.tokenize(t) if x.tag.startswith(KEEP_TAGS)}
    x, y = bag(a), bag(b)
    if not x or not y:
        return 0.0
    inter = len(x & y)
    p, r = inter / len(x), inter / len(y)
    return 0.0 if inter == 0 else 2 * p * r / (p + r)


def boot_ci(diff: np.ndarray) -> list[float]:
    rng = np.random.default_rng(SEED)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(N_BOOT)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def auto_scores(ddir: Path) -> tuple[pd.DataFrame, dict]:
    from kiwipiepy import Kiwi
    kiwi = Kiwi()
    inp = pd.read_parquet(DATA / "draft_input.parquet")
    gold = pd.read_parquet(DATA / "draft_gold.parquet")
    base = inp.merge(gold[["eval_id", "answer"]], on="eval_id")
    drafts = {m: pd.read_parquet(ddir / f"drafts_{m}.parquet").set_index("eval_id") for m in MODES}
    for m, d in drafts.items():
        assert set(d.index) == set(base.eval_id), f"{m} 초안이 50건이 아니다"

    emb = Embedder("bgem3")
    g_vec = emb.encode(base.answer.tolist(), "p", batch_size=8)
    rows = []
    for m in MODES:
        texts = [drafts[m].loc[e, "draft"] for e in base.eval_id]
        d_vec = emb.encode(texts, "p", batch_size=8)
        sims = (d_vec * g_vec).sum(1)
        for (r, t, s) in zip(base.itertuples(), texts, sims):
            ctx = json.loads(r.context)
            source_text = norm(r.title + r.question + ("".join(c["question"] + c["answer"] for c in ctx) if m == "rag" else ""))
            spec = specifics(t)
            unsup = [x for x in spec if x not in source_text]
            cites = [int(c) for c in CITE.findall(t)]
            rows.append({
                "eval_id": r.eval_id, "mode": m, "chars": len(t),
                "sim_gold": round(float(s), 4), "word_f1": round(word_f1(kiwi, t, r.answer), 4),
                "has_cite": int(any(1 <= c <= 3 for c in cites)), "bad_cite": sum(c not in (1, 2, 3) for c in cites),
                "check_needed": int("확인 필요" in t or "확인이 필요" in t),
                "n_specific": len(spec), "n_unsupported": len(unsup),
                "n_unsupported_in_gold": sum(x in norm(r.answer) for x in unsup),
                "new_tokens": int(drafts[m].loc[r.eval_id, "new_tokens"]), "sec": float(drafts[m].loc[r.eval_id, "sec"]),
            })
    per = pd.DataFrame(rows)

    summary: dict = {}
    for m in MODES:
        p = per[per["mode"] == m]
        summary[m] = {
            "n": int(len(p)),
            "sim_gold_mean": round(float(p.sim_gold.mean()), 4),
            "word_f1_mean": round(float(p.word_f1.mean()), 4),
            "has_cite": int(p.has_cite.sum()), "bad_cite": int(p.bad_cite.sum()),
            "check_needed": int(p.check_needed.sum()),
            "specific_total": int(p.n_specific.sum()),
            "unsupported_total": int(p.n_unsupported.sum()),
            "drafts_with_unsupported": int((p.n_unsupported > 0).sum()),
            "unsupported_but_in_gold": int(p.n_unsupported_in_gold.sum()),
            "chars_median": int(p.chars.median()),
            "truncated": int((p.new_tokens >= 600).sum()),
            "sec_per_item": round(float(p.sec.mean()), 2),
        }
    a = per[per["mode"] == "norag"].set_index("eval_id")
    b = per[per["mode"] == "rag"].set_index("eval_id").loc[a.index]
    for col in ("sim_gold", "word_f1"):
        diff = (b[col] - a[col]).to_numpy()
        summary[f"rag_minus_norag_{col}"] = {"mean": round(float(diff.mean()), 4), "ci95": boot_ci(diff),
                                             "rag_better": int((diff > 0).sum()), "norag_better": int((diff < 0).sum())}
    return per, summary


def make_review_sheet(ddir: Path) -> None:
    sheet, key = DATA / "review_draft_50.csv", DATA / "review_draft_key.csv"
    if sheet.exists():
        print(f"{sheet.name}가 이미 있어서 그대로 둔다(판정을 덮어쓰지 않으려고)")
        return
    inp = pd.read_parquet(DATA / "draft_input.parquet")
    gold = pd.read_parquet(DATA / "draft_gold.parquet").set_index("eval_id")
    drafts = {m: pd.read_parquet(ddir / f"drafts_{m}.parquet").set_index("eval_id") for m in MODES}
    rng = np.random.default_rng(SEED)
    rows, keys = [], []
    for r in inp.itertuples():
        a_mode = "rag" if rng.random() < 0.5 else "norag"
        b_mode = "norag" if a_mode == "rag" else "rag"
        ctx = json.loads(r.context)
        rows.append({"eval_id": r.eval_id, "기관": r.source, "민원": (r.title + "\n" if r.title else "") + r.question,
                     "실제답변": gold.loc[r.eval_id, "answer"],
                     "초안A": drafts[a_mode].loc[r.eval_id, "draft"], "초안B": drafts[b_mode].loc[r.eval_id, "draft"],
                     "참고상담제목": " / ".join(f"[{c['no']}] {c['source']} {c['title'] or c['question'][:40]}" for c in ctx),
                     **{c: "" for c in REVIEW_COLS}})
        keys.append({"eval_id": r.eval_id, "A": a_mode, "B": b_mode})
    pd.DataFrame(rows).to_csv(sheet, index=False, encoding="utf-8-sig")
    pd.DataFrame(keys).to_csv(key, index=False, encoding="utf-8-sig")
    print(f"사람 채점표 만듦: {sheet.relative_to(DATA.parents[1])} (A/B 정답은 {key.name})")


def review_summary() -> dict | None:
    sheet, key = DATA / "review_draft_50.csv", DATA / "review_draft_key.csv"
    if not sheet.exists():
        return None
    s = pd.read_csv(sheet, encoding="utf-8-sig", dtype=str).fillna("")
    k = pd.read_csv(key, encoding="utf-8-sig").set_index("eval_id")
    s = s[s["더나은것"].str.strip() != ""]
    if s.empty:
        return None
    out = {"judged": int(len(s))}
    for m in MODES:
        acc, fab = [], []
        for r in s.itertuples():
            side = "A" if k.loc[r.eval_id, "A"] == m else "B"
            acc.append(getattr(r, f"{side}_정확성").strip())
            fab.append(getattr(r, f"{side}_지어냄").strip())
        out[m] = {"정확성": {v: acc.count(v) for v in ("맞음", "일부", "틀림")},
                  "지어냄_있음": fab.count("있음")}
    better = []
    for r in s.itertuples():
        v = r.더나은것.strip()
        better.append("비슷" if v == "비슷" else k.loc[r.eval_id, v] if v in ("A", "B") else "?")
    out["더나은것"] = {v: better.count(v) for v in ("rag", "norag", "비슷", "?")}
    return out


def person_check() -> dict | None:
    """유빈이 A/B와 에이전트 판정을 모른 채 직접 판정한 표본(data/rag/review_draft_yubin.csv)과 1차 판정의 일치도.

    사람 판정을 골드라벨로 보고, 1차 판정(독립 에이전트)이 얼마나 믿을 만한지 잰다.
    """
    path, sheet, key = DATA / "review_draft_yubin.csv", DATA / "review_draft_50.csv", DATA / "review_draft_key.csv"
    if not path.exists():
        return None
    y = pd.read_csv(path, encoding="utf-8-sig", dtype=str).fillna("").set_index("eval_id")
    a = pd.read_csv(sheet, encoding="utf-8-sig", dtype=str).fillna("").set_index("eval_id").loc[y.index]
    k = pd.read_csv(key, encoding="utf-8-sig").set_index("eval_id").loc[y.index]
    order = {"맞음": 2, "일부": 1, "틀림": 0}
    acc_pairs = [(y.loc[e, f"{s}_정확성"], a.loc[e, f"{s}_정확성"]) for e in y.index for s in "AB"]
    fab_pairs = [(y.loc[e, f"{s}_지어냄"], a.loc[e, f"{s}_지어냄"]) for e in y.index for s in "AB"]
    out = {
        "n": int(len(y)), "sampling": "1차 판정 50건 중 무작위 10건(seed 42)",
        "agree_fabrication": f"{sum(p == q for p, q in fab_pairs)}/{len(fab_pairs)}",
        "agree_accuracy": f"{sum(p == q for p, q in acc_pairs)}/{len(acc_pairs)}",
        "accuracy_off_by_two": sum(abs(order[p] - order[q]) == 2 for p, q in acc_pairs),
        "person_stricter": sum(order[p] < order[q] for p, q in acc_pairs),
        "agent_stricter": sum(order[p] > order[q] for p, q in acc_pairs),
        "agree_better": f"{int((y['더나은것'] == a['더나은것']).sum())}/{len(y)}",
    }
    for who, df in (("person", y), ("agent_same_rows", a)):
        res = {m: {"맞음": 0, "일부": 0, "틀림": 0, "지어냄_있음": 0} for m in MODES}
        better = {"rag": 0, "norag": 0, "비슷": 0}
        for e, r in df.iterrows():
            for s in "AB":
                m = k.loc[e, s]
                res[m][r[f"{s}_정확성"]] += 1
                res[m]["지어냄_있음"] += int(r[f"{s}_지어냄"] == "있음")
            v = r["더나은것"]
            better["비슷" if v == "비슷" else k.loc[e, v]] += 1
        out[who] = {**res, "더나은것": better}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--drafts-dir", default=str(DATA))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    ddir, out = Path(args.drafts_dir), Path(args.out)

    per, summary = auto_scores(ddir)
    if ddir == DATA:
        make_review_sheet(ddir)
        rv = review_summary()
        if rv:
            summary["human_review"] = rv
        pc = person_check()
        if pc:
            summary["person_check"] = pc
    out.mkdir(parents=True, exist_ok=True)
    per.to_csv(out / "draft_per_item.csv", index=False, encoding="utf-8-sig")
    (out / "draft_metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
