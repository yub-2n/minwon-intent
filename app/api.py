"""민원 분류 데모 서버 (FastAPI).

실행: .venv/bin/uvicorn app.api:app --port 8000   (프로젝트 폴더에서)
화면: http://localhost:8000   API 문서: http://localhost:8000/docs
"""
# pydantic·FastAPI가 실행 중에 타입을 읽어서, 파이썬 3.9에서는 `float | None` 대신 Optional을 쓴다.
import csv
import io
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.predictor import MODEL_DIR, Classifier, load_threshold, load_threshold_curve, summarize

STATIC = Path(__file__).resolve().parent / "static"
MAX_ROWS = 1000

app = FastAPI(title="민원 분야 자동 분류", description="AI Hub 민원 데이터로 미세조정한 klue/roberta-base 대분류 18개 분류기")
app.mount("/static", StaticFiles(directory=STATIC), name="static")
_clf: Optional[Classifier] = None


def clf() -> Classifier:
    global _clf
    if _clf is None:
        try:
            _clf = Classifier()
        except FileNotFoundError:
            raise HTTPException(status_code=503, detail="모델 파일이 아직 없어요. models/category/에 config.json과 model.safetensors를 넣어 주세요")
    return _clf


class ClassifyIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, examples=["아파트 앞 도로에 불법주차 차량이 매일 서 있어요."])
    threshold: Optional[float] = Field(None, ge=0, le=1, description="비우면 검증셋에서 고른 기준(0.96)")
    explain: bool = True


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/info")
def info():
    """운영 기준 슬라이더용 정보. 모델이 없어도 검증셋 숫자는 보여준다."""
    ready = (MODEL_DIR / "config.json").exists()
    return {"model_ready": ready, "threshold": load_threshold(), "curve": load_threshold_curve(),
            "labels": clf().labels if ready else []}


@app.post("/api/classify")
def classify(body: ClassifyIn):
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="민원 내용을 입력해 주세요")
    c = clf()
    r = c.classify(text, body.threshold)
    out = r.as_dict()
    out["threshold"] = c.threshold if body.threshold is None else body.threshold
    if body.explain:
        out["evidence"] = c.explain(text, r.label)
    return out


def _read_texts(raw: bytes) -> list[str]:
    for enc in ("utf-8-sig", "cp949"):
        try:
            s = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise HTTPException(status_code=422, detail="CSV를 읽을 수 없어요. UTF-8이나 CP949로 저장해 주세요")
    rows = list(csv.reader(io.StringIO(s)))
    if not rows:
        return []
    head = [h.strip().lower() for h in rows[0]]
    col = next((head.index(n) for n in ("text", "민원", "내용", "민원내용") if n in head), None)
    body = rows[1:] if col is not None else rows
    col = 0 if col is None else col
    return [r[col].strip() for r in body if len(r) > col and r[col].strip()]


@app.post("/api/batch")
async def batch(file: UploadFile = File(...), threshold: Optional[float] = None):
    texts = _read_texts(await file.read())
    if not texts:
        raise HTTPException(status_code=422, detail="민원 문장이 없어요. 첫 줄에 text 열 이름을 넣거나 한 줄에 한 건씩 적어 주세요")
    if len(texts) > MAX_ROWS:
        raise HTTPException(status_code=422, detail=f"한 번에 {MAX_ROWS}건까지 올릴 수 있어요 (지금 {len(texts)}건)")
    results = clf().classify_many(texts, threshold)
    return {"summary": summarize(results), "rows": [r.as_dict() for r in results]}
