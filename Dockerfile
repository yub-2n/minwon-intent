# 민원 분류·답변 도우미 데모 (FastAPI)
#
# 이미지에는 코드와 숫자(outputs/)만 들어간다. AI Hub 데이터로 학습한 모델과 상담 데이터는
# 재배포 금지라 이미지에 넣지 않고, 실행할 때 폴더를 연결(volume)한다. docker-compose.yml 참고.
#   models/category/  분류 모델 (config.json, model.safetensors)  → 없으면 분류가 꺼짐
#   data/rag/         상담 표 + bge-m3 조각 임베딩                 → 없으면 상담 찾기가 꺼짐
# 답변 초안(LLM)은 맥 전용 MLX로 돌려서 컨테이너(리눅스)에서는 꺼진다. 분류·상담 찾기는 CPU로 돈다.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/cache/huggingface

WORKDIR /app

# torch는 GPU 없는 CPU 버전(훨씬 작음)을 먼저 깔고, 나머지는 데모 requirements로
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
COPY app/requirements.txt app/requirements.txt
RUN pip install -r app/requirements.txt

COPY app/ app/
COPY src/rag_search.py src/rag_search.py
COPY outputs/05_handoff/ outputs/05_handoff/

# 실행할 때 연결할 자리
RUN mkdir -p models data/rag /cache/huggingface

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/info', timeout=4)" || exit 1

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
