# 민원 분야 자동 분류 데모

민원 문장을 넣으면 대분류 18개 중 담당 분야, 확신도, 자동 처리 여부(확신 0.96 이상), 근거 단어를 보여줍니다. CSV로 여러 건을 한 번에 분류할 수도 있습니다.

2단계 기능으로 비슷한 과거 상담 3건을 찾고, 그걸 보고 답변 초안을 씁니다(초안은 담당자가 확인해서 다듬는 용도).

- `predictor.py`: 모델 불러오기, 분류, 근거 단어(어절을 하나씩 지워 확률이 얼마나 떨어지는지), 여러 건 요약
- `api.py`: FastAPI 서버 (`/api/classify`, `/api/batch`, `/api/info`)
- `rag.py`: 비슷한 상담 찾기(BM25 + bge-m3 하이브리드, 서버가 켜질 때 뒤에서 약 40초 동안 준비)와 초안 프로세스 실행
- `draft_mlx.py`: 초안 한 건을 만드는 별도 프로세스. 맥(애플 실리콘)에서 MLX로 `mlx-community/Qwen2.5-7B-Instruct-4bit`를 돌린다. 지시문은 평가 때(`src/rag_draft_local.py`)와 같다
- `static/index.html`: 화면

## 실행

1. 모델 파일 준비: Colab 노트북(`notebooks/01_finetune_klue_roberta.ipynb`)으로 학습한 대분류 실행의 가장 좋은 체크포인트에서 `config.json`, `model.safetensors` 두 파일을 `models/category/`에 넣습니다. (모델은 AI Hub 데이터로 학습해서 저장소에 포함하지 않습니다.)
2. 설치

```bash
python3 -m venv .venv
.venv/bin/pip install -r app/requirements.txt
```

3. 실행 (프로젝트 폴더에서)

```bash
.venv/bin/uvicorn app.api:app --port 8000
```

화면은 http://localhost:8000, API 문서는 http://localhost:8000/docs 입니다.

## 비슷한 상담 + 답변 초안 켜기 (선택)

없어도 분류 데모는 돌아갑니다. 켜려면:

1. 2단계 데이터와 인덱스: AI Hub "공공 민원 상담 LLM 사전학습 및 Instruction Tuning 데이터"를 `data/`에 받고 `python src/rag_prepare.py` → `python src/rag_search.py`(bge-m3 조각 임베딩을 `data/rag/index/bgem3/`에 저장, 처음 약 51분).
2. 초안용 파이썬 3.11 가상환경(애플 실리콘 맥):

```bash
python3.11 -m venv .venv-mlx
.venv-mlx/bin/pip install mlx-lm pandas pyarrow
```

모델(약 4.3GB)은 처음 초안을 쓸 때 Hugging Face에서 받습니다. 서버 파이썬이 인텔(Rosetta)이어도 초안 프로세스는 arm64로 띄웁니다.

## Docker로 실행

```bash
docker compose up --build
```

- http://localhost:8000. 처음 빌드는 약 2.5분, 이미지 456MB(압축).
- `models/`와 `data/rag/`를 읽기 전용으로 연결한다(이미지에는 코드와 `outputs/05_handoff/` 숫자만). 둘 중 없는 쪽 기능만 꺼진다.
- 토크나이저·bge-m3는 처음 실행 때 받아서 `hf-cache` 볼륨에 둔다.
- 상담 찾기까지 켜면 메모리 약 2.6GB를 쓰므로 Docker에 4~6GB를 준다. 맥에서 Docker Desktop 대신 colima를 쓰면 `colima start --cpu 4 --memory 6`.
- 답변 초안은 맥 전용 MLX라 컨테이너에서는 꺼지고, 화면의 초안 버튼도 꺼진다.

## API 예시

```bash
curl -X POST localhost:8000/api/classify -H 'Content-Type: application/json' -d '{"text": "아파트 앞 도로에 불법주차 차량이 매일 서 있어요."}'
```

화면의 예시 민원은 설명용으로 지어낸 문장입니다.
