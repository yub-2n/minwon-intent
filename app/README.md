# 민원 분야 자동 분류 데모

민원 문장을 넣으면 대분류 18개 중 담당 분야, 확신도, 자동 처리 여부(확신 0.96 이상), 근거 단어를 보여줍니다. CSV로 여러 건을 한 번에 분류할 수도 있습니다.

- `predictor.py`: 모델 불러오기, 분류, 근거 단어(어절을 하나씩 지워 확률이 얼마나 떨어지는지), 여러 건 요약
- `api.py`: FastAPI 서버 (`/api/classify`, `/api/batch`, `/api/info`)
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

## API 예시

```bash
curl -X POST localhost:8000/api/classify -H 'Content-Type: application/json' -d '{"text": "아파트 앞 도로에 불법주차 차량이 매일 서 있어요."}'
```

화면의 예시 민원은 설명용으로 지어낸 문장입니다.
