# 🎬 그래프 기반 영화 추천 시스템

> 지식 그래프로 추천 근거를 구조화하고, ChatGPT로 유저 친화적 설명을 제공하는 Streamlit 데모.

## 데모
![데모](https://github.com/user-attachments/assets/dea5c672-c1dd-4cdc-a1d9-7a1ee89483dd)

---

## 설계 의도

- 협업 필터링·행렬 분해 등 기존 추천 방식은 정확도는 높으나 내부 로직이 블랙박스
- 지식 그래프를 추천 엔진으로 채택해 추천 근거를 구조화된 경로로 명시적 보유
- ChatGPT가 그래프가 산출한 경로를 읽기 편한 문장으로 변환

| 역할 | 담당 | 특성 |
|---|---|---|
| 추천 및 근거 생성 | 지식 그래프 | 설명 가능 |
| 텍스트 변환 | ChatGPT | 유저 친화적 인터페이스 |

---

## 스택

- **그래프**: NetworkX
- **UI**: Streamlit
- **LLM**: OpenAI GPT-4o-mini

---

## 데이터

`data/` 폴더에 아래 두 파일 배치.

**`movie_catalog_flat.parquet`** — 영화 메타데이터 (MovieLens + TMDB 결합)

| movieId | original_title | release_year | genre_1 | director_1 | actor_1 |
|---|---|---|---|---|---|
| 2858 | American Beauty | 1999 | Drama | Sam Mendes | Kevin Spacey |
| 923 | Citizen Kane | 1941 | Mystery | Orson Welles | Orson Welles |
| 1266 | Unforgiven | 1992 | Western | Clint Eastwood | Clint Eastwood |

**`ratings_recent_n.parquet`** — 유저 시청 이력 (MovieLens ratings)

| userId | movieId | rating | timestamp |
|---|---|---|---|
| 3 | 3248 | 4.0 | 1084486164 |
| 3 | 1957 | 5.0 | 1084486061 |
| 3 | 534 | 4.0 | 1084486058 |

---

## 모델

유저의 시청 이력을 시작점으로 **2-hop 그래프 탐색**을 수행해 후보 영화 발굴.

```
유저 → 시청 영화 → 장르 / 감독 / 배우 → 추천 후보 영화
```

- 중간 노드 타입별 가중치: 감독 3.0 > 배우 2.0 > 장르 1.0
- 동일 후보로 이어지는 경로가 여러 개일 경우 가중치 누적 합산

---

## 프로젝트 구조

```
├── main.py            # Streamlit UI 진입점
├── config.py          # 환경변수 및 전역 상수
├── data_loader.py     # 데이터 로드 및 유저 샘플링
├── graph/
│   ├── builder.py     # 지식 그래프 구축
│   └── recommender.py # 2-hop 탐색 및 점수 계산
├── llm/
│   └── explainer.py   # ChatGPT 추천 설명 생성
└── viz/
    └── subgraph.py    # 추천 경로 서브그래프 시각화
```

---

## 실행 방법

### 1. 의존성 설치

```bash
pip install -r requirements.txt
```

### 2. 환경변수 설정

```bash
cp .env.example .env
```

`.env` 파일에 OpenAI API 키 입력. 나머지 항목은 선택 사항.

```
OPENAI_API_KEY=sk-your-api-key-here
OPENAI_MODEL=gpt-4o-mini

# RANDOM_SEED=42  ← 유저 샘플링 시드. 값을 바꾸면 다른 유저 조합으로 고정됨.
```

### 3. 데이터 준비

`data/` 폴더에 아래 두 파일 배치. → [데이터 섹션 참고](#데이터)

### 4. 앱 실행

```bash
streamlit run main.py
```

### 5. 주요 설정

`config.py` 또는 `.env`에서 조정 가능.

| 변수 | 기본값 | 설명 |
|---|---|---|
| `MAX_MOVIES` | 1500 | 그래프에 포함할 최대 영화 수 |
| `NUM_USERS` | 6 | UI에 표시할 유저 수 |
| `MIN_WATCHED` | 3 | 유저 포함 기준 최소 시청 수 |
| `TOP_N_RECS` | 10 | 추천 결과 상위 N개 |
| `RANDOM_SEED` | 42 | 유저 랜덤 샘플링 시드 |
| `OPENAI_MODEL` | gpt-4o-mini | 사용할 OpenAI 모델 |

---

## 로드맵

규칙 기반 2-hop 탐색을 베이스라인으로, 지식 그래프 위에 GNN 계열 모델을 순차 적용해 고도화 예정.

| 단계 | 추천 방식 | 상태 |
|---|---|---|
| v1 | 2-hop 그래프 탐색 + 가중치 점수 | ✅ 2026-03-22 |
| v2 | GNN 기반 임베딩 추천 (e.g. LightGCN, KGAT) | 🔜 예정 |
