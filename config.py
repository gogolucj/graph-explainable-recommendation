# ============================================================
# config.py - 환경변수 로드 및 전역 상수 정의
# ============================================================

import os
from dotenv import load_dotenv

# .env 파일을 환경변수로 로드한다. 파일이 없으면 무시한다.
load_dotenv()

# ── OpenAI 설정 ───────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL:   str = os.getenv("OPENAI_MODEL",   "gpt-4o-mini")

# ── 데이터 경로 ───────────────────────────────────────────
DATA_PATH:    str = os.getenv("DATA_PATH",    "data/movie_catalog_flat.parquet")
RATINGS_PATH: str = os.getenv("RATINGS_PATH", "data/ratings_recent_n.parquet")

# ── 그래프 구축 파라미터 ──────────────────────────────────
MAX_MOVIES:   int = int(os.getenv("MAX_MOVIES",   1500))  # 그래프에 포함할 최대 영화 수
NUM_USERS:    int = int(os.getenv("NUM_USERS",   6))     # UI에 표시할 유저 수
MIN_WATCHED:  int = int(os.getenv("MIN_WATCHED", 3))     # 유저 포함 최소 시청 수
RANDOM_SEED:  int = int(os.getenv("RANDOM_SEED", 42))   # 유저 랜덤 샘플링 고정 시드
TOP_N_RECS:  int = int(os.getenv("TOP_N_RECS",  10))    # 추천 결과 상위 N개

# ── 도메인 공통 상수 ──────────────────────────────────────
# 그래프 노드 타입의 한국어 표기. recommender / explainer / viz 등 전 모듈에서 공유한다.
TYPE_KR: dict[str, str] = {
    "user":     "유저",
    "movie":    "영화",
    "genre":    "장르",
    "director": "감독",
    "actor":    "배우",
}
