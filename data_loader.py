# ============================================================
# data_loader.py - 데이터 로드 및 실제 유저 시청 이력 생성
# ============================================================

import pandas as pd

from config import DATA_PATH, RATINGS_PATH, MAX_MOVIES, NUM_USERS, MIN_WATCHED, RANDOM_SEED


def load_df() -> pd.DataFrame:
    """
    영화 카탈로그 parquet 파일 로드 및 전처리.

    처리 내용:
      - movieId를 문자열로 통일한다 (그래프 노드 ID 타입 일관성 유지).
      - 제목(original_title)이 없는 행을 제거한다.
      - MAX_MOVIES 수만큼 행을 제한한다 (메모리·성능 최적화).
    """
    df = pd.read_parquet(DATA_PATH)
    df["movieId"] = df["movieId"].astype(str)
    df = df.dropna(subset=["original_title"])
    df = df.head(MAX_MOVIES).reset_index(drop=True)
    return df


def load_users_from_ratings(df: pd.DataFrame) -> dict[str, dict]:
    """
    ratings_recent_n.parquet에서 실제 시청 이력을 로드해 유저 딕셔너리를 생성한다.

    처리 순서:
      1. 카탈로그(df)에 존재하는 영화만 필터링한다.
      2. userId별로 시청한 movieId 목록을 집계한다.
      3. MIN_WATCHED 편 이상 시청한 유저만 포함한다.
      4. 시청 수 기준 상위 NUM_USERS 명을 선정한다.

    반환 형식: {user_id: {"name": str, "watched": list[str]}}
    """
    # 카탈로그에 실제로 존재하는 movieId 집합 (문자열)
    valid_movie_ids = set(df["movieId"])

    # ratings 로드 후 카탈로그 외 영화 제거
    ratings = pd.read_parquet(RATINGS_PATH, columns=["userId", "movieId"])
    ratings["movieId"] = ratings["movieId"].astype(str)
    ratings = ratings[ratings["movieId"].isin(valid_movie_ids)]

    # userId별 시청 영화 목록 집계 및 최소 시청 수 필터링
    user_movies = (
        ratings.groupby("userId")["movieId"]
        .apply(list)
        .reset_index(name="watched")
    )
    user_movies["watch_count"] = user_movies["watched"].apply(len)
    user_movies = (
        user_movies[user_movies["watch_count"] >= MIN_WATCHED]
        .sample(n=NUM_USERS, random_state=RANDOM_SEED)
    )

    # 반환 형식으로 변환한다.
    return {
        f"user_{row['userId']}": {
            "name":    f"유저 {row['userId']}",
            "watched": row["watched"],
        }
        for _, row in user_movies.iterrows()
    }
