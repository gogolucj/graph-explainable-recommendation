# ============================================================
# graph/builder.py - NetworkX 지식 그래프 구축
# ============================================================

import pandas as pd
import networkx as nx


def build_graph(df: pd.DataFrame) -> nx.Graph:
    """
    영화 카탈로그 DataFrame으로 지식 그래프(무방향)를 구축한다.

    노드 타입:
      - movie    : 영화 (title, year, overview, tagline 속성)
      - genre    : 장르
      - director : 감독
      - actor    : 배우

    엣지 관계:
      - HAS_GENRE   : movie ↔ genre
      - DIRECTED_BY : movie ↔ director
      - HAS_ACTOR   : movie ↔ actor
    """
    G = nx.Graph()

    for _, row in df.iterrows():
        movie_node = f"movie_{row['movieId']}"

        # 영화 노드 추가
        G.add_node(
            movie_node,
            type     = "movie",
            title    = row["original_title"],
            year     = str(row["release_year"]) if pd.notna(row.get("release_year")) else "",
            overview = row["overview"] if pd.notna(row.get("overview")) else "",
            tagline  = row["tagline"]  if pd.notna(row.get("tagline"))  else "",
        )

        # 장르 노드 및 엣지 추가 (genre_1 ~ genre_3)
        for col in ("genre_1", "genre_2", "genre_3"):
            genre = row.get(col)
            if pd.notna(genre) and genre:
                g_node = f"genre_{genre}"
                if not G.has_node(g_node):
                    G.add_node(g_node, type="genre", name=genre)
                G.add_edge(movie_node, g_node, relation="HAS_GENRE")

        # 감독 노드 및 엣지 추가 (director_1)
        director = row.get("director_1")
        if pd.notna(director) and director:
            d_node = f"director_{director}"
            if not G.has_node(d_node):
                G.add_node(d_node, type="director", name=director)
            G.add_edge(movie_node, d_node, relation="DIRECTED_BY")

        # 배우 노드 및 엣지 추가 (actor_1 ~ actor_3)
        for col in ("actor_1", "actor_2", "actor_3"):
            actor = row.get(col)
            if pd.notna(actor) and actor:
                a_node = f"actor_{actor}"
                if not G.has_node(a_node):
                    G.add_node(a_node, type="actor", name=actor)
                G.add_edge(movie_node, a_node, relation="HAS_ACTOR")

    return G


def add_users_to_graph(G: nx.Graph, users_data: dict) -> None:
    """
    유저 노드와 WATCHED 엣지를 기존 그래프에 추가한다.

    그래프에 존재하지 않는 영화 노드는 엣지 생성을 건너뛴다.
    """
    for user_id, info in users_data.items():
        G.add_node(user_id, type="user", name=info["name"])
        for mid in info["watched"]:
            m_node = f"movie_{mid}"
            if G.has_node(m_node):
                G.add_edge(user_id, m_node, relation="WATCHED")
