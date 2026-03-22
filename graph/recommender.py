# ============================================================
# graph/recommender.py - 2-hop 그래프 탐색 기반 추천 로직
# ============================================================

from collections import defaultdict

import networkx as nx

from config import TOP_N_RECS, TYPE_KR  # noqa: F401 (TYPE_KR은 main.py에서 재사용)

# 중간 노드 타입별 추천 가중치. 감독 > 배우 > 장르 순으로 강한 연결로 간주한다.
_WEIGHTS: dict[str, float] = {
    "director": 3.0,
    "actor":    2.0,
    "genre":    1.0,
}


def get_recommendations(
    G         : nx.Graph,
    user_id   : str,
    users_data: dict,
    top_n     : int = TOP_N_RECS,
) -> list[dict]:
    """
    2-hop 그래프 탐색으로 추천 후보 목록과 경로 정보를 반환한다.

    탐색 경로:
      user → watched_movie → (genre | director | actor) → candidate_movie

    점수 계산:
      후보 영화의 점수 = Σ(경유 노드 가중치). 동일 후보에 여러 경로가 존재하면 누적한다.

    반환 형식:
      [{"movie_node", "title", "year", "score", "paths": [{...}, ...]}, ...]
    """
    watched_nodes = {f"movie_{mid}" for mid in users_data[user_id]["watched"]}

    scores: dict[str, float]      = defaultdict(float)
    paths : dict[str, list[dict]] = defaultdict(list)

    for w_node in watched_nodes:
        if not G.has_node(w_node):
            continue

        # 1-hop: 시청 영화 → 중간 노드(장르/감독/배우)
        for intermediate in G.neighbors(w_node):
            i_type = G.nodes[intermediate].get("type")
            if i_type not in _WEIGHTS:
                continue

            weight = _WEIGHTS[i_type]

            # 2-hop: 중간 노드 → 후보 영화
            for candidate in G.neighbors(intermediate):
                if G.nodes[candidate].get("type") != "movie":
                    continue
                if candidate in watched_nodes:
                    continue  # 이미 시청한 영화는 제외한다.

                scores[candidate] += weight

                # 동일한 중간 노드를 통한 경로는 중복 추가하지 않는다.
                entry = {
                    "via_movie": G.nodes[w_node].get("title", w_node),
                    "via_node" : intermediate,
                    "via_type" : i_type,
                    "via_name" : G.nodes[intermediate].get("name", intermediate),
                }
                if entry not in paths[candidate]:
                    paths[candidate].append(entry)

    # 점수 내림차순 정렬 후 상위 N개 반환
    sorted_candidates = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    return [
        {
            "movie_node": m_node,
            "title"     : G.nodes[m_node].get("title", ""),
            "year"      : G.nodes[m_node].get("year",  ""),
            "score"     : round(score, 2),
            "paths"     : paths[m_node],
        }
        for m_node, score in sorted_candidates[:top_n]
    ]


def format_path_text(user_name: str, rec: dict) -> str:
    """모든 추천 경로를 항목별로 나열한 한국어 문자열을 반환한다."""
    lines = [
        f"- **{p['via_movie']}** 의 {TYPE_KR.get(p['via_type'], p['via_type'])} **{p['via_name']}**"
        for p in rec["paths"]
    ]
    return (
        f"**{rec['title']}** 을(를) 추천하는 이유:\n\n"
        + "\n".join(lines)
        + f"\n\n위 항목을 **{user_name}** 님의 시청 이력과 공유합니다."
    )
