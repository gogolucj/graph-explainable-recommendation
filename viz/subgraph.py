# ============================================================
# viz/subgraph.py - 추천 경로 서브그래프 시각화
# ============================================================

import platform
import textwrap

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx

from config import TYPE_KR

# OS에 따라 한글 폰트를 선택한다. (macOS: AppleGothic, Windows: Malgun Gothic)
_FONT = "AppleGothic" if platform.system() == "Darwin" else "Malgun Gothic"
matplotlib.rc("font", family=_FONT)
matplotlib.rcParams["axes.unicode_minus"] = False

# 노드 타입별 색상 팔레트
_NODE_COLORS: dict[str, str] = {
    "user":     "#4A90D9",  # 파랑
    "movie":    "#F5A623",  # 주황
    "genre":    "#27AE60",  # 초록
    "director": "#9B59B6",  # 보라
    "actor":    "#E74C3C",  # 빨강
}


def _wrap(text: str, width: int = 16) -> str:
    """긴 텍스트를 지정 너비로 줄 바꿈해 노드 레이블에 표시한다."""
    return "\n".join(textwrap.wrap(text, width=width))


def _node_label(G: nx.Graph, node: str) -> str:
    """노드의 표시 이름(name 또는 title)을 줄 바꿈 처리해 반환한다."""
    raw = G.nodes[node].get("name") or G.nodes[node].get("title") or node
    return _wrap(raw)


def visualize_subgraph(
    G         : nx.Graph,
    user_id   : str,
    rec_node  : str,
    users_data: dict,
) -> plt.Figure:
    """
    추천 경로와 관련된 소규모 서브그래프를 matplotlib Figure로 반환한다.

    포함 노드:
      - 유저 노드 (1개)
      - 추천 영화 노드 (1개)
      - 추천 영화의 중간 노드(장르/감독/배우, 최대 5개)
      - 중간 노드와 연결된 유저의 시청 영화 (최대 3개)

    시각 강조:
      - 추천 영화 노드 크기 확대
      - 추천 영화 연결 엣지를 주황색으로 강조
    """
    # 그래프에 존재하는 유저의 시청 영화 노드 목록
    watched_nodes = [
        f"movie_{mid}"
        for mid in users_data[user_id]["watched"]
        if G.has_node(f"movie_{mid}")
    ]

    # 추천 영화와 직접 연결된 중간 노드(장르/감독/배우) 수집
    rec_intermediates = {
        n for n in G.neighbors(rec_node)
        if G.nodes[n].get("type") in ("genre", "director", "actor")
    }

    # 중간 노드를 공유하는 시청 영화만 선별한다.
    linked_watched = [
        wn for wn in watched_nodes
        if rec_intermediates & set(G.neighbors(wn))
    ]

    # 서브그래프 노드 구성 (중간 노드 최대 5개, 시청 영화 최대 3개)
    sub_nodes = (
        {user_id, rec_node}
        | set(list(rec_intermediates)[:5])
        | set(linked_watched[:3])
    )
    subG = G.subgraph(sub_nodes)

    # ── 레이아웃 & 스타일 계산 ────────────────────────────
    pos = nx.spring_layout(subG, seed=7, k=3.8)

    node_list   = list(subG.nodes())
    node_colors = [_NODE_COLORS.get(G.nodes[n].get("type", "movie"), "#AAAAAA") for n in node_list]

    # 추천 영화 > 유저 > 시청 영화 > 중간 노드 순으로 크기를 결정한다.
    node_sizes = [
        3500 if n == rec_node                          else
        2800 if n == user_id                           else
        2200 if G.nodes[n].get("type") == "movie"     else
        1600
        for n in node_list
    ]

    # 추천 영화와 연결된 엣지를 주황색으로 강조한다.
    edge_colors = ["#E67E22" if rec_node in (u, v) else "#95A5A6" for u, v in subG.edges()]
    edge_widths = [2.5       if rec_node in (u, v) else 1.2       for u, v in subG.edges()]

    labels = {n: _node_label(G, n) for n in subG.nodes()}

    # ── 그래프 드로잉 ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(16, 11), facecolor="#12151e")
    ax.set_facecolor("#12151e")

    nx.draw_networkx_nodes(
        subG, pos, nodelist=node_list,
        node_color=node_colors, node_size=node_sizes,
        alpha=0.92, ax=ax,
    )
    nx.draw_networkx_edges(
        subG, pos,
        edge_color=edge_colors, width=edge_widths,
        alpha=0.7, ax=ax,
    )
    nx.draw_networkx_labels(
        subG, pos, labels,
        font_size=18, font_color="#f0f4ff",
        font_family=_FONT, ax=ax,
    )

    # 노드 타입별 범례 추가
    legend_handles = [
        mpatches.Patch(color=c, label=TYPE_KR[t])
        for t, c in _NODE_COLORS.items()
    ]
    legend = ax.legend(
        handles=legend_handles, loc="upper left",
        fontsize=17, framealpha=0.9,
        prop={"family": _FONT, "size": 17},
    )
    legend.get_frame().set_facecolor("#1a1f2e")
    legend.get_frame().set_edgecolor("#2a3050")
    for text in legend.get_texts():
        text.set_color("#c8d0e8")

    rec_title = G.nodes[rec_node].get("title", rec_node)
    ax.set_title(rec_title, fontsize=20, fontweight="bold", pad=16, color="#ffffff", fontfamily=_FONT)
    ax.axis("off")
    fig.tight_layout(pad=1.5)

    return fig
