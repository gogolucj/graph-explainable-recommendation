# ============================================================
# main.py - Streamlit UI 진입점
# 실행: streamlit run main.py
# ============================================================

import openai
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from config import OPENAI_API_KEY, TYPE_KR
from data_loader import load_df, load_users_from_ratings
from graph.builder import build_graph, add_users_to_graph
from graph.recommender import get_recommendations, format_path_text
from llm.explainer import generate_explanation
from viz.subgraph import visualize_subgraph


# ── CSS ─────────────────────────────────────────────────────
# 다크 테마 기반의 커스텀 스타일을 정의한다.
_CSS = """
<style>
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"] { background: #161b27; border-right: 1px solid #2a2f3e; }
html, body, [class*="css"] { font-family: 'Inter', 'Noto Sans KR', sans-serif; color: #e0e4ef; }

.section-header {
    display: flex; align-items: center; gap: 10px;
    padding: 10px 16px; border-radius: 10px; margin: 18px 0 10px 0;
    font-size: 1.1rem; font-weight: 700; letter-spacing: 0.01em;
}
.section-ai    { background: linear-gradient(90deg,#1a2744,#1e2235); border-left:4px solid #4f8ef7; color:#a8c4ff; }
.section-info  { background: linear-gradient(90deg,#1a2730,#1e2235); border-left:4px solid #34d399; color:#86efcb; }
.section-graph { background: linear-gradient(90deg,#27211a,#1e2235); border-left:4px solid #f59e0b; color:#fcd34d; }
.section-path  { background: linear-gradient(90deg,#221a2b,#1e2235); border-left:4px solid #a78bfa; color:#c4b5fd; }

.ai-card {
    background: linear-gradient(135deg,#141d35,#1a2040);
    border: 1px solid #2d3f6b; border-radius: 14px;
    padding: 22px 26px; line-height: 1.85; font-size: 1.0rem;
    color: #ccd9ff; margin-bottom: 8px;
    box-shadow: 0 4px 20px rgba(79,142,247,0.08);
}

.movie-card { background:#161d2b; border:1px solid #252e42; border-radius:14px; padding:20px 24px; margin-bottom:8px; }
.movie-meta-row { display:flex; align-items:baseline; gap:10px; margin-bottom:10px; font-size:0.97rem; }
.meta-label { color:#6b7fa8; font-weight:600; font-size:0.82rem; text-transform:uppercase; letter-spacing:0.08em; min-width:42px; }
.meta-value { color:#dde3f5; }

.badge-wrap { display:flex; flex-wrap:wrap; gap:7px; margin:2px 0 10px 0; }
.badge-genre    { background:#1a3340; color:#5eead4; border:1px solid #2d5a6b; border-radius:20px; padding:3px 12px; font-size:0.82rem; font-weight:600; }
.badge-actor    { background:#2a1f3d; color:#c4b5fd; border:1px solid #4c3880; border-radius:20px; padding:3px 12px; font-size:0.82rem; }
.badge-director { background:#1f2e1a; color:#86efac; border:1px solid #2d5229; border-radius:20px; padding:3px 14px; font-size:0.86rem; font-weight:600; }

.tagline { color:#8899bb; font-style:italic; font-size:0.95rem; border-left:3px solid #2d3f6b; padding-left:12px; margin:10px 0 14px 0; }

.overview-label { color:#6b7fa8; font-weight:700; font-size:0.82rem; text-transform:uppercase; letter-spacing:0.08em; margin-bottom:6px; }
.overview-text  { color:#b0bcd8; line-height:1.8; font-size:0.95rem; }

.path-card {
    background:#12151e; border:1px solid #2a2f3e; border-radius:14px;
    padding:18px 22px; font-family:'JetBrains Mono','Fira Code',monospace;
    font-size:0.88rem; color:#9caac8; line-height:1.9; white-space:pre-wrap;
}

.rec-title-bar {
    background: linear-gradient(90deg,#1a1f30,#191e2e);
    border:1px solid #252e45; border-radius:12px;
    padding:14px 22px; font-size:1.3rem; font-weight:800; color:#ffffff;
    margin-bottom:4px; letter-spacing:0.01em;
}

.graph-caption { text-align:center; color:#4a5568; font-size:0.8rem; margin-top:6px; }
.custom-divider { border:none; border-top:1px solid #1e2535; margin:24px 0; }
</style>
"""


# ── 초기화 ──────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _initialize() -> tuple:
    """
    앱 생명 주기 동안 1회만 실행되는 초기화 함수.

    영화 카탈로그 로드, 지식 그래프 구축, 유저 시청 이력 로드를 수행한다.
    """
    df         = load_df()
    G          = build_graph(df)
    users_data = load_users_from_ratings(df)
    add_users_to_graph(G, users_data)
    return df, G, users_data


# ── 헬퍼 함수 ───────────────────────────────────────────────
def _badges(items: list[str], css_class: str) -> str:
    """항목 목록을 뱃지 HTML로 변환한다."""
    return "<div class='badge-wrap'>" + "".join(
        f"<span class='{css_class}'>{item}</span>" for item in items
    ) + "</div>"


def _get_movie_meta(df: pd.DataFrame, movie_id: str) -> dict:
    """
    DataFrame에서 영화 메타데이터를 추출해 딕셔너리로 반환한다.

    반환 키: genres, director, actors, tagline, overview
    영화가 없거나 값이 없는 필드는 빈 값(None 또는 빈 리스트/문자열)으로 채운다.
    """
    rows = df[df["movieId"] == movie_id]
    if rows.empty:
        return {}

    row = rows.iloc[0]

    def _val(col: str):
        """값이 없거나 NaN이면 None을 반환한다."""
        v = row.get(col)
        return v if pd.notna(v) and v else None

    genres  = [_val(f"genre_{i}") for i in range(1, 4)]
    actors  = [_val(f"actor_{i}") for i in range(1, 4)]

    return {
        "genres":   [g for g in genres if g],
        "director": _val("director_1"),
        "actors":   [a for a in actors if a],
        "tagline":  _val("tagline"),
        "overview": _val("overview") or "",
    }


def _render_movie_meta(meta: dict) -> None:
    """영화 메타데이터(감독/장르/배우/태그라인/줄거리)를 카드 형태로 렌더링한다."""
    if not meta:
        return

    html = "<div class='movie-card'>"

    if meta.get("director"):
        html += (
            "<div class='movie-meta-row'><span class='meta-label'>감독</span>"
            f"<span>{_badges([meta['director']], 'badge-director')}</span></div>"
        )
    if meta.get("genres"):
        html += (
            "<div class='movie-meta-row'><span class='meta-label'>장르</span>"
            f"<span>{_badges(meta['genres'], 'badge-genre')}</span></div>"
        )
    if meta.get("actors"):
        html += (
            "<div class='movie-meta-row'><span class='meta-label'>출연</span>"
            f"<span>{_badges(meta['actors'], 'badge-actor')}</span></div>"
        )
    if meta.get("tagline"):
        html += f"<div class='tagline'>{meta['tagline']}</div>"
    if meta.get("overview"):
        html += (
            "<div class='overview-label'>줄거리</div>"
            f"<div class='overview-text'>{meta['overview']}</div>"
        )

    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


# ── 메인 애플리케이션 ────────────────────────────────────────
def main() -> None:
    st.set_page_config(page_title="영화 추천 지식 그래프", page_icon="🎬", layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)

    st.markdown(
        "<h1 style='color:#ffffff;font-size:2rem;font-weight:900;margin-bottom:2px;'>"
        "🎬 그래프 기반 영화 추천 시스템</h1>"
        "<p style='color:#5a6a8a;font-size:0.93rem;margin-top:0;'>"
        "NetworkX 지식 그래프 + ChatGPT로 영화를 추천하고 근거를 설명합니다.</p>",
        unsafe_allow_html=True,
    )

    # ── 사이드바: 초기화 & 유저 선택 ────────────────────────
    with st.sidebar:
        with st.spinner("🔧 데이터 로드 및 그래프 구축 중…"):
            df, G, users_data = _initialize()

        st.markdown(
            "<p style='color:#6b7fa8;font-size:0.8rem;font-weight:700;"
            "text-transform:uppercase;letter-spacing:0.1em;margin-bottom:6px;'>유저 선택</p>",
            unsafe_allow_html=True,
        )
        selected_uid = st.selectbox(
            "유저를 선택하세요",
            options=list(users_data.keys()),
            format_func=lambda uid: users_data[uid]["name"],
            label_visibility="collapsed",
        )
        st.markdown("<hr style='border-color:#2a2f3e;margin:16px 0;'>", unsafe_allow_html=True)
        st.markdown(
            f"<p style='color:#4a5a7a;font-size:0.82rem;line-height:1.7;'>"
            f"전체 데이터 <b style='color:#6b8cc4;'>{len(df):,}</b> 편<br>"
            f"그래프 노드 <b style='color:#6b8cc4;'>{G.number_of_nodes():,}</b> 개</p>",
            unsafe_allow_html=True,
        )

    # 선택된 유저의 기본 정보 추출
    user_name   = users_data[selected_uid]["name"]
    watched_ids = users_data[selected_uid]["watched"]

    # ── 섹션 1: 시청 기록 & 추천 목록 ───────────────────────
    col_left, col_right = st.columns([1, 1.6])

    with col_left:
        st.markdown(
            f"<p style='font-size:1.05rem;font-weight:700;color:#ccd9ff;margin-bottom:8px;'>"
            f"📺 {user_name}의 시청 기록</p>",
            unsafe_allow_html=True,
        )
        # 시청 영화 목록을 카탈로그에서 조회해 테이블로 표시한다.
        watched_df = (
            df[df["movieId"].isin(watched_ids)]
            [["original_title", "release_year", "genre_1", "director_1"]]
            .rename(columns={
                "original_title": "제목",
                "release_year":   "연도",
                "genre_1":        "장르",
                "director_1":     "감독",
            })
        )
        st.dataframe(watched_df, use_container_width=True, hide_index=True)

    with col_right:
        st.markdown(
            "<p style='font-size:1.05rem;font-weight:700;color:#ccd9ff;margin-bottom:8px;'>"
            "🎯 추천 영화 목록</p>",
            unsafe_allow_html=True,
        )
        recommendations = get_recommendations(G, selected_uid, users_data)

        if not recommendations:
            st.warning("추천 결과를 생성할 수 없습니다.")
            st.stop()

        # 추천 결과를 테이블로 표시한다.
        rec_table = pd.DataFrame([{
            "제목":      r["title"],
            "연도":      r["year"],
            "연결 점수": r["score"],
            "추천 근거": ", ".join(
                f"{p['via_name']}({TYPE_KR.get(p['via_type'], '')})"
                for p in r["paths"]
            ),
        } for r in recommendations])
        st.dataframe(rec_table, use_container_width=True, hide_index=True)

        rec_labels     = [f"{r['title']} ({r['year']})" for r in recommendations]
        selected_label = st.selectbox("✅ 상세 설명을 볼 영화를 선택하세요", rec_labels)
        selected_rec   = recommendations[rec_labels.index(selected_label)]

    st.markdown("<hr class='custom-divider'>", unsafe_allow_html=True)

    # ── 섹션 2: 추천 상세 ────────────────────────────────────
    st.markdown(
        f"<div class='rec-title-bar'>🔍 {selected_rec['title']} &nbsp;"
        f"<span style='font-size:0.9rem;color:#4a5a7a;font-weight:500;'>{selected_rec['year']}</span></div>",
        unsafe_allow_html=True,
    )

    # 선택한 추천 영화의 메타데이터 조회
    movie_id = selected_rec["movie_node"].replace("movie_", "")
    meta     = _get_movie_meta(df, movie_id)

    # 1) AI 추천 이유
    st.markdown("<div class='section-header section-ai'>💬 AI 추천 이유</div>", unsafe_allow_html=True)

    # LLM 호출 결과를 session_state에 캐싱한다. (유저·영화 조합별로 1회만 호출)
    cache_key = f"llm_{selected_uid}_{selected_rec['movie_node']}"
    if cache_key not in st.session_state:
        with st.spinner("ChatGPT가 추천 이유를 작성하는 중…"):
            try:
                st.session_state[cache_key] = generate_explanation(
                    user_name = user_name,
                    rec       = selected_rec,
                    overview  = meta.get("overview", ""),
                    api_key   = OPENAI_API_KEY,
                )
            except openai.AuthenticationError:
                st.session_state[cache_key] = "⚠️ API 키가 올바르지 않습니다. .env를 확인해주세요."
            except openai.RateLimitError:
                st.session_state[cache_key] = "⚠️ OpenAI 요청 한도를 초과했습니다. 잠시 후 다시 시도해주세요."
            except Exception as e:
                st.session_state[cache_key] = f"⚠️ 오류 발생: {e}"

    st.markdown(f"<div class='ai-card'>{st.session_state[cache_key]}</div>", unsafe_allow_html=True)
    st.markdown("<hr class='custom-divider'>", unsafe_allow_html=True)

    # 2) 영화 기본 정보
    st.markdown("<div class='section-header section-info'>🎞️ 영화 기본 정보</div>", unsafe_allow_html=True)
    _render_movie_meta(meta)
    st.markdown("<hr class='custom-divider'>", unsafe_allow_html=True)

    # 3) 추천 경로 그래프
    st.markdown("<div class='section-header section-graph'>🕸️ 추천 경로 그래프</div>", unsafe_allow_html=True)
    fig = visualize_subgraph(G, selected_uid, selected_rec["movie_node"], users_data)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.markdown(
        "<p class='graph-caption'>주황 엣지: 추천 영화와의 직접 연결 &nbsp;|&nbsp; "
        "노드 크기: 추천 영화 &gt; 유저 &gt; 시청 영화 &gt; 중간 노드</p>",
        unsafe_allow_html=True,
    )
    st.markdown("<hr class='custom-divider'>", unsafe_allow_html=True)

    # 4) 그래프 경로 기반 추천 근거
    st.markdown("<div class='section-header section-path'>🔗 그래프 경로 기반 추천 근거</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='path-card'>{format_path_text(user_name, selected_rec)}</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
