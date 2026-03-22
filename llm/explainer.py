# ============================================================
# llm/explainer.py - ChatGPT 추천 설명 생성
# ============================================================

import openai

from config import OPENAI_API_KEY, OPENAI_MODEL, TYPE_KR


def generate_explanation(
    user_name: str,
    rec      : dict,
    overview : str,
    api_key  : str = OPENAI_API_KEY,
    model    : str = OPENAI_MODEL,
) -> str:
    """
    OpenAI Chat API를 호출해 개인화된 영화 추천 설명을 생성한다.

    Args:
        user_name : 추천 대상 유저 이름
        rec       : get_recommendations() 반환값의 단일 항목
        overview  : 추천 영화의 줄거리 (최대 300자 전달)
        api_key   : OpenAI API 키 (.env 기본값 사용)
        model     : 사용할 모델 ID (.env 기본값: gpt-4o-mini)

    Returns:
        ChatGPT가 생성한 한국어 추천 설명 문자열

    Raises:
        openai.AuthenticationError : API 키 오류
        openai.RateLimitError      : 요청 한도 초과
    """
    client = openai.OpenAI(api_key=api_key)

    # 줄거리가 없으면 대체 문구를 사용한다.
    overview_snippet = overview[:300] if overview else "정보 없음"

    # 추천 경로를 "시청 영화 → 공통 항목(타입)" 형식으로 나열한다.
    connections = "\n".join(
        f"  - 시청 영화 \"{p['via_movie']}\" → "
        f"{TYPE_KR.get(p['via_type'], p['via_type'])} \"{p['via_name']}\""
        for p in rec["paths"]
    )

    prompt = f"""당신은 영화 추천 시스템의 AI 큐레이터입니다.
아래 정보를 바탕으로 추천 설명을 작성해주세요.

[입력 정보]
- 유저: {user_name}
- 추천 영화: "{rec['title']}" ({rec.get('year', '')})
- 추천 영화 소개: {overview_snippet}
- 추천 근거 (시청 이력과의 연결 고리):
{connections}

[작성 규칙]
1. 첫 문장: 위 연결 고리 중 가장 강력한 것(감독 > 배우 > 장르 순)을 중심으로, 유저의 시청 이력과 추천 영화의 공통점을 명확히 언급할 것.
2. 둘째 문장: 연결 고리가 여러 개라면 나머지도 자연스럽게 언급하며 추천 이유를 보강할 것. 하나라면 해당 공통점이 두 영화에서 어떻게 나타나는지 구체적으로 설명할 것.
3. 셋째 문장: 추천 영화만의 매력 포인트나 볼거리를 한 줄로 마무리할 것.
4. 전체 톤은 친근하고 자연스러운 한국어로 작성할 것."""

    response = client.chat.completions.create(
        model       = model,
        messages    = [{"role": "user", "content": prompt}],
        max_tokens  = 350,
        temperature = 0.75,
    )
    return response.choices[0].message.content.strip()
