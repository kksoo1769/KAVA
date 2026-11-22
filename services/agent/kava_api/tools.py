import os
import re

from langchain_core.tools import tool
from simpleeval import simple_eval
from tavily import TavilyClient

POW_RE = re.compile(r"(?<![\^*])\^(?!\^)")

@tool
def calculate(expression: str) -> str:
    """산술 수식을 계산. 평균의 합계는 괄호로 묶고 단위 변환식은 직접 작성한다."""
    expr = POW_RE.sub("**", expression) # 캐럿을 거듭제곱 연산자로 바꾼다
    try:
        return simple_eval(expr)
    except Exception as e: # noqa: BLE001 - 도구 실패는 모델이 읽고 다시 시도할 문자열이어야 한다
        return f'산술 계산 실패: {e}'

@tool
def web_search(query: str) -> str:
    """최신 정보나 외부 사실을 검색해 요약과 출처 URL을 반환.

    query에는 한국어 또는 영어 검색어를 입력한다. 이미지 판독과 계산에는 사용하지 않는다.
    """
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        return "웹 검색 실패: TAVILY_API_KEY 환경변수가 설정되지 않았습니다."
    try:
        res = TavilyClient(api_key=api_key).search(query, max_results=3, include_answer=True)
    except Exception as e: # noqa: BLE001 - 검색 실패로 그래프를 죽이지 않고 모델에게 알린다
        return f"웹 검색 실패: {e}"

    parts = []
    if res.get("answer"):
        parts.append(f"[요약] {res['answer']}")
    hits = res.get("results", [])
    if not hits and not parts:
        return f"'{query}'에 대한 웹 검색 결과가 없습니다."
    for i, h in enumerate(hits, start=1):
        parts.append(f"[{i}] {h.get('title', '')}\n{h.get('content', '')}\n출처: {h.get('url', '')}")
    return "\n\n".join(parts)
