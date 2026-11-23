"""에이전트 도구: 학습 코드(kava.tooling)의 도구 정의와 실행 함수를 그대로 쓴다.

모델은 학습 때 본 도구 설명, 계산 방식(Decimal), 결과 문자열({"call_id","name","output"})을 그대로 받는다.
"""
import json
import logging
import tempfile
from pathlib import Path

from kava.tooling import PURE, TOOL_SCHEMAS, ToolContext, calculate, web_search

logger = logging.getLogger(__name__)

# 텍스트 질문에 주는 도구 묶음: 학습 때 자주 나온 계산 계열 5개와 web_search(K2)
TEXT_TOOL_NAMES = ("calculate", "date_calc", "statistics", "count_text", "convert_unit", "web_search")
TEXT_TOOLS = [tool for tool in TOOL_SCHEMAS if tool["function"]["name"] in TEXT_TOOL_NAMES]

# 질문 하나에서 부를 수 있는 도구 수(도구 평가와 같다). 넘긴 호출은 실행하지 않고 오류 결과를 돌려준다
MAX_TOOL_CALLS = 4

# 학습 데이터의 계산 실패 결과와 같은 문구
CALCULATE_FAILED = "계산할 수 없는 식입니다."

# web_search 는 검색 키 환경 변수(TAVILY_API_KEY)만 쓴다. 작업 폴더는 쓰지 않지만 ToolContext 에 필요하다
SEARCH_CONTEXT = ToolContext(work=Path(tempfile.gettempdir()))


def error_output(kind: str, message: str) -> dict:
    """도구 실패 결과. 학습 데이터의 계산 실패 결과({"error_kind", "message"})와 같은 모양이다."""
    return {"error_kind": kind, "message": message}


def limit_output() -> dict:
    """호출 한도를 넘긴 호출에 돌려줄 결과."""
    return error_output(
        "ToolCallLimit",
        f"이 질문에서는 도구를 {MAX_TOOL_CALLS}번까지 부를 수 있습니다. 지금까지 받은 결과로 답하세요.",
    )


def broken_call_output() -> dict:
    """JSON으로 읽을 수 없는 도구 호출에 돌려줄 결과."""
    return error_output(
        "JSONDecodeError",
        "도구 호출을 JSON으로 읽을 수 없습니다. 인자에는 계산식이 아닌 값을 JSON 형식으로 적어 다시 부르세요.",
    )


def schema_of(name: str) -> dict | None:
    """텍스트 도구 묶음에서 이름이 같은 도구 정의를 찾는다."""
    for tool in TEXT_TOOLS:
        if tool["function"]["name"] == name:
            return tool["function"]
    return None


def run_tool(name: str, arguments) -> dict:
    """도구 하나를 실행해 결과(output)를 돌려준다. 실패해도 예외 대신 오류 결과를 돌려준다."""
    schema = schema_of(name)
    if schema is None:
        return error_output("UnknownTool", f"{name} 도구는 이 질문에서 쓸 수 없습니다.")
    parameters = schema["parameters"]
    # 학습 실행기(kava.tooling.execute_tool)와 같은 인자 검사: 모르는 인자나 빠진 필수 인자는 실행하지 않는다
    if (not isinstance(arguments, dict)
            or set(arguments) - set(parameters["properties"])
            or set(parameters["required"]) - set(arguments)):
        return error_output("ValueError", "arguments do not match registered schema")

    if name == "calculate":
        try:
            return calculate(**arguments)
        except Exception as exc: # noqa: BLE001 - 계산 실패는 모델이 읽을 결과여야 한다
            return error_output(type(exc).__name__, CALCULATE_FAILED)

    if name in PURE:
        try:
            return PURE[name](**arguments)
        except (ValueError, TypeError) as exc:
            # 어긴 규칙을 그대로 알려 모델이 고쳐 부를 수 있게 한다
            return error_output(type(exc).__name__, str(exc))

    try:
        return web_search(SEARCH_CONTEXT, **arguments)
    except Exception as exc: # noqa: BLE001 - 검색 실패로 그래프를 멈추지 않고 모델에게 알린다
        logger.warning("web_search 실패: %s: %s", type(exc).__name__, exc)
        return error_output(type(exc).__name__, "검색하지 못했습니다.")


def error_of(content: str) -> tuple[str, str] | None:
    """도구 결과 문자열이 오류 결과면 (도구 이름, 오류 문구)를, 아니면 None을 돌려준다."""
    try:
        value = json.loads(content)
    except (TypeError, ValueError):
        return None
    if not isinstance(value, dict) or not isinstance(value.get("output"), dict):
        return None
    if "error_kind" not in value["output"]:
        return None
    return value.get("name", ""), value["output"].get("message", "")
