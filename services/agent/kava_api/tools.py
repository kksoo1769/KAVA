"""에이전트 도구: 학습 코드(kava.tooling)의 도구 정의와 실행 함수를 그대로 쓴다.

모델은 학습 때 본 도구 설명, 계산 방식(Decimal), 결과 문자열({"call_id","name","output"})을 그대로 받는다.
"""
import json
import logging
import tempfile
from pathlib import Path

from kava.data.vlm import current_tool_schema, scale_tool_schema
from kava.eval.vlm_prompt import MAX_IMAGES
from kava.paths import REPO_ROOT
from kava.tooling import (
    PURE, TOOL_SCHEMAS, ToolContext, bbox_from_model, calculate, input_image_id, observation_text, web_search, zoom_in,
)

logger = logging.getLogger(__name__)

# 텍스트 질문에 주는 도구 묶음: 학습 때 자주 나온 계산 계열 5개와 web_search(K2)
TEXT_TOOL_NAMES = ("calculate", "date_calc", "statistics", "count_text", "convert_unit", "web_search")

# 이미지 질문에 주는 도구 묶음(K2)
IMAGE_TOOL_NAMES = ("zoom_in", "calculate", "web_search")


def training_format_tool(tool: dict) -> dict:
    """학습 로더(kava.data.vlm.row_tools)가 렌더한 것과 글자까지 같은 도구 정의(이미지, 텍스트 도구 공통).

    학습 행에는 도구 정의가 키 알파벳 순(description, name, parameters)으로 저장되어 있고, 로더는 그 위에서
    설명을 지금 문구로 바꾸고(current_tool_schema) zoom_in 좌표 설명을 0~1000 정수로 바꾼다(scale_tool_schema).
    그래서 정의를 키 순서대로 정렬한 사본을 만든 뒤 같은 두 함수를 거친다.
    """
    stored = json.loads(json.dumps(tool, sort_keys=True))
    return scale_tool_schema(current_tool_schema(stored))


# 2026-11-28: 서빙에서만 붙이던 zoom_in 장수 안내를 빼고 학습 형식 그대로 준다(학습 형식 비교 실험)
IMAGE_TOOLS = [training_format_tool(tool) for tool in TOOL_SCHEMAS if tool["function"]["name"] in IMAGE_TOOL_NAMES]
# 2026-11-29: 텍스트 도구도 학습 형식 그대로 준다(이미지 도구와 같은 변환)
TEXT_TOOLS = [training_format_tool(tool) for tool in TOOL_SCHEMAS if tool["function"]["name"] in TEXT_TOOL_NAMES]

# zoom_in 확대본을 저장할 작업 폴더(runs/ 는 git에 올리지 않는다)
ZOOM_WORK_DIR = REPO_ROOT / "runs" / "zoom"

# zoom_in 이 허용하는 최대 넓이(원본 대비 비율). 학습 실행기는 0.7 을 넘는 상자를 거절하지만, 서빙에서는 끈다.
# 2026-11-24 경로 비교 실험에서 넓이 오류를 받은 34턴 가운데 더 작은 상자로 다시 성공한 턴이 2턴뿐이었고,
# 나머지는 같은 오류를 되풀이하거나 확대 없이 답했기 때문이다(학습 데이터에는 이 오류를 받는 예시가 없다)
MAX_ZOOM_AREA = 1.0

# 질문 하나에서 부를 수 있는 도구 수. 넘긴 호출은 실행하지 않고 오류 결과를 돌려준다.
# 학습 데이터에서 질문 하나당 호출이 가장 많은 행이 6번이다(마지막 SFT 패치 13,524행, 2단계 지시 학습 17,244행 모두).
# 학습 때 본 범위는 모두 허용한다(4번 이하가 99.9%).
# 한도 오류를 받은 뒤의 답은 도구 정의 없이 만든다(graph.answer_without_tools)
MAX_TOOL_CALLS = 6
LIMIT_ERROR_KIND = "ToolCallLimit"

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
        LIMIT_ERROR_KIND,
        f"이 질문에서는 도구를 {MAX_TOOL_CALLS}번까지 부를 수 있습니다. 지금까지 받은 결과로 답하세요.",
    )


def image_limit_output() -> dict:
    """이미지 수 한도(입력 이미지와 확대본 합계)를 넘는 zoom_in 호출에 돌려줄 결과."""
    return error_output(
        "ImageLimit",
        f"이 질문에는 입력 이미지와 확대본을 합쳐 이미지를 {MAX_IMAGES}장까지만 넣을 수 있어 더 확대할 수 없습니다. "
        "지금까지 본 이미지로 답하세요.",
    )


def broken_call_output() -> dict:
    """JSON으로 읽을 수 없는 도구 호출에 돌려줄 결과."""
    return error_output(
        "JSONDecodeError",
        "도구 호출을 JSON으로 읽을 수 없습니다. 인자에는 계산식이 아닌 값을 JSON 형식으로 적어 다시 부르세요.",
    )


def schema_of(name: str, tools: list[dict]) -> dict | None:
    """도구 묶음에서 이름이 같은 도구 정의를 찾는다."""
    for tool in tools:
        if tool["function"]["name"] == name:
            return tool["function"]
    return None


def run_zoom_in(arguments: dict, img_paths: list[str]) -> dict:
    """모델이 낸 0~1000 좌표로 입력 이미지를 확대한다. 결과에는 확대본 경로(crop_path)가 들어 있다.

    입력 이미지가 여러 장이면 모델이 image 인자로 몇 번째 이미지(1부터)인지 고른다. 없으면 첫 번째 이미지다.

    잘못된 좌표는 실행하지 않고 어긴 규칙을 알린다(R1). 학습 실행기의 규칙(kava.tooling.zoom_box)을 그대로 쓰되
    넓이 제한만 끄고(MAX_ZOOM_AREA), 문구의 좌표 범위만 모델이 쓰는 0~1000으로 바꾼다.
    """
    bbox = arguments["bbox"]
    try:
        ratio = bbox_from_model(bbox)
        # 학습 실행기와 같은 등록 이름: 첫 번째 이미지는 "image", 두 번째부터 "image_2", "image_3"
        images = {input_image_id(number): path for number, path in enumerate(img_paths, start=1)}
        context = ToolContext(work=ZOOM_WORK_DIR, images=images)
        output = zoom_in(context, ratio, arguments.get("image", 1), max_area=MAX_ZOOM_AREA)
    except (ValueError, OSError) as exc:
        return error_output(type(exc).__name__, str(exc).replace("[0,1]", "[0,1000]"))
    # 학습 로더(kava.data.vlm.scale_boxes)처럼 결과의 bbox 도 모델이 쓰는 0~1000 정수로 보여 준다
    return {**output, "bbox": [int(round(value)) for value in bbox]}


def run_tool(name: str, arguments, tools: list[dict] = TEXT_TOOLS, img_paths: list[str] | None = None) -> dict:
    """도구 하나를 실행해 결과(output)를 돌려준다. 실패해도 예외 대신 오류 결과를 돌려준다.

    tools 는 이번 질문에 준 도구 묶음이고, img_paths 는 zoom_in 이 확대할 수 있는 입력 이미지들이다.
    """
    schema = schema_of(name, tools)
    if schema is None:
        return error_output("UnknownTool", f"{name} 도구는 이 질문에서 쓸 수 없습니다.")
    parameters = schema["parameters"]
    # 학습 실행기(kava.tooling.execute_tool)와 같은 인자 검사: 모르는 인자나 빠진 필수 인자는 실행하지 않는다
    if (not isinstance(arguments, dict)
            or set(arguments) - set(parameters["properties"])
            or set(parameters["required"]) - set(arguments)):
        return error_output("ValueError", "arguments do not match registered schema")

    if name == "zoom_in":
        return run_zoom_in(arguments, img_paths or [])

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


def result_text(name: str, call_id: str, output: dict) -> str:
    """모델에게 보낼 도구 결과 문자열.

    성공 결과는 학습 형식(kava.tooling.observation_text)을 그대로 쓴다. observation_text 는 zoom_in 결과에서
    bbox, image, width, height 만 남기므로 오류 결과에 쓰면 오류 문구가 지워진다. 그래서 오류 결과는 거르지 않고
    같은 모양({"call_id","name","output"}, 키 정렬, 공백 없는 JSON)으로 쓴다.
    """
    if "error_kind" not in output:
        return observation_text(name, call_id, output)
    return json.dumps({"call_id": call_id, "name": name, "output": output},
                      ensure_ascii=False, sort_keys=True, separators=(",", ":"))


# 화면의 생각 과정에 보여 줄 도구 결과 글의 최대 길이. 검색 결과처럼 긴 결과는 뒤를 자른다
MAX_DISPLAY_RESULT = 3000


def display_result(content: str) -> str:
    """도구 결과 문자열(result_text)에서 화면에 보여 줄 글을 만든다.

    결과 문자열은 {"call_id", "name", "output"} 모양의 JSON 이라, 사람이 읽을 output 만 줄을 나눠 보여 준다.
    """
    try:
        output = json.loads(content)["output"]
        text = json.dumps(output, ensure_ascii=False, indent=2)
    except (TypeError, ValueError, KeyError):
        text = str(content) # JSON 이 아니면 그대로 보여 준다
    if len(text) > MAX_DISPLAY_RESULT:
        text = text[:MAX_DISPLAY_RESULT] + "\n...(이하 생략)"
    return text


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


def error_kind_of(content: str) -> str | None:
    """도구 결과 문자열이 오류 결과면 오류 종류(error_kind, 예: "ToolCallLimit")를, 아니면 None을 돌려준다."""
    try:
        value = json.loads(content)
    except (TypeError, ValueError):
        return None
    if not isinstance(value, dict) or not isinstance(value.get("output"), dict):
        return None
    return value["output"].get("error_kind")
