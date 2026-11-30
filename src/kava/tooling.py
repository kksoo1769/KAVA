"""Host-owned tools and execution receipts for KLaVA tool-use training.

No service is contacted on import. Image IDs resolve through a host allowlist;
model-generated paths, credentials and executable code are never accepted.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field
import datetime
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction
import hashlib
import json
import math
import os
import re
from pathlib import Path
import time
from typing import Callable
import unicodedata
from urllib.request import Request, urlopen


class ToolUnavailable(RuntimeError):
    pass


def _schema(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required,
                       "additionalProperties": False}}}


# Units convert_unit accepts, by dimension, as exact factors to the dimension's base unit (temperature is affine).
# 평 = 400/121 m² and 돈 = 3.75 g are the Korean legal definitions; US customary volumes.
UNITS = {
    "length": {"mm": "0.001", "cm": "0.01", "m": "1", "km": "1000", "in": "0.0254", "ft": "0.3048", "yd": "0.9144",
               "mi": "1609.344", "nmi": "1852"},
    "area": {"mm2": "0.000001", "cm2": "0.0001", "m2": "1", "km2": "1000000", "a": "100", "ha": "10000",
             "in2": "0.00064516", "ft2": "0.09290304", "yd2": "0.83612736", "acre": "4046.8564224",
             "mi2": "2589988.110336", "평": "400/121"},
    "mass": {"mg": "0.000001", "g": "0.001", "kg": "1", "t": "1000", "oz": "0.028349523125", "lb": "0.45359237",
             "돈": "0.00375"},
    "volume": {"mL": "0.001", "L": "1", "cm3": "0.001", "m3": "1000", "fl_oz": "0.0295735295625",
               "cup": "0.2365882365", "pt": "0.473176473", "qt": "0.946352946", "gal": "3.785411784"},
    "speed": {"m/s": "1", "km/h": "5/18", "mph": "0.44704", "knot": "463/900"},
    "time": {"s": "1", "min": "60", "h": "3600", "day": "86400", "week": "604800"},
    "temperature": {"C": None, "F": None, "K": None},
}
UNIT_NAMES = [u for units in UNITS.values() for u in units]
STATISTICS = ["count", "sum", "mean", "median", "min", "max", "range", "stdev_sample", "stdev_population", "sorted"]

TOOL_SCHEMAS = [
    # Descriptions say what each tool does whatever the input is (text or image): the loader
    # applies the current wording to every row (vlm.current_tool_schema), so training and inference read the same text.
    _schema("calculate", "사칙연산, 나머지, 정수 거듭제곱으로 이루어진 수식을 정확히 계산한다.",
        {"expression": {"type": "string"}}, ["expression"]),
    _schema("web_search", "외부 정보를 검색하고 실제 검색 결과와 출처 URL을 반환한다. 주어진 글이나 이미지에서 확인할 수 있는 내용과 "
        "계산에는 사용하지 않는다.", {"query": {"type": "string"}}, ["query"]),
    # Any image kind: photos as well as documents, tables and charts.
    _schema("zoom_in", "원본 이미지에서 bbox 영역을 잘라 확대한 새 이미지를 돌려받는다. 작거나 멀리 있는 물체의 세부, 작은 글자, "
        "표 셀, 차트 축과 범례처럼 원본에서 잘 보이지 않는 부분을 직접 다시 볼 때 쓴다. bbox는 원본 기준 [x1, y1, x2, y2] "
        "비율(0~1)이며 대상과 함께 판단에 필요한 주변 맥락(기준 물체, 행·열 제목, 범례)을 포함한다. "
        "입력 이미지가 여러 장이면 image에 몇 번째 이미지인지(1부터) 적는다.",
        {"bbox": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
         "image": {"type": "integer", "minimum": 1, "maximum": 3}}, ["bbox"]),
    _schema("date_calc", "양력 날짜를 계산한다. days_between은 date부터 end_date까지 며칠인지(end_date가 앞이면 음수), add_days는 "
        "date에서 days일 뒤(음수면 앞)의 날짜와 요일, weekday는 date의 요일을 돌려준다. 날짜는 YYYY-MM-DD 형식이다.",
        {"operation": {"type": "string", "enum": ["days_between", "add_days", "weekday"]}, "date": {"type": "string"},
         "end_date": {"type": "string"}, "days": {"type": "integer"}}, ["operation", "date"]),
    _schema("statistics", "수치 목록의 통계를 계산한다. measures로 개수, 합계, 평균, 중앙값, 최솟값, 최댓값, 범위, "
        "표준편차(표본·모집단), 오름차순 정렬 가운데 필요한 것을 고른다.",
        {"values": {"type": "array", "items": {"type": "number"}, "minItems": 1, "maxItems": 200},
         "measures": {"type": "array", "items": {"type": "string", "enum": STATISTICS}, "minItems": 1}},
        ["values", "measures"]),
    _schema("count_text", "주어진 글의 글자 수(공백 포함·공백 제외), 단어 수, 줄 수를 센다.",
        {"text": {"type": "string"}}, ["text"]),
    _schema("convert_unit", "길이, 넓이, 무게, 부피, 속도, 시간, 온도 단위를 고정된 환산 계수로 변환한다. 평은 400/121㎡, 돈은 3.75g, "
        "부피의 fl_oz·cup·pt·qt·gal은 미국 단위이다.",
        {"value": {"type": "number"}, "from_unit": {"type": "string", "enum": UNIT_NAMES},
         "to_unit": {"type": "string", "enum": UNIT_NAMES}}, ["value", "from_unit", "to_unit"]),
]
# Pure, deterministic tools: their arguments are checked and their result computed before any receipt exists, so a
# refused call leaves no receipt and goes back to its writer (like a zoom_in with a bad bbox).
LOCAL_TOOLS = {"calculate", "zoom_in", "date_calc", "statistics", "count_text", "convert_unit"}
PURE_TOOLS = {"date_calc", "statistics", "count_text", "convert_unit"}

# 결과가 이미지인 도구. 결과 턴은 텍스트 요약과 함께 확대본을 시각 입력으로 다시 제공한다.
IMAGE_RESULT_TOOLS = {"zoom_in"}
# zoom_in이 허용하는 최소 영역(원본 대비 각 변 비율). 너무 작은 영역은 픽셀만 늘린 흐린 이미지가 된다.
MIN_ZOOM_SIDE = 0.03
def _encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def calculate(expression: str):
    if not isinstance(expression, str) or not 0 < len(expression) <= 256:
        raise ValueError("expression must contain 1..256 characters")
    expression = expression.replace("^", "**")
    tree = ast.parse(expression, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("expression too complex")
    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            text = ast.get_source_segment(expression, node)
            if not text or len(text) > 64:
                raise ValueError("number too long")
            value = Decimal(text)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = evaluate(node.operand)
            if isinstance(node.op, ast.USub):
                value = -value
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Mod, ast.Pow)):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow):
                if right != int(right) or abs(right) > 12:
                    raise ValueError("exponent must be an integer in [-12,12]")
                value = left ** int(right)
            elif isinstance(node.op, ast.Add): value = left + right
            elif isinstance(node.op, ast.Sub): value = left - right
            elif isinstance(node.op, ast.Mult): value = left * right
            elif isinstance(node.op, ast.Div): value = left / right
            else: value = left % right
        else:
            raise ValueError("only numeric arithmetic is supported")
        if not value.is_finite() or abs(value) > Decimal('1e100') or value.adjusted() < -100:
            raise ValueError("result out of range")
        return value
    with localcontext() as ctx:
        ctx.prec = 48
        value = evaluate(tree.body)
    result = format(value, 'f')
    if '.' in result:
        result = result.rstrip('0').rstrip('.')
    return {"expression": expression, "result": result}


def _number(value):
    """A tool result number: exact digits, rounded half-even to 12 decimal places, trailing zeros removed."""
    with localcontext() as ctx:
        ctx.prec = 80
        value = Decimal(value)
        if value % 1:
            value = value.quantize(Decimal("1e-12"), rounding=ROUND_HALF_EVEN)
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _decimal(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("values must be finite numbers")
    result = Decimal(str(value))
    if abs(result) > Decimal("1e15"):
        raise ValueError("value out of range (|value| <= 1e15)")
    return result


WEEKDAYS = ("월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일")
WEEKDAYS_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _date(text, name):
    if not isinstance(text, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        raise ValueError(f"{name} must be a date written YYYY-MM-DD")
    try:
        return datetime.date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"{name} is not a valid calendar date (YYYY-MM-DD)") from exc


def _weekday(day):
    return {"weekday": WEEKDAYS[day.weekday()], "weekday_en": WEEKDAYS_EN[day.weekday()]}


def date_calc(operation, date, end_date=None, days=None):
    start = _date(date, "date")
    if operation == "days_between":
        if end_date is None or days is not None:
            raise ValueError("days_between takes date and end_date only")
        end = _date(end_date, "end_date")
        return {"operation": operation, "date": date, "end_date": end_date, "days": (end - start).days}
    if operation == "add_days":
        if type(days) is not int or end_date is not None:
            raise ValueError("add_days takes date and an integer days only")
        try:
            result = start + datetime.timedelta(days=days)
        except OverflowError as exc:
            raise ValueError("the resulting date is outside years 1-9999") from exc
        return {"operation": operation, "date": date, "days": days, "result": result.isoformat(), **_weekday(result)}
    if operation == "weekday":
        if end_date is not None or days is not None:
            raise ValueError("weekday takes date only")
        return {"operation": operation, "date": date, **_weekday(start)}
    raise ValueError("operation must be days_between, add_days or weekday")


def statistics(values, measures):
    if not isinstance(values, list) or not 1 <= len(values) <= 200:
        raise ValueError("values must list 1..200 numbers")
    if not isinstance(measures, list) or not measures or any(m not in STATISTICS for m in measures) \
            or len(set(measures)) != len(measures):
        raise ValueError("measures must list distinct names from: " + ", ".join(STATISTICS))
    numbers = [_decimal(v) for v in values]
    ordered = sorted(numbers)
    n = len(numbers)
    out = {}  # the values are in the call's arguments; the result holds only the requested measures
    with localcontext() as ctx:
        ctx.prec = 48
        total = sum(numbers, Decimal(0))
        mean = total / n
        squares = sum(((v - mean) ** 2 for v in numbers), Decimal(0))
        for measure in measures:
            if measure == "count":
                out[measure] = n
            elif measure == "sum":
                out[measure] = _number(total)
            elif measure == "mean":
                out[measure] = _number(mean)
            elif measure == "median":
                middle = n // 2
                out[measure] = _number(ordered[middle] if n % 2 else (ordered[middle - 1] + ordered[middle]) / 2)
            elif measure == "min":
                out[measure] = _number(ordered[0])
            elif measure == "max":
                out[measure] = _number(ordered[-1])
            elif measure == "range":
                out[measure] = _number(ordered[-1] - ordered[0])
            elif measure == "stdev_sample":
                if n < 2:
                    raise ValueError("stdev_sample needs at least two values")
                out[measure] = _number((squares / (n - 1)).sqrt())
            elif measure == "stdev_population":
                out[measure] = _number((squares / n).sqrt())
            elif measure == "sorted":
                out[measure] = [_number(v) for v in ordered]
    return out


def count_text(text):
    if not isinstance(text, str) or not 0 < len(text) <= 20000:
        raise ValueError("text must contain 1..20000 characters")
    text = unicodedata.normalize("NFC", text)
    return {"characters": len(text), "characters_without_spaces": sum(1 for c in text if not c.isspace()),
            "words": len(text.split()), "lines": len(text.splitlines()) or 1}


def _unit(name):
    for dimension, units in UNITS.items():
        if name in units:
            return dimension, units[name]
    raise ValueError("unknown unit: " + str(name))


def convert_unit(value, from_unit, to_unit):
    number = _decimal(value)
    source, factor_from = _unit(from_unit)
    target, factor_to = _unit(to_unit)
    if source != target:
        raise ValueError(f"cannot convert {source} ({from_unit}) to {target} ({to_unit})")
    exact = Fraction(str(number))
    if source == "temperature":
        kelvin = {"C": exact + Fraction("273.15"), "F": (exact - 32) * Fraction(5, 9) + Fraction("273.15"), "K": exact}[from_unit]
        if kelvin < 0:
            raise ValueError("temperature below absolute zero")
        result = {"C": kelvin - Fraction("273.15"), "F": (kelvin - Fraction("273.15")) * Fraction(9, 5) + 32, "K": kelvin}[to_unit]
    else:
        result = exact * Fraction(factor_from) / Fraction(factor_to)
    with localcontext() as ctx:
        ctx.prec = 48
        decimal = Decimal(result.numerator) / Decimal(result.denominator)
    shown = _number(decimal)
    if shown == "0" and result != 0:
        raise ValueError("the result is too small to show at 12 decimal places; convert to a smaller unit")
    return {"value": _number(number), "from_unit": from_unit, "to_unit": to_unit, "result": shown}


PURE = {"date_calc": date_calc, "statistics": statistics, "count_text": count_text, "convert_unit": convert_unit}


@dataclass
class ToolContext:
    work: Path
    images: dict[str, str] = field(default_factory=dict)
    image_hashes: dict[str, str] = field(default_factory=dict)
    search_reader: Callable | None = None
    search_credential_env: str = "TAVILY_API_KEY"
    max_result_chars: int = 16000
    backend_identities: dict[str, dict] = field(default_factory=dict)

    def image(self, image_id):
        if image_id not in self.images:
            raise ValueError("image_id is not registered by the host")
        path = Path(self.images[image_id]).resolve(strict=True)
        actual = _hash(path)
        if self.image_hashes.get(image_id) and actual != self.image_hashes[image_id]:
            raise ValueError("immutable source image changed")
        return path, actual


MIN_ZOOM_PIXELS = 24
# 확대 이득은 면적에 반비례한다(NaFlex 패치 예산 고정). 거의 전체를 자르면 확대가 아니다.
MAX_ZOOM_AREA = 0.7
MAX_ZOOM_PIXELS = 4_000_000


def input_image_id(index):
    """zoom_in의 image 번호(1부터)를 호스트 등록 이름으로: 1 -> "image", 2 -> "image_2"."""
    if type(index) is not int or not 1 <= index <= 3:
        raise ValueError("image must be an input image number starting at 1")
    return "image" if index == 1 else f"image_{index}"


def zoom_box(context, bbox, image=1, max_area=MAX_ZOOM_AREA):
    """zoom_in 인자 검증: 실행 기록 전에 끝나므로 잘못된 bbox는 영수증 없이 즉시 거절된다.

    max_area 는 허용하는 최대 넓이(원본 대비 비율)다. 학습 데이터 합성은 기본값을 쓰고,
    서빙(services/agent)은 1.0 을 넘겨 넓이 제한을 끈다.
    """
    from PIL import Image
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in bbox):
        raise ValueError("bbox must be four finite normalized numbers")
    x1, y1, x2, y2 = bbox
    if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
        raise ValueError("bbox must be ordered and inside [0,1]")
    if x2 - x1 < MIN_ZOOM_SIDE or y2 - y1 < MIN_ZOOM_SIDE:
        raise ValueError("bbox is too small to zoom")
    if (x2 - x1) * (y2 - y1) > max_area:
        raise ValueError(f"bbox covers more than {max_area:.0%} of the image; zoom into the needed part only")
    source, sha = context.image(input_image_id(image))
    with Image.open(source) as opened:
        width, height = opened.size
    box = (math.floor(x1 * width), math.floor(y1 * height), math.ceil(x2 * width), math.ceil(y2 * height))
    if box[2] - box[0] < MIN_ZOOM_PIXELS or box[3] - box[1] < MIN_ZOOM_PIXELS:
        raise ValueError("bbox covers too few source pixels")
    return source, sha, box


def zoom_in(context, bbox, image=1, max_area=MAX_ZOOM_AREA):
    """입력 이미지(기본 첫 번째)의 bbox 영역 확대본. 배율은 비전 인코더의 NaFlex 패치 예산이 정하므로
    원본 픽셀 그대로 저장하고, 픽셀 예산을 넘으면 비율을 유지해 줄인다. max_area 는 zoom_box 와 같다."""
    from PIL import Image
    source, sha, box = zoom_box(context, bbox, image, max_area)
    identity = hashlib.sha256(_encode([sha, list(bbox), "zoom_in"]).encode()).hexdigest()  # sha identifies the image
    folder = Path(context.work) / 'crops'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (identity + '.png')
    with Image.open(source) as opened:
        crop = opened.crop(box).convert('RGB')
    if crop.width * crop.height > MAX_ZOOM_PIXELS:
        scale = math.sqrt(MAX_ZOOM_PIXELS / (crop.width * crop.height))
        crop = crop.resize((max(1, int(crop.width * scale)), max(1, int(crop.height * scale))), Image.Resampling.BICUBIC)
    # Stored pixels only, as the student's loader reads them: a colour profile is not carried over (a large one makes
    # the PNG unreadable under PIL's text-chunk limit).
    crop.save(target, icc_profile=None)
    return {"bbox": list(bbox), "image": image, "width": crop.width, "height": crop.height,
            "source_sha256": sha, "crop_path": str(target), "crop_sha256": _hash(target)}


def observation_text(name, call_id, output):
    """학습 대화에 들어갈 도구 결과 문자열. 호스트 경로와 해시는 학습 텍스트에 넣지 않는다."""
    if name in IMAGE_RESULT_TOOLS:
        output = {k: output[k] for k in ("bbox", "image", "width", "height") if k in output}
    elif name == "web_search" and isinstance(output, dict):
        # Host bookkeeping (cache reuse, observation time) is not part of what the student sees.
        output = {k: output[k] for k in ("query", "results") if k in output}
    return _encode({"name": name, "call_id": call_id, "output": output})


def observation_image(name, output):
    """결과 턴에 시각 입력으로 다시 넣을 확대본 경로(없으면 None)."""
    return output["crop_path"] if name in IMAGE_RESULT_TOOLS else None


def web_search(context, query):
    if not isinstance(query, str) or not 0 < len(query) <= 1000:
        raise ValueError("query must contain 1..1000 characters")
    if context.search_reader is not None:
        return context.search_reader(query)
    key = os.environ.get(context.search_credential_env)
    if not key:
        raise ToolUnavailable("search credential is missing")
    request = Request('https://api.tavily.com/search', data=json.dumps({
        'query': query, 'max_results': 3, 'include_answer': False,
        'search_depth': 'basic', 'auto_parameters': False, 'include_usage': True}).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key}, method='POST')
    with urlopen(request, timeout=30) as response:
        data = json.loads(response.read(1_000_001))
    return {'query': query, 'results': [{k: item.get(k) for k in ('title', 'url', 'content')}
                                      for item in data.get('results', [])[:3]]}


def execute_tool(context, name, arguments, call_id):
    specs = {t['function']['name']: t['function'] for t in TOOL_SCHEMAS}
    if name not in specs or not isinstance(arguments, dict) or not isinstance(call_id, str) or not call_id:
        raise ValueError("unknown tool, arguments or call ID")
    parameters = specs[name]['parameters']
    if set(arguments) - set(parameters['properties']) or set(parameters['required']) - set(arguments):
        raise ValueError("arguments do not match registered schema")
    if name == 'web_search' and context.search_reader is None and not os.environ.get(context.search_credential_env):
        raise ToolUnavailable("search credential is missing")
    if name == 'zoom_in':
        zoom_box(context, arguments['bbox'], arguments.get('image', 1))  # deterministic argument errors leave no receipt
    pure = PURE[name](**arguments) if name in PURE_TOOLS else None  # likewise: a refused call leaves no receipt
    source_hashes = {image_id: context.image(image_id)[1] for image_id in context.images}
    request = {'name': name, 'arguments': arguments, 'call_id': call_id, 'source_image_hashes': source_hashes,
               'backend': context.backend_identities.get(name)}
    fingerprint = hashlib.sha256(_encode(request).encode()).hexdigest()
    folder = Path(context.work) / 'receipts'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / (hashlib.sha256(call_id.encode()).hexdigest() + '.json')
    if target.exists():
        prior = json.loads(target.read_text())
        if prior['request_hash'] != fingerprint:
            raise ValueError("call ID reused with a different request")
        if prior['status'] != 'completed':
            raise ToolUnavailable("ambiguous tool execution requires reconciliation")
        return {**prior, 'receipt_path': str(target), 'receipt_sha256': _hash(target)}
    intent = {'request': request, 'request_hash': fingerprint, 'status': 'intent'}
    target.write_text(_encode(intent) + '\n')
    started = time.monotonic()
    try:
        if name == 'calculate':
            try:
                result = calculate(**arguments)
            except Exception as exc:
                # Local arithmetic failures are known outcomes, useful for recovery traces.
                result = {'error_kind': type(exc).__name__, 'message': '계산할 수 없는 식입니다.'}
        elif name in PURE_TOOLS:
            result = pure
        else:
            result = {'web_search': web_search, 'zoom_in': zoom_in}[name](context, **arguments)
        if len(_encode(result)) > context.max_result_chars:
            raise ValueError("tool result exceeds context budget")
        receipt = {**intent, 'status': 'completed', 'output': result, 'elapsed_seconds': time.monotonic()-started}
        temporary = target.with_suffix('.tmp')
        temporary.write_text(_encode(receipt) + '\n')
        temporary.replace(target)
        return {**receipt, 'receipt_path': str(target), 'receipt_sha256': _hash(target)}
    except Exception as exc:
        # Completion at a remote provider may be unknown; never silently replay.
        target.write_text(_encode({**intent, 'status': 'uncertain', 'error_kind': type(exc).__name__}) + '\n')
        raise


def verify_receipt(receipt, trusted_root):
    path = Path(receipt['receipt_path']).resolve(strict=True)
    if not path.is_relative_to(Path(trusted_root).resolve()) or _hash(path) != receipt['receipt_sha256']:
        raise ValueError("untrusted or changed tool receipt")
    saved = json.loads(path.read_text())
    request_hash = hashlib.sha256(_encode(saved['request']).encode()).hexdigest()
    if saved['status'] != 'completed' or request_hash != saved['request_hash']:
        raise ValueError("tool execution was not completed")
    if any(receipt.get(k) != saved.get(k) for k in saved):
        raise ValueError("receipt does not match its execution record")
    crop=saved.get('output',{})
    if isinstance(crop,dict) and crop.get('crop_path'):
        target=Path(crop['crop_path']).resolve(strict=True)
        if not target.is_relative_to(Path(trusted_root).resolve()) or _hash(target)!=crop.get('crop_sha256'):
            raise ValueError("untrusted or changed crop observation")
    return saved


def training_row_from_receipts(context, question, receipts, answer, think='', image_id=None):
    """Serialize actual observations. Answer authorship/review remain upstream."""
    names, turns = set(), [{'from': 'human', 'value': question}]
    for receipt in receipts:
        saved = verify_receipt(receipt, context.work)
        request = saved['request']
        names.add(request['name'])
        turns.append({'from': 'gpt', 'value': '', 'tool_calls': [{
            'id': request['call_id'], 'name': request['name'], 'arguments': request['arguments']}]})
        image = observation_image(request['name'], saved['output'])
        turns.append({'from': 'tool', 'name': request['name'], 'tool_call_id': request['call_id'],
                      'value': observation_text(request['name'], request['call_id'], saved['output']),
                      **({'image': image} if image else {})})
    turns.append({'from': 'gpt', 'value': answer, **({'think': think} if think else {})})
    row = {'tools': [t for t in TOOL_SCHEMAS if t['function']['name'] in names],
           'conversations': turns, 'tool_receipts': receipts}
    if image_id is not None:
        row['image'] = str(context.image(image_id)[0])
    return row


# 추론용 좌표 변환. 모델은 0~1000 정수 좌표로 학습한다(kava.data.vlm.BOX_SCALE).
# 실행기(zoom_box, zoom_in)의 내부 규약은 하네스와 같이 0~1 비율 그대로 둔다.
MODEL_BOX_SCALE = 1000


def bbox_from_model(bbox, scale=MODEL_BOX_SCALE):
    """모델이 낸 [x1, y1, x2, y2] 0~scale 좌표를 실행기 규약인 0~1 비율로 바꾼다.

    학습 좌표는 정수지만 실수도 받는다. bool과 범위 밖 값은 잘라 내지 않고 거절한다.
    순서와 최소 크기는 zoom_box가 검증한다.
    """
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4 or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in bbox):
        raise ValueError("bbox must be four finite numbers")
    if any(not 0 <= v <= scale for v in bbox):
        raise ValueError(f"model bbox must be inside [0,{scale}]")
    return [v / scale for v in bbox]
