import copy
import re

NUMBER_PATTERN = (
    r"[+−-]?"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)"
    r"(?:\.\d+)?"
)

UNIT_PATTERN = (
    r"(?:"
    r"%|‰|퍼센트|"
    r"㎍|µg|mg|㎎|g|kg|㎏|그램|킬로그램|톤|"
    r"mL|ml|㎖|L|ℓ|밀리리터|리터|"
    r"mm|cm|km|m|㎡|㎥|"
    r"℃|℉|°C|°F|"
    r"원|만원|억원|"
    r"개|명|건|회|"
    r"kWh|kW|MW|"
    r"km/h|m/s|km/h²|m/s²"
    r")"
)

QUANTITY_RE = re.compile(
    rf"^\s*"
    rf"(?P<prefix>[₩$€£¥]?\s*)"
    rf"(?P<number>{NUMBER_PATTERN})"
    rf"\s*(?P<unit>{UNIT_PATTERN})?"
    rf"\s*$",
    re.IGNORECASE,
)


def is_numeric(text: str) -> bool:
    return bool(text and any(char.isdigit() for char in text) and QUANTITY_RE.fullmatch(text))

def digit_count(text: str) -> int:
    return sum(char.isdigit() for char in text)

def round_coords(node):
    if isinstance(node, dict):
        for k, v in node.items():
            if k == "bbox" and isinstance(v, list):
                node[k] = [round(float(elem), 2) for elem in v]
            elif k == "polygon" and isinstance(v, list):
                node[k] = [[round(float(elem), 2) for elem in point] for point in v]
            else:
                round_coords(v)
    elif isinstance(node, list):
        for item in node:
            round_coords(item)

def lines_inside(lines: list[dict], bbox: list[float]) -> list[dict]:
    x1, y1, x2, y2 = bbox
    matched = []
    for line in lines:
        lx1, ly1, lx2, ly2 = line["bbox"]
        cx, cy = (lx1 + lx2) / 2, (ly1 + ly2) / 2
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            matched.append(line)
    return sorted(matched, key=lambda x: (x["bbox"][1], x["bbox"][0])) # 위: 아래, 왼: 오 정렬

def restore_decimal_zero(row: list[dict]) -> None:
    def number_part(cell: dict) -> str | None:
        match = QUANTITY_RE.fullmatch(cell["text"] or "")
        return match.group("number") if match else None

    peer_count = sum(
        bool(number and re.fullmatch(r"\d+\.0", number))
        for cell in row
        if (number := number_part(cell)) is not None
    )
    if peer_count < 3:
        return

    for cell in row:
        text = cell["text"]
        match = QUANTITY_RE.fullmatch(text or "")
        if not match:
            continue

        number = match.group("number")
        if re.fullmatch(r"\d{2,}", number) and number.endswith("0"):
            corrected = number[:-1] + ".0"
            cell["text"] = (
                text[:match.start("number")]
                + corrected
                + text[match.end("number"):]
            )
            cell["source"] = "row-consensus"

def replace_number_preserving_unit(
    original: str,
    candidate: str,
) -> str | None:
    old = QUANTITY_RE.fullmatch(original or "")
    new = QUANTITY_RE.fullmatch(candidate or "")
    if not old or not new:
        return None

    old_number = old.group("number")
    new_number = new.group("number")
    if digit_count(old_number) != digit_count(new_number):
        return None

    return original[:old.start("number")] + new_number + original[old.end("number"):]

# 숫자 정밀 모드(영문 인식기)는 한글을 숫자로 바꿔 읽지만("2023년" 을 "20234"), 영문과 숫자만 있는 번호는 문서 모드보다 정확하다.
# 그래서 글 전체가 아니라 영문과 숫자로 된 덩어리 하나씩만 비교하고, 아래 두 경우에만 정밀 모드 덩어리로 바꾼다.
CHUNK_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9.,:\-+/~%]*[A-Za-z0-9]|[A-Za-z0-9]")
# 대문자나 숫자 묶음을 하이픈으로 이은 번호(예: IT-2023-001, 010-1234-5678)
CODE_RE = re.compile(r"^[A-Z0-9]+(?:-[A-Z0-9]+)+$")
# 쉼표 뒤에 숫자가 1~2개뿐인 수(예: 0,84). 천 단위 쉼표는 뒤에 숫자가 3개이므로 소수점을 쉼표로 잘못 읽은 것이다
DECIMAL_COMMA_RE = re.compile(r"^\d+,\d{1,2}$")


def is_better_chunk(document_chunk: str, accurate_chunk: str) -> bool:
    """문서 모드 덩어리를 같은 자리의 숫자 정밀 모드 덩어리로 바꿔도 되는지.

    1. 코드형 번호: 정밀 모드 쪽이 하이픈으로 이은 번호이고,
       문서 모드 쪽은 그 모양이 아니면서(+, :, 소문자 같은 이물질) 길이가 같고 다른 글자가 2개 이하이거나(1T+2023-001 을 IT-2023-001 로),
       하이픈을 빼면 두 덩어리가 같고 정밀 모드 쪽 하이픈이 더 많을 때(0101234-5678 을 010-1234-5678 로).
       문서 모드 쪽이 이미 번호 모양이면 바꾸지 않는다(02-1234-5678 을 3002234-5678 로 망치지 않도록).
    2. 소수점 쉼표: 문서 모드가 0,84 로, 정밀 모드가 0.84 로 읽었을 때.
    """
    if CODE_RE.fullmatch(accurate_chunk):
        if not CODE_RE.fullmatch(document_chunk) and len(document_chunk) == len(accurate_chunk):
            different = sum(a != b for a, b in zip(document_chunk, accurate_chunk))
            if different <= 2:
                return True
        if document_chunk.replace("-", "") == accurate_chunk.replace("-", "") and accurate_chunk.count("-") > document_chunk.count("-"):
            return True
    if DECIMAL_COMMA_RE.fullmatch(document_chunk) and accurate_chunk == document_chunk.replace(",", "."):
        return True
    return False


def fix_chunks(text: str, accurate_lines: list[dict]) -> str:
    """글 속 영문과 숫자 덩어리를 같은 자리의 정밀 모드 덩어리로 바로잡은 글(바꿀 것이 없으면 그대로)."""
    accurate_chunks = [m.group() for line in accurate_lines for m in CHUNK_RE.finditer(line["text"])]
    # 뒤에서부터 바꿔야 앞 덩어리의 위치가 어긋나지 않는다
    for match in reversed(list(CHUNK_RE.finditer(text))):
        for accurate_chunk in accurate_chunks:
            if accurate_chunk != match.group() and is_better_chunk(match.group(), accurate_chunk):
                text = text[:match.start()] + accurate_chunk + text[match.end():]
                break
    return text


def fix_block_chunks(block: dict, accurate_lines: list[dict]) -> None:
    """제목, 문단, 목록 항목, 표 칸의 글에서 번호와 소수를 정밀 모드 결과로 바로잡는다(block 을 고친다).

    위치(bbox)가 없는 글은 같은 자리의 정밀 모드 결과를 찾을 수 없으니 그대로 둔다.
    """
    if block.get("type") == "table" and block.get("table"):
        for row in block["table"]["rows"]:
            for cell in row:
                if cell.get("text") and cell.get("bbox"):
                    fixed = fix_chunks(cell["text"], lines_inside(accurate_lines, cell["bbox"]))
                    if fixed != cell["text"]:
                        cell["text"] = fixed
                        cell["source"] = "numeric-accurate"
    elif block.get("type") == "list" and block.get("list"):
        for item in block["list"]["items"]:
            if item.get("text") and item.get("bbox"):
                item["text"] = fix_chunks(item["text"], lines_inside(accurate_lines, item["bbox"]))
    elif block.get("text") and block.get("bbox"):
        block["text"] = fix_chunks(block["text"], lines_inside(accurate_lines, block["bbox"]))


def merge_ocr_results(
    document_result: dict,
    accurate_result: dict,
    fast_result: dict
) -> dict:
    result = copy.deepcopy(document_result)
    document = result.get("document", {})
    document_lines = document.get("lines", [])
    accurate_lines = accurate_result.get("lines", [])
    fast_lines = fast_result.get("lines", [])

    for block in document.get("blocks", []):
        if block.get("type") != "table" or not block.get("table"):
            continue

        for row in block["table"]["rows"]:
            for cell in row:
                if not cell["text"]: # 표 구조는 잡았지만 셀 내의 문자열은 인식하지 못한 경우
                    matches = lines_inside(document_lines, cell["bbox"])
                    if matches:
                        cell["text"] = " ".join(x["text"] for x in matches)
                        cell["source"] = "document-line"
                        cell["confidence"] = max(x["confidence"] for x in matches)

                accurate = [line for line in lines_inside(accurate_lines, cell["bbox"]) if is_numeric(line["text"])]
                if accurate:
                    candidate = max(accurate, key=lambda line: line.get("confidence", 0))
                    corrected = replace_number_preserving_unit(cell["text"], candidate["text"])
                    if corrected is not None:
                        cell["text"] = corrected
                        cell["source"] = "numeric-accurate"
                        cell["confidence"] = candidate["confidence"]

                # 여전히 빈 셀만 fast 결과로 채우기
                if not cell["text"]:
                    fast = [line for line in lines_inside(fast_lines, cell["bbox"]) if is_numeric(line["text"])]
                    if fast:
                        candidate = max(fast, key=lambda line: line.get("confidence", 0))
                        cell["text"] = candidate["text"]
                        cell["source"] = "numeric-fast"
                        cell["confidence"] = candidate["confidence"]
            restore_decimal_zero(row)

    for block in document.get("blocks", []):
        fix_block_chunks(block, accurate_lines)

    round_coords(result) # KLaVA는 소숫점 둘째 자리까지 표시되는 정규화 bbox로 학습되었으니 이에 맞춤.
    result["engine"] = "apple-vision-hybrid"
    result["mode"] = "hybrid"
    return result

# 표는 마크다운 표로 적는다. 2026-11-26 표 문항 비교에서 칸을 탭으로 구분하던 예전 방식보다
# 서술형과 멀티 턴 모두 조금 앞섰다(객관식은 같았다)


def cell_text(cell: dict) -> str:
    """표 칸의 글자. 읽지 못한 칸은 [미인식]으로 둔다."""
    return cell["text"] or "[미인식]"


def markdown_table(rows: list[list[dict]]) -> str:
    """OCR 표를 마크다운 표로 적는다. 첫 줄을 머리글로 쓰고, 칸 수가 모자란 줄은 빈칸으로 채운다."""
    width = max(len(row) for row in rows)
    lines = []
    for n, row in enumerate(rows):
        texts = [" ".join(cell_text(cell).split()).replace("|", "\\|") for cell in row]
        texts += [""] * (width - len(texts))
        lines.append("| " + " | ".join(texts) + " |")
        if n == 0:
            lines.append("|" + "---|" * width)
    return "\n".join(lines)


def render_ocr(result: dict, max_chars: int = 4096) -> str:
    rendered: list[str]  = []
    used = 0

    def _append(text: str) -> bool:
        nonlocal used
        extra = len(text) + (2 if rendered else 0)
        if used + extra > max_chars:
            return False

        rendered.append(text)
        used += extra
        return True

    document = result.get("document", {})
    for block in document.get("blocks", []):
        block_type = block.get("type")
        if block_type == "title" and block.get("text"):
            _append("[제목]\n" + block["text"])
        elif block_type == "paragraph" and block.get("text"):
            _append("[문단]\n" + block["text"])
        elif block_type == "list" and block.get("list"):
            lines = [f'{x["marker"]} {x["text"]}' for x in block["list"]["items"]]
            _append("[목록]\n" + "\n".join(lines))
        elif block_type == "table" and block.get("table"):
            rows = block["table"]["rows"]
            _append("[표]\n" + markdown_table(rows))

    if not rendered:
        _append(document.get("transcript", "")[:max_chars])
    return "\n\n".join(rendered).strip()
