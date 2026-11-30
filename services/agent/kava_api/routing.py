KIND_MAP = {"사진": "photo", "차트": "chart", "문서": "document", "표": "table"}
NODE_ROUTER = "router"
NODE_TEXT = "text"
NODE_TEXT_TOOLS = "text_tools"
NODE_OCR_DOC = "ocr_doc"
NODE_OCR_NUM_ACC = "ocr_num_acc"
NODE_OCR_NUM_FAST = "ocr_num_fast"
NODE_OCR_MERGE = "ocr_merge"
# KLaVA-2가 이미지를 보고, 필요하면 도구(zoom_in 등)를 불러 답하는 노드. 사진, 문서, 표, 차트가 모두 이 노드로 간다
NODE_IMAGE = "image"
NODE_IMAGE_TOOLS = "image_tools"

# 같은 문구를 연속으로 사용하면 스트리밍 단계에서 한 번만 전달된다
PROGRESS_LABELS = {
    NODE_ROUTER: "이미지 종류를 확인하는 중",
    NODE_OCR_DOC: "이미지에서 글자를 읽는 중",
    NODE_OCR_NUM_ACC: "이미지에서 글자를 읽는 중",
    NODE_OCR_NUM_FAST: "이미지에서 글자를 읽는 중",
    NODE_OCR_MERGE: "이미지에서 글자를 읽는 중",
    NODE_TEXT: "답변을 작성하는 중",
    NODE_TEXT_TOOLS: "도구를 사용하는 중",
    NODE_IMAGE: "이미지를 보고 답변하는 중",
    NODE_IMAGE_TOOLS: "도구를 사용하는 중",
}

# 최종 답변을 만드는 노드만 화면에 텍스트를 보낸다
STREAMING_NODES = frozenset({NODE_TEXT, NODE_IMAGE})


def parse(ans: str) -> str:
    """라우터 응답을 네 종류 중 하나로 정규화한다."""
    a = (ans or "").replace(" ", "")
    if "차트" in a or "그래프" in a or "도표" in a:
        return "차트"
    if "표" in a or "테이블" in a:
        return "표"
    if "문서" in a or "서류" in a or "글" in a:
        return "문서"
    return "사진"

def to_img_kind(ans: str) -> str:
    return KIND_MAP[parse(ans)]

def get_task(img_kinds: list[str]) -> str:
    """이미지 종류 목록으로 이번 질문의 경로를 정한다. 문서나 표가 한 장이라도 있으면 OCR 을 붙이는 reading 이다."""
    if not img_kinds:
        return "text-only"
    if any(kind in ("document", "table") for kind in img_kinds):
        return "reading"
    return "natural"

def nodes_for_task(task_type: str, needs_ocr: bool = False) -> list[str]:
    """분류 결과와 OCR 상태에 맞는 다음 노드를 반환.

    텍스트 질문은 텍스트 노드로 간다. 이미지 질문은 이미지 노드로 가되, OCR 을 아직 돌리지 않은
    문서나 표 이미지가 있으면(needs_ocr) OCR 세 모드를 먼저 돌린다(합친 뒤 이미지 노드로 간다).
    """
    if task_type == "text-only":
        return [NODE_TEXT]
    if task_type == "reading" and needs_ocr:
        return [NODE_OCR_DOC, NODE_OCR_NUM_ACC, NODE_OCR_NUM_FAST]
    return [NODE_IMAGE]
