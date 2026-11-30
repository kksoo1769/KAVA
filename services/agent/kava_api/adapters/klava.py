"""KLaVA 추론 서버 HTTP 클라이언트(8001 port). 에이전트는 라우터의 이미지 종류 분류(/generate)와 준비 상태 확인만 여기서 부른다.

답변 생성은 adapters/text.py 의 ChatKLaVA 가 /chat 으로 부른다.
"""
import json
import requests

from kava_api.adapters.screen import THINK_OVERFLOW_MESSAGE


DEFAULT_BASE_URL = "http://127.0.0.1:8001"
DEFAULT_TIMEOUT = 120
# 준비 상태 확인은 웹이 10초마다 3초 제한으로 부르므로 그보다 짧게 기다린다
READY_TIMEOUT = 2


class KLaVAError(RuntimeError):
    """KLaVA 서버 호출 실패"""

def sse_field(line: str, field: str) -> str:
    value = line[len(field) + 1:]
    if value.startswith(" "):
        return value[1:]
    return value

def iter_sse_events(response):
    """SSE 응답을 (event 이름, data dict) 쌍으로 하나씩 돌려준다."""
    event = ""
    data = ""
    for raw in response.iter_lines():
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        if line == "": # 빈 줄 = 프레임 하나가 끝났다
            if event:
                yield event, json.loads(data) if data else {}
            event = ""
            data = ""
        elif line.startswith("event:"):
            event = sse_field(line, "event")
        elif line.startswith("data:"):
            data = sse_field(line, "data")

    # 빈 줄 없이 연결이 닫혀도 마지막 프레임을 처리한다
    if event:
        yield event, json.loads(data) if data else {}


class KLaVAClient:
    """KLaVA의 추론 엔드포인트 호출 경로"""
    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def generate(
        self,
        img_path: str,
        prompt: str,
        history: list[dict] | None = None,
        temperature: float = .1,
        max_new_tokens: int = 8192,
        enable_thinking: bool = True,
    ):
        """이미지 전체를 보고 답."""
        return self._post("/generate",{
            "img_path": img_path,
            "prompt": prompt,
            "history": history,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "enable_thinking": enable_thinking,
        })
    
    def is_ready(self) -> bool:
        """추론 서버의 /readyz가 준비됨(200)으로 답하는지 확인한다. 연결이 안 되면 거짓이다."""
        try:
            response = requests.get(f"{self.base_url}/readyz", timeout=READY_TIMEOUT)
        except requests.exceptions.RequestException:
            return False
        return response.status_code == 200

    def _post(self, path: str, payload: dict) -> str:
        url = f"{self.base_url}{path}"
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
        except requests.exceptions.RequestException as exc:
            raise KLaVAError(f"KLaVA 서버 호출 실패: {exc}") from exc

        if response.status_code != 200:
            raise KLaVAError(f"KLaVA 서버 응답 오류({response.status_code}): {response.text[-256:]}")

        body = response.json()
        if not body.get("think_closed", True): # 추론이 토큰 한도를 모두 써서 답이 없다
            return THINK_OVERFLOW_MESSAGE
        return body["response"]
