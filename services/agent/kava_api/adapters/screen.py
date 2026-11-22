"""텍스트와 이미지 스트리밍이 함께 쓰는 화면 출력 처리."""
import logging


logger = logging.getLogger(__name__)

# 화면에 표시하지 않을 태그
TOOL_CALL_OPEN = "<tool_call>"
THINK_CLOSE = "</think>"

# 일반 응답과 스트리밍 응답에서 함께 쓰는 문구
THINK_OVERFLOW_MESSAGE = "(응답에 필요한 사고 과정이 너무 길어 답변하지 못하였습니다. 질문을 단순화하세요.)"


def tag_prefix_len(text: str, tag: str) -> int:
    """다음 청크에서 태그로 이어질 수 있는 꼬리의 길이를 반환."""
    longest = min(len(tag) - 1, len(text))
    for n in range(longest, 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0

class ScreenTextGuard:
    """화면에 보낼 텍스트만 관리. 태그 후보와 끝 공백은 다음 청크까지 보류한다."""

    def __init__(self, skip_think: bool = False):
        self.skip_think = skip_think
        self.pending = "" # 아직 내보내지 않은 꼬리
        self.emitted = "" # 화면에 내보낸 텍스트
        self.started = False # 앞 공백 처리 여부
        self.stopped = False # 도구 호출 뒤의 출력 중단 여부

    def feed(self, delta: str) -> str:
        """증분 텍스트를 받아, 지금 화면에 내보내도 되는 부분만 돌려준다."""
        if self.stopped: # 도구 호출 뒤에는 더 내보내지 않는다
            return ""
        self.pending += delta

        if self.skip_think: # 추론이 끝날 때까지 보류한다
            _, sep, tail = self.pending.partition(THINK_CLOSE)
            if not sep:
                return "" # 아직 추론 중이다
            self.pending = tail
            self.skip_think = False

        head, sep, _ = self.pending.partition(TOOL_CALL_OPEN)
        if sep:
            # 도구 호출 앞부분까지만 내보낸다
            self.stopped = True
            self.pending = ""
            out = head.rstrip()
        else:
            # 태그로 이어질 수 있는 꼬리는 보류한다
            hold = tag_prefix_len(self.pending, TOOL_CALL_OPEN)
            cut = len(self.pending) - hold # cut 뒤는 다음 청크까지 보류한다
            # 태그 앞에서 제거될 수 있는 공백도 함께 보류한다
            while cut > 0 and self.pending[cut - 1].isspace():
                cut -= 1
            out, self.pending = self.pending[:cut], self.pending[cut:]

        if not self.started:
            out = out.lstrip() # 최종 응답과 같이 앞 공백을 제거한다
            if out:
                self.started = True
        self.emitted += out
        return out

    def finish(self, final_content: str) -> str:
        """최종 응답에서 아직 내보내지 않은 부분을 반환."""
        if final_content.startswith(self.emitted):
            return final_content[len(self.emitted):]
        logger.warning(
            "스트리밍으로 내보낸 텍스트가 최종 답변의 접두사가 아니다. "
            "화면 텍스트와 최종 답변이 어긋난다(내보낸 길이=%d, 최종 길이=%d).",
            len(self.emitted), len(final_content),
        )
        return ""
