"""이번 질문(마지막 사용자 메시지 뒤)의 메시지를 고르는 함수."""
from langchain_core.messages import AIMessage, HumanMessage


def messages_of_question(messages: list) -> list:
    """마지막 사용자 메시지 뒤에 온 메시지들(이번 질문의 도구 호출과 결과)을 돌려준다."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index + 1:]
    return list(messages)


def calls_in_question(messages: list) -> int:
    """이번 질문에서 모델이 이미 낸 도구 호출 수. 다음 호출 번호(call_N)를 이어서 매길 때 쓴다."""
    return sum(len(msg.tool_calls) for msg in messages_of_question(messages) if isinstance(msg, AIMessage))
