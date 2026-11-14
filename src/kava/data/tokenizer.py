"""한국어와 영어에 특화된 EXAONE-4.0 tokenizer."""

from __future__ import annotations

from pathlib import Path

from transformers import AutoTokenizer

TOKENIZER_NAME = "LGAI-EXAONE/EXAONE-4.0-1.2B"

# KLaVA 채팅 템플릿(EXAONE-4.0 토큰 + EXAONE-4.5 규칙). VLM의 학습, 평가, 서빙이 같은 템플릿을 쓴다.
KLAVA_CHAT_TEMPLATE = Path(__file__).with_name("klava_chat_template.jinja")
# EXAONE-4.0 어휘의 예약 토큰을 EXAONE-4.5의 표지로 쓴다. 어휘 크기와 임베딩 모양은 바뀌지 않고,
# 이 행들의 임베딩만 학습한다(align 단계에서도).
VISION_START, VISION_END, TOOL_DECLARE = "[unused0]", "[unused1]", "[unused2]"
KLAVA_MARKER_TOKENS = (VISION_START, VISION_END, TOOL_DECLARE)


def load_tokenizer(name: str = TOKENIZER_NAME):
    """원래 EXAONE-4.0 템플릿을 쓰는 토크나이저(adapter를 끈 언어 모델 대화용)."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    return tokenizer


def load_klava_tokenizer(name: str = TOKENIZER_NAME, **kwargs):
    """KLaVA VLM용 토크나이저: KLaVA 채팅 템플릿을 쓴다."""
    tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
    tokenizer.chat_template = KLAVA_CHAT_TEMPLATE.read_text()
    return tokenizer


def marker_token_ids(tokenizer) -> list[int]:
    """KLaVA 표지로 쓰는 예약 토큰의 id(학습 대상 임베딩 행)."""
    ids = [tokenizer.convert_tokens_to_ids(t) for t in KLAVA_MARKER_TOKENS]
    if any(i is None or i == tokenizer.unk_token_id for i in ids):
        raise ValueError("KLaVA marker tokens are missing from the tokenizer vocabulary")
    return ids
