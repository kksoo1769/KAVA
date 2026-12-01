"""PyTorch KLaVA를 MLX로 변환 작성한 코드."""

from __future__ import annotations

import inspect
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from kava.ckpt import load_meta
from kava.data.tokenizer import KLAVA_CHAT_TEMPLATE
# torch 없이 import되는 공유 메시지 규칙(torch 평가 경로와 같다)
from kava.eval.vlm_prompt import (
    IMAGE_PLACEHOLDER, build_vlm_messages, decided_no_tool_call, generation_budget, is_repeating,
)
from .preprocess import preprocess_image
from .vision import (
    Siglip2VisionConfig,
    Siglip2VisionModel,
    load_vision_tower,
    read_safetensors_header,
)

__all__ = [
    "IMAGE_TOKEN_INDEX",
    "IMAGE_PLACEHOLDER",
    "ENDOFTURN",
    "MARKER_EMBEDDINGS_FILE",
    "tokenizer_image_token",
    "build_vlm_messages",
    "Connector",
    "KlavaExaone4",
    "KlavaMLXVLM",
    "load_klava_mlx",
    "check_marker_rows",
    "GenerationOutput",
    "emit_token",
]

IGNORE_INDEX = -100
IMAGE_TOKEN_INDEX = -200
ENDOFTURN = "[|endofturn|]"
# kava.model_vlm.MARKER_EMBEDDINGS_FILE과 같은 이름(torch를 import하지 않으려고 따로 둔다)
MARKER_EMBEDDINGS_FILE = "marker_embeddings.safetensors"
# 언어 모델 임베딩의 표지 행과 체크포인트에 저장한 학습 값의 허용 차이.
# 2026-11-23 실측: 학습 값은 fp32라 bf16 변환본도 반올림 오차로 최대 0.00044, q8 변환본은 압축 오차로
# 최대 0.00075다. 학습하지 않은 다른 토큰 행과는 0.14 안팎 차이가 나서 이 값으로 둘이 확실히 갈린다.
MARKER_TOLERANCE = 0.01


def emit_token(on_token: Callable[[str], None], text: str) -> bool:
    """토큰 콜백을 호출하고 성공 여부를 반환."""
    try:
        on_token(text)
        return True
    except Exception as e: # noqa: BLE001 - 화면 전달 실패가 생성을 죽이면 안 된다
        print(f"[on_token warning] {type(e).__name__}: {e}", flush=True)
        return False


def _hf_tokenizer(tokenizer):
    """mlx-lm 의 TokenizerWrapper 안쪽 HF 토크나이저를 꺼낸다(없으면 그대로)."""
    return getattr(tokenizer, "_tokenizer", tokenizer)


def tokenizer_image_token(text: str, tokenizer) -> list[int]:
    """이미지 마커를 유지하면서 텍스트를 토큰화."""
    hf = _hf_tokenizer(tokenizer)
    parts = text.split(IMAGE_PLACEHOLDER)
    out: list[int] = []
    for i, part in enumerate(parts):
        if i > 0:
            out.append(IMAGE_TOKEN_INDEX)
        if part:
            out.extend(hf(part, add_special_tokens=False)["input_ids"])
    return out


class Connector(nn.Module):
    def __init__(self, vision_hidden: int, lm_hidden: int):
        super().__init__()
        self.fc0 = nn.Linear(vision_hidden, lm_hidden, bias=True)
        self.fc2 = nn.Linear(lm_hidden, lm_hidden, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(nn.gelu(self.fc0(x)))

    @staticmethod
    def key_mapping() -> dict[str, str]:
        """nn.Sequential 인덱스 0과 2를 모듈 이름으로 변환."""
        return {
            "0.weight": "fc0.weight",
            "0.bias": "fc0.bias",
            "2.weight": "fc2.weight",
            "2.bias": "fc2.bias",
        }


def load_connector(
    weights_path: str | Path,
    vision_hidden: int,
    lm_hidden: int,
    dtype: mx.Dtype = mx.bfloat16,
) -> tuple[Connector, dict[str, str]]:
    """projector.safetensors를 Connector에 빠짐없이 로드."""
    conn = Connector(vision_hidden, lm_hidden)
    mapping = Connector.key_mapping()
    header = read_safetensors_header(weights_path)
    ckpt_keys = {k for k in header if k != "__metadata__"}
    module_shapes = {k: tuple(v.shape) for k, v in tree_flatten(conn.parameters())}

    unmapped = sorted(ckpt_keys - set(mapping))
    missing = sorted(set(module_shapes) - {mapping[k] for k in ckpt_keys & set(mapping)})
    bad_shape = []
    for ck in sorted(ckpt_keys & set(mapping)):
        want = module_shapes[mapping[ck]]
        got = tuple(int(x) for x in header[ck]["shape"])
        if want != got:
            bad_shape.append((mapping[ck], want, got))
    if unmapped or missing or bad_shape:
        raise RuntimeError(
            "커넥터 키 대조 실패: 부분 로드는 허용하지 않는다.\n"
            f"  미매핑(체크포인트에만): {unmapped}\n"
            f"  미충족(모듈 파라미터): {missing}\n"
            f"  shape 불일치: {bad_shape}"
        )

    weights = mx.load(str(weights_path))
    conn.load_weights([(mapping[k], weights[k].astype(dtype)) for k in ckpt_keys], strict=True)
    conn.eval()
    mx.eval(conn.parameters())
    return conn, mapping


# LM: exaone4 + input_embeddings
def _make_exaone4_classes():
    """exaone4 서브클래스 두 개를 만든다. import 시점 부작용을 피하려고 함수 안에 둔다."""
    from mlx_lm.models import exaone4 # noqa: PLC0415

    class _KlavaExaone4Text(exaone4.ExaoneModel):
        """input_embeddings를 받을 수 있도록 확장한 EXAONE 모델."""

        def __call__(self, inputs, cache=None, input_embeddings=None):
        # EXAONE 구현과 다른 키만 바꾼다
            h = self.embed_tokens(inputs) if input_embeddings is None else input_embeddings

            if cache is None: # :163-164
                cache = [None] * len(self.layers)
            global_mask = exaone4.create_attention_mask(h, cache[self.full_idx]) # :165
            if self.swa_idx is not None: # :166-171
                swa_mask = exaone4.create_attention_mask(
                    h, cache[self.swa_idx], window_size=self.window_size
                )
            else:
                swa_mask = None

            for layer, c in zip(self.layers, cache): # :173-175
                mask = swa_mask if layer.self_attn.is_local else global_mask
                h = layer(h, mask, c)

            return self.norm(h) # :177

    class KlavaExaone4(exaone4.Model):
        """input_embeddings를 지원하는 EXAONE 래퍼."""

        def __init__(self, args):
            super().__init__(args)
            # 모델을 다시 만들지 않고 호환되는 서브클래스로 바꿔 메모리 중복을 피한다
            if not isinstance(self.model, _KlavaExaone4Text):
                self.model.__class__ = _KlavaExaone4Text

        def __call__(self, inputs, cache=None, input_embeddings=None):
            out = self.model(inputs, cache, input_embeddings)
            if self.args.tie_word_embeddings: # :191-194
                out = self.model.embed_tokens.as_linear(out)
            else:
                out = self.lm_head(out)
            return out

    return KlavaExaone4, exaone4


def _assert_exaone4_shape() -> None:
    """mlx-lm 구현이 포팅한 구조와 맞는지 확인."""
    from mlx_lm.models import exaone4 # noqa: PLC0415

    sig = list(inspect.signature(exaone4.ExaoneModel.__call__).parameters)
    if sig[:3] != ["self", "inputs", "cache"]:
        raise RuntimeError(
            f"mlx_lm.models.exaone4.ExaoneModel.__call__ 시그니처가 바뀌었다: {sig}. "
            "klava_mlx/model.py 의 _KlavaExaone4Text 를 다시 맞춰야 한다."
        )
    src = inspect.getsource(exaone4.ExaoneModel.__call__)
    for token in ("self.embed_tokens(inputs)", "create_attention_mask",
                  "self.full_idx", "self.swa_idx", "self.norm(h)"):
        if token not in src:
            raise RuntimeError(
                f"mlx_lm exaone4 본문에서 {token!r} 을 찾지 못했다: 구현이 바뀌었다. "
                "klava_mlx/model.py 의 _KlavaExaone4Text 를 다시 맞춰야 한다."
            )


def _klava_get_classes(config: dict):
    """KLaVA용 MLX 모델 클래스를 반환."""
    from mlx_lm.utils import _get_classes as mlx_get_classes # noqa: PLC0415

    if config.get("model_type") == "exaone4":
        _assert_exaone4_shape()
        KlavaExaone4, exaone4 = _make_exaone4_classes()
        return KlavaExaone4, exaone4.ModelArgs
    return mlx_get_classes(config)


# VLM 조립
@dataclass
class GenerationOutput:
    """한 번의 생성 결과 + 구간별 시간. 러너가 그대로 JSONL 에 넣는다."""

    text: str
    text_streamed: str
    token_ids: list[int] = field(default_factory=list)
    n_visual_tokens: int = 0
    n_text_prompt_tokens: int = 0
    n_prompt_tokens: int = 0
    n_generated_tokens: int = 0
    t_tokenize_s: float = 0.0
    t_image_preprocess_s: float = 0.0
    t_vision_encode_s: float = 0.0
    t_merge_s: float = 0.0
    t_generate_s: float = 0.0
    ttft_s: Optional[float] = None
    finish_reason: Optional[str] = None
    reported_generation_tokens: int = -1
    spatial_shapes: tuple[int, int] = (0, 0)
    resized_hw: tuple[int, int] = (0, 0)


class KlavaMLXVLM:
    """비전 타워, 커넥터, 전체 미세조정한 언어 모델을 하나로 묶은 KLaVA-2 추론 객체."""

    def __init__(
        self,
        vision: Siglip2VisionModel,
        connector: Connector,
        lm: nn.Module,
        tokenizer,
        meta: dict,
        vision_config: Siglip2VisionConfig,
        embed_dtype: mx.Dtype = mx.bfloat16,
        marker_max_diff: float = 0.0,
    ):
        self.vision = vision
        self.connector = connector
        self.lm = lm
        self.tokenizer = tokenizer
        self.meta = meta
        self.vision_config = vision_config
        self.embed_dtype = embed_dtype
        # 로드할 때 잰 표지 행 차이(check_marker_rows). 상태 정보에 그대로 보여 준다
        self.marker_max_diff = marker_max_diff
        self.max_num_patches = int(meta["siglip_num_patches"])
        # KLaVA 템플릿: lm_dir 토크나이저에는 원래 EXAONE 템플릿이 들어 있어, 이미지와 텍스트 요청 모두 이 템플릿을 명시한다
        self.chat_template = KLAVA_CHAT_TEMPLATE.read_text(encoding="utf-8")
    # -- 이미지 -------------------------------------------------------------------
    def preprocess(self, image_path: str, resize_backend: str = "numpy_aa") -> dict:
        """VLM 입력에 맞게 이미지를 전처리."""
        return preprocess_image(
            image_path,
            patch_size=self.vision_config.patch_size,
            max_num_patches=self.max_num_patches,
            resize_backend=resize_backend,
        )

    def encode_image(self, bundle: dict) -> tuple[mx.array, mx.array]:
        """이미지를 비전 토큰으로 변환."""
        pv = mx.array(bundle["pixel_values"])[None] # (1,P,768)
        pam = mx.array(bundle["pixel_attention_mask"])[None] # (1,P)
        shapes = bundle["spatial_shapes"][None] # (1,2)
        feats = self.vision(pv, pam, shapes) # (1,P,1152)
        p = feats.shape[1]
        if p != self.max_num_patches: # :137-139
            raise RuntimeError(f"vision tokens {p} != expected {self.max_num_patches}")
        return self.connector(feats.astype(self.embed_dtype)), pam.astype(mx.bool_)

    # -- splice --------------------------------------------------------------------
    def visual_tokens(self, image_embeds: mx.array, image_token_mask: mx.array) -> mx.array:
        """이미지 하나의 비전 토큰 가운데 유효한 패치만 골라 낸다(배치 크기 1)."""
        if image_embeds.shape[0] != 1:
            raise ValueError("배치 1 만 지원한다 (position_ids 등가성 근거는 docstring 참고).")
        # MLX 0.32는 불리언 인덱싱을 지원하지 않아 정수 인덱스를 사용한다
        mask_np = np.asarray(image_token_mask[0].astype(mx.int32).tolist(), dtype=np.int64)
        idx = np.nonzero(mask_np)[0]
        if idx.size == 0:
            raise RuntimeError("유효한 시각 패치가 하나도 없다: pixel_attention_mask 가 전부 0이다.")
        return mx.take(image_embeds[0], mx.array(idx), axis=0).astype(self.embed_dtype)

    def merge_images(
        self, input_ids: list[int], encoded: list[tuple[mx.array, mx.array]]
    ) -> tuple[mx.array, int, int]:
        """텍스트 임베딩 사이의 이미지 자리마다 그 이미지의 유효한 비전 토큰을 차례대로 넣는다.

        encoded 는 프롬프트에 나오는 순서대로 모은 (image_embeds, image_token_mask) 목록이고, 이미지가 없으면 빈 목록이다.
        반환: (결합한 임베딩, 비전 토큰 수, 텍스트 토큰 수)
        """
        n_marker = sum(1 for t in input_ids if t == IMAGE_TOKEN_INDEX)
        if n_marker != len(encoded):
            # 학습 경로와 같이 자리 수와 이미지 수가 다르면 멈춘다
            raise RuntimeError(f"프롬프트의 이미지 자리 수({n_marker})가 이미지 수({len(encoded)})와 다릅니다.")

        embed_tokens = self.lm.model.embed_tokens
        pieces = []
        text_ids: list[int] = []
        n_text = 0
        n_visual = 0
        image_index = 0
        for token in input_ids:
            if token != IMAGE_TOKEN_INDEX:
                text_ids.append(token)
                continue
            # 이미지 자리 앞까지 모은 텍스트를 먼저 임베딩한다
            if text_ids:
                pieces.append(embed_tokens(mx.array(text_ids)).astype(self.embed_dtype))
                n_text += len(text_ids)
                text_ids = []
            image_embeds, token_mask = encoded[image_index]
            image_index += 1
            visual = self.visual_tokens(image_embeds, token_mask)
            pieces.append(visual)
            n_visual += int(visual.shape[0])
        if text_ids:
            pieces.append(embed_tokens(mx.array(text_ids)).astype(self.embed_dtype))
            n_text += len(text_ids)
        merged = mx.concatenate(pieces, axis=0) # :179
        return merged, n_visual, n_text

    def merge(
        self, input_ids: list[int], image_embeds: mx.array, image_token_mask: mx.array
    ) -> tuple[mx.array, int, int]:
        """이미지 1장 프롬프트의 결합(실험 스크립트가 쓰는 예전 이름). merge_images 와 같다."""
        return self.merge_images(input_ids, [(image_embeds, image_token_mask)])

    # -- 프롬프트 -------------------------------------------------------------------
    def render_prompt_ids(
        self, messages: list[dict], tools: Optional[list[dict]] = None, enable_thinking: bool = True
    ) -> list[int]:
        """이미지 자리가 들어간 메시지를 KLaVA 템플릿으로 렌더하고 이미지 자리를 IMAGE_TOKEN_INDEX로 바꾼다."""
        # lm_dir의 토크나이저 템플릿은 원래 EXAONE-4.0 것이므로 KLaVA 템플릿을 명시해 렌더한다
        text = _hf_tokenizer(self.tokenizer).apply_chat_template(
            messages, tools=tools, chat_template=self.chat_template, tokenize=False,
            add_generation_prompt=True, enable_thinking=enable_thinking,
        )
        return tokenizer_image_token(text, self.tokenizer)

    def build_prompt_ids(
        self, prompt: str, history: Optional[list[dict]] = None, enable_thinking: bool = True
    ) -> list[int]:
        """이미지 1장 질문의 생성 프롬프트(/generate 와 평가가 쓰는 형식)."""
        return self.render_prompt_ids(build_vlm_messages(prompt, history=history), enable_thinking=enable_thinking)

    # -- 생성 -----------------------------------------------------------------------
    def eos_token_ids(self) -> list[int]:
        """토크나이저와 설정에 등록된 EOS 토큰 id를 반환."""
        return sorted(int(x) for x in self.tokenizer.eos_token_ids)

    def generate(
        self,
        image_path: str,
        prompt: str,
        history: Optional[list[dict]] = None,
        **kwargs,
    ) -> GenerationOutput:
        """이미지 1장과 질문으로 답변을 생성(/generate 와 평가가 쓰는 형식). 나머지 인자는 generate_messages 와 같다."""
        messages = build_vlm_messages(prompt, history=history)
        return self.generate_messages(messages, [image_path], **kwargs)

    def generate_messages(
        self,
        messages: list[dict],
        image_paths: list[str],
        tools: Optional[list[dict]] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        enable_thinking: bool = True,
        prefill_step_size: int = 2048,
        resize_backend: str = "numpy_aa",
        sampler: Optional[Callable[[mx.array], mx.array]] = None,
        on_generation_start: Optional[Callable[[int], None]] = None,
        on_first_token: Optional[Callable[[], None]] = None,
        on_token: Optional[Callable[[str], None]] = None,
        on_generation_end: Optional[Callable[[int], None]] = None,
        extra_generate_kwargs: Optional[dict] = None,
        max_text_len: Optional[int] = None,
        stop_on_loop: bool = False,
        stop_without_tool_call: bool = False,
    ) -> GenerationOutput:
        """이미지 자리가 들어간 메시지(build_vlm_messages 나 build_chat_messages 의 결과)로 답변을 생성하고
        구간별 시간을 반환. image_paths 는 이미지 자리가 나오는 순서이며, 비어 있으면 텍스트만 있는 대화다.

        서빙은 max_text_len(학습 길이)과 stop_on_loop(반복 고리에서 멈춤)를 켠다. 평가는 기본값(끔)으로 부른다.
        반복 고리에서 멈추면 finish_reason 은 "loop" 다.
        stop_without_tool_call 이면 생각이 끝난 뒤 도구를 부르지 않는 답으로 정해진 순간 멈춘다(decided_no_tool_call).
        이때 finish_reason 은 "no_tool_call" 이다. 에이전트가 텍스트 질문의 첫 응답에서 도구를 부르는지만 볼 때 쓴다.
        """
        from mlx_lm import stream_generate # noqa: PLC0415

        if temperature != 0.0 and sampler is None:
            raise ValueError(
                f"temperature={temperature}: sampler 없이 이 경로는 greedy 전용이다. "
                "샘플러 동등성을 먼저 설계하지 않고 켜면 두 백엔드 비교가 무의미해진다."
            )

        # 텍스트 토큰화
        t0 = time.perf_counter()
        input_ids = self.render_prompt_ids(messages, tools=tools, enable_thinking=enable_thinking)
        t_tokenize = time.perf_counter() - t0

        # 이미지 전처리(프롬프트에 나오는 순서대로)
        t0 = time.perf_counter()
        bundles = [self.preprocess(path, resize_backend=resize_backend) for path in image_paths]
        t_preprocess = time.perf_counter() - t0

        # 비전 인코딩과 커넥터 적용
        t0 = time.perf_counter()
        encoded = [self.encode_image(bundle) for bundle in bundles]
        for image_embeds, token_mask in encoded:
            mx.eval(image_embeds, token_mask)
        t_encode = time.perf_counter() - t0

        # 텍스트와 시각 토큰 결합(이미지가 없으면 텍스트 임베딩만 남는다)
        t0 = time.perf_counter()
        embeds, n_visual, n_text = self.merge_images(input_ids, encoded)
        mx.eval(embeds)
        t_merge = time.perf_counter() - t0
        del encoded

        n_prompt = int(embeds.shape[0])

        # 학습 경로와 같은 방식으로 컨텍스트 길이를 제한한다
        max_new = int(max_new_tokens)
        limit = self.context_limit()
        if limit is not None:
            remaining = int(limit) - n_prompt
            if remaining < 1:
                # 사용자에게 전달되는 오류 문구는 torch 경로와 같게 유지한다
                raise ValueError(
                    f"멀티 턴 입력이 모델 컨텍스트 한도({limit})를 초과했습니다. "
                    "오래된 대화 턴을 줄여 주세요."
                )
            max_new = min(max_new, remaining)
        if max_text_len is not None:
            # 학습처럼 시각 토큰은 빼고 이미지 자리를 1토큰으로 센다
            max_new = generation_budget(max_new, n_text + len(image_paths))

        gen_kwargs: dict[str, Any] = {
            "max_tokens": max_new,
            "prefill_step_size": prefill_step_size,
            "input_embeddings": embeds,
        }
        if sampler is not None:
            gen_kwargs["sampler"] = sampler
        gen_kwargs.update(extra_generate_kwargs or {})

        # 임베딩만 사용하는 경로이므로 prompt에는 빈 배열을 넘긴다
        empty_prompt = mx.array([], dtype=mx.int32)
        token_ids: list[int] = []
        pieces: list[str] = []
        ttft: Optional[float] = None
        last_resp = None
        looped = False
        no_tool_call = False
        streamed = "" # stop_without_tool_call 판단에 쓰는 지금까지의 글

        if on_generation_start is not None:
            on_generation_start(n_prompt)
        t_gen0 = time.perf_counter()
        for resp in stream_generate(self.lm, self.tokenizer, empty_prompt, **gen_kwargs):
            if ttft is None:
                ttft = time.perf_counter() - t_gen0
                if on_first_token is not None:
                    on_first_token()
            token_ids.append(int(resp.token))
            pieces.append(resp.text)
            # 빈 조각(resp.text == "")은 흘리지 않는다. 소비자 쪽에 의미 없는 이벤트만 쌓인다.
            if on_token is not None and resp.text:
                if not emit_token(on_token, resp.text):
                    on_token = None # 한 번 실패하면 그 뒤로는 부르지 않는다
            last_resp = resp
            if stop_on_loop and is_repeating(token_ids):
                looped = True # 같은 조각을 되풀이하면 한도까지 가지 않고 멈춘다
                break
            if stop_without_tool_call:
                streamed += resp.text
                if decided_no_tool_call(streamed):
                    no_tool_call = True # 버릴 답이므로 끝까지 만들지 않는다
                    break
        _sync()
        t_generate = time.perf_counter() - t_gen0
        if on_generation_end is not None:
            on_generation_end(len(token_ids))

        text = _decode(self.tokenizer, token_ids)
        # 진단용 크기 정보는 첫 이미지 것을 남긴다(이미지가 없으면 0)
        nh, nw, resized_hw = 0, 0, (0, 0)
        if bundles:
            nh, nw = (int(v) for v in bundles[0]["spatial_shapes"])
            resized_hw = tuple(bundles[0]["meta"]["resized_hw"])
        return GenerationOutput(
            text=text,
            text_streamed="".join(pieces),
            token_ids=token_ids,
            n_visual_tokens=n_visual,
            n_text_prompt_tokens=n_text,
            n_prompt_tokens=n_prompt,
            n_generated_tokens=len(token_ids),
            t_tokenize_s=t_tokenize,
            t_image_preprocess_s=t_preprocess,
            t_vision_encode_s=t_encode,
            t_merge_s=t_merge,
            t_generate_s=t_generate,
            ttft_s=ttft,
            finish_reason="loop" if looped else "no_tool_call" if no_tool_call else getattr(last_resp, "finish_reason", None),
            reported_generation_tokens=int(getattr(last_resp, "generation_tokens", -1))
            if last_resp is not None else -1,
            spatial_shapes=(nh, nw),
            resized_hw=resized_hw,
        )

    def context_limit(self) -> Optional[int]:
        """언어 모델의 최대 입력 길이를 반환."""
        args = getattr(self.lm, "args", None)
        return getattr(args, "max_position_embeddings", None) if args is not None else None


def _decode(tokenizer, ids: list[int]) -> str:
    """특수 토큰을 제외하고 앞뒤 공백을 정리해 디코딩."""
    try:
        return tokenizer.decode(ids, skip_special_tokens=True).strip()
    except TypeError:
        return tokenizer.decode(ids).strip()


def _sync() -> None:
    fn = getattr(mx, "synchronize", None)
    if fn is not None:
        try:
            fn()
        except Exception: # noqa: BLE001 - 계측이 벤치를 죽이면 안 된다
            pass


# 로더
def load_klava_mlx(
    lm_dir: str | Path,
    ckpt_dir: str | Path,
    dtype: mx.Dtype = mx.bfloat16,
    hf_siglip_config: Optional[str | Path] = None,
    verbose: bool = False,
) -> KlavaMLXVLM:
    """KLaVA-2의 MLX 언어 모델과 비전 타워 및 커넥터를 로드."""
    from mlx_lm.utils import load_model, load_tokenizer # noqa: PLC0415

    lm_dir = Path(lm_dir)
    ckpt_dir = Path(ckpt_dir)
    meta = load_meta(ckpt_dir)

    hf_cfg = None
    if hf_siglip_config:
        hf_cfg = json.loads(Path(hf_siglip_config).read_text(encoding="utf-8"))
    vcfg = Siglip2VisionConfig.from_meta(meta, hf_cfg)

    # 언어 모델 로드
    lm, lm_config = load_model(lm_dir, get_model_classes=_klava_get_classes)
    tokenizer = load_tokenizer(lm_dir, eos_token_ids=lm_config.get("eos_token_id"))
    from mlx_lm.utils import does_model_support_input_embeddings # noqa: PLC0415

    if not does_model_support_input_embeddings(lm):
        raise RuntimeError(
            "LM 이 input_embeddings 를 지원하지 않는다: _klava_get_classes 가 적용되지 "
            "않았다는 뜻이다. 이대로 두면 VLM 경로가 아예 동작하지 않는다."
        )
    lm_hidden = int(lm_config["hidden_size"])

    # 비전 모델과 커넥터 로드
    vision, rec = load_vision_tower(
        ckpt_dir / "vision_encoder.safetensors", config=vcfg, dtype=dtype, verbose=verbose
    )
    connector, _ = load_connector(
        ckpt_dir / "projector.safetensors",
        vision_hidden=vcfg.hidden_size, lm_hidden=lm_hidden, dtype=dtype,
    )
    # 학습한 표지 행은 KLaVA-2 언어 모델 가중치에 이미 들어 있다. 다른 폴더를 잘못 지정하지 않았는지만 확인한다
    marker_max_diff = check_marker_rows(lm, ckpt_dir / MARKER_EMBEDDINGS_FILE, lm_hidden, lm_dir)
    if verbose:
        print(f"[klava_mlx] vision keys matched {len(rec.matched)}, lm_hidden={lm_hidden}, "
              f"표지 행 최대 차이 {marker_max_diff:.5f}")

    return KlavaMLXVLM(
        vision=vision, connector=connector, lm=lm, tokenizer=tokenizer, meta=meta,
        vision_config=vcfg, embed_dtype=dtype, marker_max_diff=marker_max_diff,
    )


def load_marker_rows(path: str | Path, lm_hidden: int) -> tuple[list[int], mx.array]:
    """학습한 표지 행(token_ids, embeddings)을 읽는다. 새 형식 체크포인트에는 항상 있다."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"표지 임베딩 파일이 없다: {path}. KLaVA 템플릿으로 학습한 체크포인트만 로드할 수 있다.")
    weights = mx.load(str(path))
    ids = [int(i) for i in weights["token_ids"].tolist()]
    rows = weights["embeddings"]
    if tuple(rows.shape) != (len(ids), lm_hidden):
        raise RuntimeError(f"표지 행 shape {tuple(rows.shape)} != ({len(ids)}, {lm_hidden}): {path}")
    return ids, rows


def read_embedding_rows(embed: nn.Module, ids: list[int]) -> mx.array:
    """임베딩에서 ids 행만 꺼낸다. 양자화된 임베딩이면 그 행들만 풀어서 돌려준다."""
    index = mx.array(ids)
    if "scales" not in embed: # bf16 임베딩
        return embed.weight[index]
    biases = embed["biases"][index] if "biases" in embed else None
    return mx.dequantize(
        embed.weight[index], embed.scales[index], biases,
        group_size=embed.group_size, bits=embed.bits, mode=getattr(embed, "mode", "affine"),
    )


def check_marker_rows(lm: nn.Module, marker_path: str | Path, lm_hidden: int, lm_dir: str | Path) -> float:
    """언어 모델 임베딩의 표지 행이 체크포인트에 저장한 학습 값과 같은지 확인하고 최대 차이를 돌려준다.

    다르면 언어 모델 폴더가 이 체크포인트에서 만든 것이 아니라는 뜻이다. 그대로 두면 오류 없이
    이미지 경계와 도구 선언을 알아보지 못하는 모델이 뜨므로, 이유를 알리고 멈춘다.
    """
    ids, trained = load_marker_rows(marker_path, lm_hidden)
    rows = read_embedding_rows(lm.model.embed_tokens, ids)
    diff = mx.max(mx.abs(rows.astype(mx.float32) - trained.astype(mx.float32))).item()
    if diff > MARKER_TOLERANCE:
        raise RuntimeError(
            f"언어 모델 폴더의 표지 행(토큰 {ids})이 체크포인트의 학습 값과 다르다"
            f"(최대 차이 {diff:.4f}, 허용 {MARKER_TOLERANCE}).\n"
            f"  언어 모델 폴더: {lm_dir}\n"
            f"  표지 파일    : {marker_path}\n"
            "언어 모델 폴더가 이 체크포인트에서 만든 것이 아니거나 원래 EXAONE 변환본일 가능성이 크다. "
            "KLAVA_MLX_MODEL_DIR 과 KLAVA_CKPT 가 같은 체크포인트를 가리키는지 확인한다."
        )
    return float(diff)
