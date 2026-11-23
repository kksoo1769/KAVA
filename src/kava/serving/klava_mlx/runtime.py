"""KLaVA MLX 런타임을 제공.

torch 런타임과 같은 공개 인터페이스를 유지하며 MLX 모델을 한 번만 로드해 공유한다.
"""

from __future__ import annotations

import gc
import json
import os
import queue
import threading
import time
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

import mlx.core as mx

from kava.eval.vlm_prompt import TRAIN_MAX_TEXT_LEN, generation_budget, is_repeating, split_thinking
from kava.paths import REPO_ROOT
from kava.serving.protocol import StreamResult

from . import MLX_SUBDIR, default_ckpt_dir, mlx_root
from .convert import LM_DIR_NAMES
from .model import ENDOFTURN, MARKER_EMBEDDINGS_FILE, emit_token, load_klava_mlx

__all__ = ["MLXSharedRuntime", "MLXRuntimeConfig", "Job", "RESIZE_BACKEND", "MLX_SUBDIR"]


# 전처리 백엔드는 상수다. 환경변수로 바꿀 수 없다(모듈 docstring 참고).
RESIZE_BACKEND = "numpy_aa"

def check_klava2_checkpoint(ckpt_dir: str | os.PathLike) -> None:
    """KLaVA-2(언어 모델 전체를 학습해 어댑터가 없는 체크포인트)만 받는다.

    meta.json 의 lm_mode 가 "full" 이 아니면 LoRA 어댑터를 얹던 KLaVA-1 이거나 학습 중간 결과다.
    """
    meta = json.loads((Path(ckpt_dir) / "meta.json").read_text(encoding="utf-8"))
    if meta.get("lm_mode") != "full":
        raise ValueError(
            f"KLaVA-2 체크포인트만 지원한다: {ckpt_dir} 의 meta.json lm_mode={meta.get('lm_mode')!r} "
            "(KLaVA-2는 'full'). KLaVA-1(LoRA 어댑터) 경로는 더 이상 지원하지 않는다."
        )

# 서버가 기본으로 읽는 언어 모델 구성(KLAVA_MLX_QUANT 로 바꾼다).
# 2026-11 실측(K-DTCBench 240, K-SEED 260, 텍스트 도구 50문항, greedy, think 켬): q8은 bf16과 정답 수 차이를
# 확인하지 못했고(370 대 366, McNemar p=0.54), bf16 출력 토큰 일치율도 99.3%로 bf16 자신(99.6%)과 거의 같았다.
# 디코딩은 약 1.8배 빠르고 프로세스 최대 메모리는 0.7GiB 적다. 대신 첫 토큰은 약 0.3초 늦다.
# 4비트 계열은 일치율이 약 95%로 떨어지고 작은 숫자를 잘못 읽는 경우가 있어 넣지 않았다.
DEFAULT_QUANT = "q8"

def read_lm_format(model_dir: str | os.PathLike) -> str:
    """언어 모델 폴더의 config.json 으로 실제 가중치 형식을 읽는다. 예: "q8(그룹 64)", "bf16"."""
    cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    quant = cfg.get("quantization")
    if not quant:
        return "bf16"
    return f"q{quant.get('bits')}(그룹 {quant.get('group_size')})"


# torch 판이 lm.generate(top_p=0.95) 로 쓰는 값. do_sample 일 때만 적용된다.
TOP_P = 0.95


# 설정
@dataclass(frozen=True)
class MLXRuntimeConfig:
    """MLX 런타임 환경 변수 설정."""

    ckpt_dir: str
    model_dir: str
    quant: str = DEFAULT_QUANT # 읽을 언어 모델 구성 이름(LM_DIR_NAMES 의 키)
    custom_model_dir: bool = False # KLAVA_MLX_MODEL_DIR 로 폴더를 직접 지정했는지
    prefill_step_size: int = 2048

    @classmethod
    def from_env(cls, ckpt_dir: str | os.PathLike | None = None) -> "MLXRuntimeConfig":
        ckpt = str(ckpt_dir) if ckpt_dir is not None else default_ckpt_dir()

        quant = (os.environ.get("KLAVA_MLX_QUANT") or DEFAULT_QUANT).strip().lower()
        if quant not in LM_DIR_NAMES:
            raise ValueError(
                f"KLAVA_MLX_QUANT={quant!r} 는 지원하지 않는다. "
                f"허용: {', '.join(LM_DIR_NAMES)} (기본 {DEFAULT_QUANT})."
            )
        # KLAVA_MLX_MODEL_DIR 로 폴더를 직접 지정하면 그 경로를 우선한다(실험용).
        # 지정하지 않으면 체크포인트 아래 <ckpt>/mlx/klava-lm-<구성> 을 쓴다
        custom = os.environ.get("KLAVA_MLX_MODEL_DIR")
        model_dir = custom or str(mlx_root(ckpt) / LM_DIR_NAMES[quant])

        raw_prefill = os.environ.get("KLAVA_MLX_PREFILL_STEP")
        prefill = int(raw_prefill) if raw_prefill else 2048
        if prefill < 1:
            raise ValueError(f"KLAVA_MLX_PREFILL_STEP={prefill} 은 1 이상이어야 한다.")

        return cls(
            ckpt_dir=ckpt,
            model_dir=model_dir,
            quant=quant,
            custom_model_dir=bool(custom),
            prefill_step_size=prefill,
        )

    def validate(self) -> None:
        """없는 경로를 늦게(첫 요청에서) 터뜨리지 않고 생성자에서 바로 잡는다."""
        missing: list[str] = []
        checks = [
            ("KLAVA_CKPT", Path(self.ckpt_dir), ["meta.json", "projector.safetensors",
                                                 "vision_encoder.safetensors", MARKER_EMBEDDINGS_FILE]),
            ("KLAVA_MLX_MODEL_DIR", Path(self.model_dir), ["config.json"]),
        ]
        for label, path, needed in checks:
            if not path.is_dir():
                missing.append(f"{label}: 디렉터리가 없다: {path}")
                continue
            for f in needed:
                if not (path / f).is_file():
                    missing.append(f"{label}: {f} 가 없다: {path / f}")
        if missing:
            py = REPO_ROOT / ".venv" / "bin" / "python"
            fix = (
                f"  {py} -m kava.serving.klava_mlx.convert convert-full --ckpt {self.ckpt_dir} "
                "--base <EXAONE-4.0-1.2B 설정과 토크나이저가 있는 폴더>\n"
            )
            if self.quant == "q8":
                fix += (
                    f"  {py} -m kava.serving.klava_mlx.convert convert-q8 --ckpt {self.ckpt_dir}\n"
                    "  (bf16 폴더가 이미 있으면 첫 줄은 건너뛴다. bf16으로 띄우려면 KLAVA_MLX_QUANT=bf16)\n"
                )
            fix += "\n"
            raise FileNotFoundError(
                "MLX 런타임 아티팩트가 없어서 서버를 띄울 수 없다.\n\n"
                "없는 것:\n  " + "\n  ".join(missing) + "\n\n"
                "고치는 법: 아래 변환을 1회 실행한다(원본 체크포인트는 건드리지 않는다):\n"
                + fix +
                "당장 서버가 떠야 한다면 torch 백엔드로 우회한다:\n"
                "  KLAVA_BACKEND=torch <서버 실행 명령>\n\n"
                "※ 자동으로 torch 로 폴백하지 않는다. 메모리가 작은 맥에서는 torch 경로가 큰 스왑과 "
                "긴 지연을 일으킬 수 있다. 조용한 폴백은 '원인 모를 느려짐'이 되고, "
                "명시적 실패는 '설정이 틀렸다'가 된다. 후자가 낫다."
            )
        check_klava2_checkpoint(self.ckpt_dir)


# torch 런타임과 같은 작업 형식을 사용한다
@dataclass
class Job:
    """Queue의 job 하나"""

    kind: str
    payload: dict
    future: Future
    # 스트리밍 요청에서 증분 텍스트와 종료 센티널을 전달한다
    tokens: queue.Queue | None = None


# 런타임
class MLXSharedRuntime:
    """KLaVA-2를 한 번만 로드해 이미지 요청(/generate)과 텍스트 대화 요청(/chat)에 함께 쓴다.

    kava.serving.runtime.SharedRuntime 의 MLX 판. 시그니처와 반환 타입이 같다.
    """

    # 공개 시그니처는 torch 런타임과 같게 유지한다
    def __init__(self, ckpt_dir, device=None):
        # MLX는 디바이스를 선택하지 않지만 요청값은 진단용으로 보관한다
        self.requested_device = device
        self.device = "mlx"

        self.config = MLXRuntimeConfig.from_env(ckpt_dir)
        self.config.validate()

        if RESIZE_BACKEND != "numpy_aa": # pragma: no cover - 상수 변조 방지용 가드
            raise RuntimeError(
                f"RESIZE_BACKEND={RESIZE_BACKEND!r}: 'numpy_aa' 이외의 백엔드는 "
                "torchvision 참조와 픽셀 원소의 최대 14.5%에서 어긋납니다."
            )

        self.vlm = load_klava_mlx(
            lm_dir=self.config.model_dir,
            ckpt_dir=self.config.ckpt_dir,
            dtype=mx.bfloat16,
            verbose=False,
        )
        self.tokenizer = self.vlm.tokenizer
        self.meta = self.vlm.meta
        self.lm_format = read_lm_format(self.config.model_dir)
        source = "KLAVA_MLX_MODEL_DIR 로 직접 지정" if self.config.custom_model_dir else f"KLAVA_MLX_QUANT={self.config.quant}"
        print(f"[KLaVA] 언어 모델: {self.lm_format} ({source}) {self.config.model_dir}", flush=True)

        # MLX 전처리는 체크포인트 메타데이터의 비전 패치 수를 사용한다
        self.processor = None
        self.max_num_patches = self.vlm.max_num_patches
        self.lm_id = self.meta["exaone_id"]

        # 두 백엔드가 같은 지점에서 생성을 끝내는지 확인한다
        self.eos_check = self._check_eos()
        if not self.eos_check["ok"]:
            raise RuntimeError(f"EOS 불일치: {self.eos_check}")

        # 모델을 로드한 스레드에서 워커 시작 전에 생성 경로를 초기화한다
        self._warmup()

        self.queue = queue.Queue(maxsize=8)
        self.worker = threading.Thread(
            target=self.worker_loop, name="model-worker", daemon=True
        )
        self.worker.start()

    # 모델 초기화
    def _warmup(self) -> None:
        """워커를 시작하기 전에 현재 스레드에서 MLX 생성 상태를 초기화."""
        try:
            self.run_chat(
                [{"role": "user", "content": "안녕"}],
                temperature=0.0,
                max_new_tokens=1,
                enable_thinking=False,
            )
        except Exception as exc: # noqa: BLE001
            raise RuntimeError(
                "MLX 생성 워밍업이 실패했다. 모델은 로드됐지만 생성이 안 되는 "
                f"상태다: {type(exc).__name__}: {exc}\n"
                "KLAVA_BACKEND=torch 로 우회할 수 있다."
            ) from exc

    # EOS 확인
    def _check_eos(self) -> dict:
        try:
            eot = self.tokenizer.convert_tokens_to_ids(ENDOFTURN)
        except Exception as exc: # noqa: BLE001
            return {"ok": False, "reason": f"convert_tokens_to_ids 실패: {exc}"}
        try:
            mlx_eos = sorted(int(x) for x in self.tokenizer.eos_token_ids)
        except Exception as exc: # noqa: BLE001
            return {"ok": False, "reason": f"eos_token_ids 읽기 실패: {exc}",
                    "endofturn_id": eot}
        ok = eot is not None and eot in mlx_eos
        return {
            "ok": ok,
            "endofturn_id": eot,
            "mlx_eos_token_ids": mlx_eos,
            "reason": None if ok else f"{ENDOFTURN} 가 mlx eos_token_ids 에 없다",
        }

    # 캐시 정리
    def cleanup_device_cache(self):
        """MLX 연산을 동기화하고 사용하지 않는 메모리를 정리."""
        try:
            mx.synchronize()
            gc.collect()
            mx.clear_cache()
        except Exception as e: # noqa: BLE001
            print(f"[MLX cleanup warning] {e}", flush=True)

    # 작업 워커
    def worker_loop(self):
        while True:
            job: Job = self.queue.get() # queue에서 job 꺼내기
            if job is None: # 종료 신호
                self.queue.task_done()
                break

            # 스트리밍 요청에만 토큰 큐를 콜백으로 넘긴다
            on_token = None
            if job.tokens is not None:
                on_token = job.tokens.put

            try:
                if job.kind == "vlm": # KLaVA 요청인 경우
                    result = self.run_vlm(**job.payload, on_token=on_token)
                elif job.kind == "chat": # 텍스트 대화 요청인 경우
                    result = self.run_chat(**job.payload, on_token=on_token)
                else:
                    raise ValueError(f"알 수 없는 job: {job.kind}")
                job.future.set_result(result) # 완료시 future에 결과 기록
            except Exception as e: # noqa: BLE001
                job.future.set_exception(e) # error 발생 처리
            finally:
                if job.tokens is not None:
                    # 예외가 발생해도 대기 중인 소비자가 끝나도록 센티널을 보낸다
                    job.tokens.put(None)
                self.cleanup_device_cache()
                self.queue.task_done()

    def submit(self, kind: str, payload: dict) -> Future:
        """Queue에 job put"""
        future = Future()
        self.queue.put(Job(kind=kind, payload=payload, future=future))
        return future

    def run(self, kind: str, payload: dict, timeout: float | None = 600.0) -> str | dict:
        """job을 넣고 완료까지 기다린 후 결과를 반환"""
        return self.submit(kind, payload).result(timeout=timeout)

    def stream(
        self, kind: str, payload: dict, timeout: float | None = 600.0
    ) -> Iterator[str | StreamResult]:
        """증분 텍스트를 전달한 뒤 StreamResult로 마무리."""
        tokens: queue.Queue = queue.Queue() # maxsize 없음 = 무제한 (위 주석 참고)
        future: Future = Future()
        self.queue.put(Job(kind=kind, payload=payload, future=future, tokens=tokens))

        # timeout은 토큰마다가 아니라 스트림 전체에 적용한다
        deadline = None
        if timeout is not None:
            deadline = time.monotonic() + timeout

        while True:
            wait = None # None = 제한 없이 기다린다
            if deadline is not None:
                wait = max(0.0, deadline - time.monotonic())
            try:
                text = tokens.get(timeout=wait)
            except queue.Empty as exc:
                # 일반 요청과 같은 TimeoutError로 변환한다
                raise TimeoutError("모델 추론이 timeout 되었습니다.") from exc
            if text is None: # 센티널 = 생성 끝(성공이든 실패든)
                break
            yield text

        # 실패한 작업이면 future가 원래 예외를 다시 발생시킨다
        yield StreamResult(future.result())

    def shutdown(self, timeout: float = 10.0):
        """종료 신호(None)을 queue에 넣고 worker가 종료될 때까지 대기"""
        self.queue.put(None)
        self.worker.join(timeout=timeout)

    # sampler 설정
    def _sampler(self, temperature: float) -> Optional[Callable[[Any], Any]]:
        """temperature가 양수일 때 사용할 sampler를 생성."""
        if temperature is None or temperature <= 0:
            return None
        from mlx_lm.sample_utils import make_sampler # noqa: PLC0415

        return make_sampler(temp=float(temperature), top_p=TOP_P)

    def _decode(self, ids: list[int]) -> str:
        """torch 의 tokenizer.decode(..., skip_special_tokens=True).strip() 과 동일."""
        try:
            return self.tokenizer.decode(ids, skip_special_tokens=True).strip()
        except TypeError:
            return self.tokenizer.decode(ids).strip()

    # VLM 요청 처리
    def run_vlm(
        self,
        img_path: str,
        prompt: str,
        temperature: float = 0.1,
        max_new_tokens: int = 8192,
        history: list[dict] | None = None,
        enable_thinking: bool = True,
        on_token: Callable[[str], None] | None = None,
    ) -> dict:
        """이미지가 있는 단일 턴과 여러 턴 요청을 처리. think는 기본으로 켠다.

        반환: {"response", "reasoning", "think_closed"} (torch 런타임과 같은 형식).
        """
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens는 1 이상이어야 합니다.")

        out = self.vlm.generate(
            image_path=img_path,
            prompt=prompt,
            history=history,
            max_new_tokens=max_new_tokens,
            temperature=float(temperature),
            enable_thinking=enable_thinking,
            prefill_step_size=self.config.prefill_step_size,
            resize_backend=RESIZE_BACKEND,
            sampler=self._sampler(temperature),
            on_token=on_token,
            max_text_len=TRAIN_MAX_TEXT_LEN,
            stop_on_loop=True,
        )
        # 종료 토큰으로 멈췄으면 "stop", 토큰 한도로 멈췄으면 "length" 다
        return split_thinking(out.text, enable_thinking, finished=out.finish_reason == "stop")

    # 채팅 요청 처리
    def run_chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        temperature: float = 0.1,
        max_new_tokens: int = 8192,
        enable_thinking: bool = False,
        on_token: Callable[[str], None] | None = None,
    ) -> dict:
        """이미지가 없는 텍스트 대화 요청을 처리.

        이미지 요청과 같은 KLaVA 템플릿을 쓴다. 학습한 형식과 같고, 에이전트 입력 50문항
        실측(2026-11, think 켬)에서 원래 EXAONE 템플릿과 두 문항 차이로 비슷했다.
        """
        # lm_dir 토크나이저에는 원래 EXAONE-4.0 템플릿이 들어 있어 KLaVA 템플릿을 명시한다
        prompt_ids = self.tokenizer.apply_chat_template(
            messages,
            tools=tools,
            chat_template=self.vlm.chat_template,
            enable_thinking=enable_thinking,
            add_generation_prompt=True,
            tokenize=True,
        )
        prompt_ids = [int(t) for t in prompt_ids]
        max_new_tokens = generation_budget(max_new_tokens, len(prompt_ids))

        token_ids = self._generate_chat_ids(
            prompt_ids, max_new_tokens, temperature, on_token=on_token
        )

        # 종료 토큰으로 멈췄으면 마지막 토큰이 종료 토큰이다(한도로 멈추면 아니다)
        finished = bool(token_ids) and token_ids[-1] in self.tokenizer.eos_token_ids
        # 프롬프트를 제외한 새 토큰들만 slicing: MLX 는 애초에 새 토큰만 준다.
        text = self._decode(token_ids)
        return split_thinking(text, enable_thinking, finished=finished)

    def _generate_chat_ids(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float,
        on_token: Callable[[str], None] | None = None,
    ) -> list[int]:
        """생성된 토큰 id를 모으면서 증분 텍스트를 전달."""
        from mlx_lm import stream_generate # noqa: PLC0415

        if max_new_tokens <= 0:
            # torch 경로와 같이 새 토큰이 없으면 빈 결과를 반환한다
            return []

        gen_kwargs: dict[str, Any] = {
            "max_tokens": int(max_new_tokens),
            "prefill_step_size": self.config.prefill_step_size,
        }
        sampler = self._sampler(temperature)
        if sampler is not None:
            gen_kwargs["sampler"] = sampler

        token_ids: list[int] = []
        for resp in stream_generate(
            self.vlm.lm, self.tokenizer, mx.array(prompt_ids), **gen_kwargs
        ):
            token_ids.append(int(resp.token))
            if on_token is not None and resp.text:
                # 콜백이 죽어도 생성은 계속한다(model.emit_token docstring 참고).
                if not emit_token(on_token, resp.text):
                    on_token = None
            if is_repeating(token_ids):
                break # 같은 조각을 되풀이하면 한도까지 가지 않고 멈춘다(마지막 토큰이 종료 토큰이 아니게 된다)
        return token_ids

    # 진단 정보
    @property
    def lm(self):
        """torch 판 self.vlm.language_model 에 대응."""
        return self.vlm.lm

    def describe(self) -> dict:
        """로그와 상태 확인 및 테스트에 사용할 로드 정보를 반환."""
        return {
            "backend": "mlx",
            "runtime_class": type(self).__name__,
            "requested_device": self.requested_device,
            "device": self.device,
            "ckpt_dir": self.config.ckpt_dir,
            "model_dir": self.config.model_dir,
            "quant": self.config.quant,
            "custom_model_dir": self.config.custom_model_dir,
            "lm_format": self.lm_format,
            "marker_max_diff": self.vlm.marker_max_diff,
            "prefill_step_size": self.config.prefill_step_size,
            "resize_backend": RESIZE_BACKEND,
            "lm_id": self.lm_id,
            "max_num_patches": self.max_num_patches,
            "eos_check": self.eos_check,
            "top_p": TOP_P,
        }


# 드롭인 별칭. from klava_mlx.runtime import SharedRuntime 로도 쓸 수 있게 둔다.
SharedRuntime = MLXSharedRuntime
