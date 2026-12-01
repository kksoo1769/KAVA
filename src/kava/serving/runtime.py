from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Callable


import gc
import torch


from kava.data.tokenizer import load_klava_tokenizer, marker_token_ids
from kava.device import resolve_device
from kava.eval.vlm_generate import (
    generate_from_messages, generate_text, load_vlm_for_inference, split_thinking,
)
from kava.eval.vlm_prompt import TRAIN_MAX_TEXT_LEN, build_chat_messages, check_tools
from kava.serving.protocol import StreamResult
from kava.vision.siglip2 import build_siglip2_processor


@dataclass
class Job:
    """Queue의 job 하나"""
    kind: str
    payload: dict
    future: Future

class SharedRuntime:
    """KLaVA-2를 한 번만 로드해 이미지 요청(/generate)과 텍스트 대화 요청(/chat)에 함께 쓴다."""
    def __init__(self, ckpt_dir, device=None):
        device = resolve_device(device)
        # 이미지 요청과 텍스트 대화 요청 모두 학습한 KLaVA 템플릿을 쓴다(이유는 klava_mlx/runtime.py 의 run_chat 참고)
        self.tokenizer = load_klava_tokenizer()
        self.vlm, self.meta = load_vlm_for_inference(
            ckpt_dir, device=device, dtype=torch.bfloat16, verbose=False,
            marker_ids=marker_token_ids(self.tokenizer))
        if self.meta.get("lm_mode") != "full":
            raise ValueError(
                f"KLaVA-2 체크포인트만 지원한다: {ckpt_dir} 의 meta.json lm_mode={self.meta.get('lm_mode')!r} "
                "(KLaVA-2는 'full'). KLaVA-1(LoRA 어댑터) 경로는 더 이상 지원하지 않는다.")
        self.processor = build_siglip2_processor(
            self.meta["siglip_model_id"], int(self.meta["siglip_num_patches"]))
        self.device = device

        self.queue = queue.Queue(maxsize=8)
        self.worker = threading.Thread(target=self.worker_loop, name="model-worker", daemon=True)
        self.worker.start()

    def cleanup_device_cache(self):
        if not str(self.device).startswith("mps"):
            return

        try:
            torch.mps.synchronize()
            gc.collect()
            torch.mps.empty_cache()
        except Exception as e:
            print(f"[MPS cleanup warning] {e}", flush=True)

    def worker_loop(self):
        while True:
            job: Job = self.queue.get() # queue에서 job 꺼내기
            if job is None: # 종료 신호
                self.queue.task_done()
                break
            
            try:
                if job.kind == "vlm": # KLaVA 요청인 경우
                    result = self.run_vlm(**job.payload)
                elif job.kind == "chat": # 텍스트 대화 요청인 경우
                    result = self.run_chat(**job.payload)
                else:
                    raise ValueError(f"알 수 없는 job: {job.kind}")
                job.future.set_result(result) # 완료시 future에 결과 기록
            except Exception as e:
                job.future.set_exception(e) # error 발생 처리
            finally:
                self.cleanup_device_cache()
                self.queue.task_done()
    
    def submit(self, kind: str, payload: dict) -> Future:
        """Queue에 job put"""
        future = Future()
        self.queue.put(Job(kind=kind, payload=payload, future=future))
        return future

    def run(self, kind: str, payload: dict, timeout: float | None = 600.) -> str | dict:
        """작업을 큐에 넣고 완료된 결과를 반환."""
        return self.submit(kind, payload).result(timeout=timeout)

    def stream(
        self, kind: str, payload: dict, timeout: float | None = 600.0
    ) -> Iterator[str | StreamResult]:
        """완성된 torch 결과를 한 번에 전달하고 StreamResult로 마무리."""
        result = self.run(kind, payload, timeout=timeout)
        # 화면에 표시할 텍스트만 전달한다
        text = result if isinstance(result, str) else result.get("response", "")
        if text:
            yield text
        yield StreamResult(result)

    def shutdown(self, timeout: float = 10.):
        """종료 신호(None)을 queue에 넣고 worker가 종료될 때까지 대기"""
        self.queue.put(None)
        self.worker.join(timeout=timeout) # timeout 또는 종료까지 대기

    def run_vlm(
        self,
        img_path: str, prompt: str,
        temperature: float = .1, max_new_tokens: int = 8192,
        history: list[dict] | None = None,
        enable_thinking: bool = True,
        on_token: Callable[[str], None] | None = None,
    ) -> dict:
        """KLaVA의 단일 턴과 여러 턴 요청을 처리. think는 기본으로 켠다.

        torch 백엔드는 토큰 스트리밍을 지원하지 않아 on_token을 사용하지 않는다.
        반환: {"response", "reasoning", "think_closed"} (chat과 같은 형식).
        """
        text, finished = generate_text(
            self.vlm, self.tokenizer, img_path, prompt,
            siglip_proc=self.processor,
            max_new_tokens=max_new_tokens, temperature=temperature,
            device=self.device, history=history, enable_thinking=enable_thinking,
            return_finished=True, max_text_len=TRAIN_MAX_TEXT_LEN, stop_on_loop=True,
        )
        return split_thinking(text, enable_thinking, finished=finished)

    def run_chat(
        self,
        messages: list[dict], tools: list[dict] | None = None,
        temperature: float = .1, max_new_tokens: int = 8192,
        enable_thinking: bool = False,
        on_token: Callable[[str], None] | None = None,
        stop_without_tool_call: bool = False,
    ) -> dict:
        """메시지 목록 요청을 처리. 도구 호출과 결과, 이미지(입력 이미지와 확대본 합계 3장까지)를 함께 받는다.

        이미지 자리는 MLX 런타임과 같은 규칙으로 서버가 넣는다(kava.eval.vlm_prompt.build_chat_messages).
        torch 백엔드는 토큰 스트리밍을 지원하지 않아 on_token을 사용하지 않는다.
        """
        check_tools(tools)
        messages, image_paths = build_chat_messages(messages)
        text, finished = generate_from_messages(
            self.vlm, self.tokenizer, messages, image_paths, tools=tools,
            siglip_proc=self.processor,
            max_new_tokens=max_new_tokens, temperature=temperature,
            device=self.device, enable_thinking=enable_thinking,
            return_finished=True, max_text_len=TRAIN_MAX_TEXT_LEN, stop_on_loop=True,
            stop_without_tool_call=stop_without_tool_call,
        )
        return split_thinking(text, enable_thinking, finished=finished)

    @property
    def lm(self):
        return self.vlm.language_model
