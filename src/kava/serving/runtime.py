from __future__ import annotations

import queue
import threading
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable


import gc
import torch
from peft import PeftModel
from transformers import StoppingCriteriaList


from kava.data.tokenizer import load_klava_tokenizer, load_tokenizer, marker_token_ids
from kava.device import resolve_device
from kava.eval.vlm_generate import (
    LoopStoppingCriteria, generate_text, generation_budget, load_vlm_for_inference, split_thinking,
)
from kava.eval.vlm_prompt import TRAIN_MAX_TEXT_LEN
from kava.serving.protocol import StreamResult
from kava.vision.siglip2 import build_siglip2_processor


@dataclass
class Job:
    """Queue의 job 하나"""
    kind: str
    payload: dict
    future: Future

class SharedRuntime:
    """EXAONE을 한 번만 로드하여 KLaVA(adapter on)와 Supervisor(adapter off)에 공유"""
    def __init__(self, ckpt_dir, device=None):
        device = resolve_device(device)
        # KLaVA 요청은 KLaVA 템플릿을 쓴다. 감독 대화는 KLaVA-1이면 원래 EXAONE-4.0 템플릿,
        # KLaVA-2(전체 미세조정)이면 KLaVA 템플릿을 쓴다(이유는 klava_mlx/runtime.py 의 run_chat 참고)
        self.tokenizer = load_tokenizer()
        self.vlm_tokenizer = load_klava_tokenizer()
        self.vlm, self.meta = load_vlm_for_inference(
            ckpt_dir, device=device, dtype=torch.bfloat16, verbose=False,
            marker_ids=marker_token_ids(self.vlm_tokenizer))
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
                elif job.kind == "chat": # Supervisor 요청인 경우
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
            self.vlm, self.vlm_tokenizer, img_path, prompt,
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
    ) -> dict:
        """배치 크기 1의 Supervisor 요청을 처리.

        torch 백엔드는 토큰 스트리밍을 지원하지 않아 on_token을 사용하지 않는다.
        """
        # 어댑터가 없는 KLaVA-2는 학습한 KLaVA 템플릿, 어댑터를 끄는 KLaVA-1은 원래 템플릿을 쓴다
        chat_tokenizer = self.vlm_tokenizer if self.meta.get("lm_mode") == "full" else self.tokenizer
        encoded = chat_tokenizer.apply_chat_template(
            messages, tools=tools, enable_thinking=enable_thinking,
            add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(self.device)
        input_ids, attn_mask = encoded["input_ids"], encoded["attention_mask"]
        max_new_tokens = generation_budget(max_new_tokens, input_ids.shape[1])
        do_sample = temperature > 0

        adapter_off = (self.lm.disable_adapter() if isinstance(self.lm, PeftModel) else nullcontext())
        # 표지 행도 원래 값으로 되돌려 감독 대화가 원래 LM을 쓰게 한다(full 체크포인트는 그대로다)
        with adapter_off, self.vlm.base_marker_rows():
            out = self.lm.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample, temperature=temperature if do_sample else None,
                top_p=.95 if do_sample else None,
                eos_token_id=self.tokenizer.convert_tokens_to_ids("[|endofturn|]"),
                pad_token_id=self.tokenizer.pad_token_id,
                # 반복 고리에 빠지면 한도까지 가지 않고 멈춘다
                stopping_criteria=StoppingCriteriaList([LoopStoppingCriteria(input_ids.shape[1])]),
            )
        
        # 프롬프트를 제외한 새 토큰들만 slicing
        new_tokens = out[0, input_ids.shape[1]:]
        # 종료 토큰이 나왔으면 모델이 스스로 턴을 끝낸 것이다(한도로 멈추면 나오지 않는다)
        eot = self.tokenizer.convert_tokens_to_ids("[|endofturn|]")
        finished = bool((new_tokens == eot).any())
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return split_thinking(text, enable_thinking, finished=finished)
        
    @property
    def lm(self):
        return self.vlm.language_model
