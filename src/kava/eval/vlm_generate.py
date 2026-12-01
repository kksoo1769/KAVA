"""학습된 KLaVA로 이미지 설명과 답변을 생성."""
from __future__ import annotations

import argparse
import glob as _glob
import os

import torch
from safetensors.torch import load_file
from transformers import StoppingCriteria, StoppingCriteriaList
from kava.ckpt import load_meta
from kava.device import resolve_device
from kava.model_vlm import MARKER_EMBEDDINGS_FILE, build_vlm, load_marker_embeddings, IMAGE_TOKEN_INDEX
from kava.vision.siglip2 import Siglip2Config, build_siglip2_processor, siglip2_preprocess
from kava.data.tokenizer import load_klava_tokenizer, marker_token_ids
from kava.data.vlm import tokenizer_image_token
from kava.eval.vlm_prompt import (  # noqa: F401 (서빙이 split_thinking 을 여기서 import한다)
    build_vlm_messages, decided_no_tool_call, generation_budget, is_repeating, split_thinking,
)


class LoopStoppingCriteria(StoppingCriteria):
    """새로 생성한 토큰이 반복 고리(is_repeating)에 빠지면 생성을 멈춘다."""

    def __init__(self, prompt_len: int = 0):
        # input_ids 로 생성하면 프롬프트가 앞에 붙어 오고, inputs_embeds 로 생성하면 새 토큰만 온다
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores, **kwargs):
        looped = is_repeating(input_ids[0, self.prompt_len:].tolist())
        return torch.full((input_ids.shape[0],), looped, dtype=torch.bool, device=input_ids.device)


class NoToolCallStoppingCriteria(StoppingCriteria):
    """생각이 끝난 뒤 도구를 부르지 않는 답으로 정해지면(decided_no_tool_call) 생성을 멈춘다. MLX 경로와 같은 규칙이다."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, input_ids, scores, **kwargs):
        text = self.tokenizer.decode(input_ids[0], skip_special_tokens=True)
        decided = decided_no_tool_call(text)
        return torch.full((input_ids.shape[0],), decided, dtype=torch.bool, device=input_ids.device)


def stopping_criteria(tokenizer, stop_on_loop: bool, stop_without_tool_call: bool):
    """서빙이 켠 멈춤 조건들. 하나도 없으면 None."""
    criteria = []
    if stop_on_loop:
        criteria.append(LoopStoppingCriteria())
    if stop_without_tool_call:
        criteria.append(NoToolCallStoppingCriteria(tokenizer))
    return StoppingCriteriaList(criteria) if criteria else None


def load_checkpoint_weights(vlm, ckpt_dir: str, meta: dict, marker_ids: list[int] | None = None,
                            device=None) -> dict:
    """체크포인트 디렉터리의 가중치를 build_vlm으로 만든 모델에 올린다(추론 로드와 학습 --init_from이 함께 쓴다).

    projector, 미세조정한 vision 백본(있으면), LM(LoRA adapter 또는 full의 language_model.safetensors),
    표지 행 순서로 올린다. load_state_dict가 모델 쪽 dtype으로 복사하므로 fp32 학습 모델에는 저장된 fp32 값이
    그대로 들어간다. 반환: {"adapter", "ft_vision", "full_lm", "marker_ids"}.
    """
    has_adapter = bool(meta.get("lora")) and os.path.isdir(os.path.join(ckpt_dir, "adapter"))
    ft_vision = os.path.exists(os.path.join(ckpt_dir, "vision_encoder.safetensors"))
    full_lm = not has_adapter and meta.get("lm_mode") == "full"
    # projector
    proj = load_file(os.path.join(ckpt_dir, "projector.safetensors"))
    vlm.connector.load_state_dict({k: v for k, v in proj.items()}, strict=True)
    # fine-tuned vision 백본
    if ft_vision:
        vis = load_file(os.path.join(ckpt_dir, "vision_encoder.safetensors"))
        vlm.vision_encoder.backbone.load_state_dict({k: v for k, v in vis.items()}, strict=True)
    # LoRA adapter
    if has_adapter:
        from peft import PeftModel
        vlm.language_model = PeftModel.from_pretrained(
            vlm.language_model, os.path.join(ckpt_dir, "adapter")).to(device)
    elif full_lm:
        lm = load_file(os.path.join(ckpt_dir, "language_model.safetensors"))
        vlm.language_model.load_state_dict({k: v for k, v in lm.items()}, strict=True)
    # 표지 행: LM 가중치(어댑터 포함)를 올린 뒤에 써야 full 체크포인트의 값과도 일치한다
    saved_ids, marker_rows = load_marker_embeddings(os.path.join(ckpt_dir, MARKER_EMBEDDINGS_FILE), marker_ids)
    vlm.apply_marker_rows(saved_ids, marker_rows)
    return {"adapter": has_adapter, "ft_vision": ft_vision, "full_lm": full_lm, "marker_ids": saved_ids}


def load_vlm_for_inference(ckpt_dir: str, device=None, dtype=torch.bfloat16, verbose=True,
                           marker_ids: list[int] | None = None):
    """meta.json 기반으로 KLaVA를 추론용으로 복원. (vlm, meta) 반환.

    device=None이면 cuda: mps: cpu 순으로 자동 선택한다(KLAVA_DEVICE로 override).
    학습한 표지 행(marker_embeddings.safetensors)은 LM 입력 임베딩(tied lm_head)에 쓴다. marker_ids를 주면
    저장된 id가 토크나이저의 표지 id와 같은지 확인한다.
    """
    device = resolve_device(device)
    meta = load_meta(ckpt_dir)

    base_id = meta["exaone_id"]

    # SigLIP-2 NaFlex: HF 사전학습 로드(미세조정본 있으면 아래서 덮어씀).
    vlm = build_vlm(
        exaone_id=base_id,
        vision_backbone="siglip2",
        siglip_cfg=Siglip2Config(
            model_id=meta["siglip_model_id"],
            max_num_patches=int(meta["siglip_num_patches"])),
        lm_master_dtype=dtype, vis_master_dtype=dtype, con_master_dtype=dtype,
        device=device, attn_implementation="sdpa", verbose=verbose,
    )
    loaded = load_checkpoint_weights(vlm, ckpt_dir, meta, marker_ids=marker_ids, device=device)
    has_adapter, ft_vision, saved_ids = loaded["adapter"], loaded["ft_vision"], loaded["marker_ids"]
    vlm.eval()
    if verbose:
        print(f"[infer] ckpt={ckpt_dir} backbone={meta['vision_backbone']} device={device} "
              f"seq_len={meta['siglip_num_patches']} "
              f"adapter={has_adapter} ft_vision={ft_vision} markers={saved_ids}", flush=True)
    return vlm, meta


def _prepare_image_inputs(image_paths, siglip_proc, device):
    """이미지 n장: encode_images에 넘길 kwargs(자리표시 등장 순서).

    SigLIP-2 NaFlex: {"pixel_values": (n,N,768), "pixel_attention_mask": (n,N), "spatial_shapes": (n,2)}.
    """
    bundles = [siglip2_preprocess(path, siglip_proc) for path in image_paths]
    return {key: torch.stack([b[key] for b in bundles], dim=0).to(device)
            for key in ("pixel_values", "pixel_attention_mask", "spatial_shapes")}


def render_prompt_ids(tokenizer, messages: list[dict], tools: list[dict] | None = None, num_images: int = 1,
                      enable_thinking: bool = True) -> list[int]:
    """이미지 자리가 들어간 메시지를 KLaVA 템플릿으로 렌더하고 <image>를 IMAGE_TOKEN_INDEX로 바꾼다."""
    text = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    ids = tokenizer_image_token(text, tokenizer)
    image_token_count = ids.count(IMAGE_TOKEN_INDEX)
    if image_token_count != num_images:
        raise RuntimeError(
            f"KLaVA 프롬프트의 이미지 토큰 수({image_token_count})가 이미지 수({num_images})와 다릅니다.")
    return ids


def build_prompt_ids(tokenizer, prompt: str, history: list[dict] | None = None, num_images: int = 1,
                     enable_thinking: bool = True) -> list[int]:
    """이미지 질문(이전 대화 포함)의 생성 프롬프트 토큰."""
    messages = build_vlm_messages(prompt, history=history, num_images=num_images)
    return render_prompt_ids(tokenizer, messages, num_images=num_images, enable_thinking=enable_thinking)


def generate_text(
    vlm, tokenizer, image_path, prompt,
    siglip_proc=None, max_new_tokens=128, temperature=0.1, enable_thinking=True,
    device=None, history: list[dict] | None = None, return_finished: bool = False,
    max_text_len: int | None = None, stop_on_loop: bool = False,
):
    """이미지(1장 또는 경로 목록)와 완결된 대화 history로 다음 assistant 응답을 생성한다.

    think를 켜면(기본) 반환 텍스트는 "추론 </think> 답변" 형태다. split_thinking으로 나눈다.
    return_finished 를 켜면 (텍스트, 종료 토큰으로 끝났는지)를 돌려준다(서빙이 split_thinking 에 넘긴다).
    서빙은 max_text_len(학습 길이)과 stop_on_loop(반복 고리에서 멈춤)도 켠다. 평가는 기본값(끔)으로 부른다.
    """
    image_paths = [image_path] if isinstance(image_path, (str, os.PathLike)) else list(image_path)
    messages = build_vlm_messages(prompt, history=history, num_images=len(image_paths))
    return generate_from_messages(
        vlm, tokenizer, messages, image_paths, siglip_proc=siglip_proc, max_new_tokens=max_new_tokens,
        temperature=temperature, enable_thinking=enable_thinking, device=device,
        return_finished=return_finished, max_text_len=max_text_len, stop_on_loop=stop_on_loop,
    )


@torch.inference_mode()
def generate_from_messages(
    vlm, tokenizer, messages: list[dict], image_paths: list[str], tools: list[dict] | None = None,
    siglip_proc=None, max_new_tokens=128, temperature=0.1, enable_thinking=True,
    device=None, return_finished: bool = False,
    max_text_len: int | None = None, stop_on_loop: bool = False, stop_without_tool_call: bool = False,
):
    """이미지 자리가 들어간 메시지(build_vlm_messages 나 build_chat_messages 의 결과)로 다음 assistant 응답을 생성한다.

    image_paths 는 이미지 자리가 나오는 순서이며, 비어 있으면 텍스트만 있는 대화다. 반환은 generate_text 와 같다.
    """
    device = resolve_device(device)
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens는 1 이상이어야 합니다.")

    # 텍스트 인코딩(KLaVA 챗 템플릿 + <image>: IMAGE_TOKEN_INDEX)
    ids = render_prompt_ids(tokenizer, messages, tools=tools, num_images=len(image_paths),
                            enable_thinking=enable_thinking)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attn = torch.ones_like(input_ids)

    # 학습과 같은 encode_images와 _merge를 사용한다(이미지가 없으면 텍스트 임베딩만 남는다)
    if image_paths:
        image_inputs = _prepare_image_inputs(image_paths, siglip_proc, device)
        image_embeds, img_token_mask = vlm.encode_images(**image_inputs)
        inputs_embeds, _, keep = vlm._merge(input_ids, attn, None, image_embeds, img_token_mask,
                                            image_counts=[len(image_paths)])
    else:
        inputs_embeds, _, keep = vlm._merge(input_ids, attn, None, None)
    position_ids = (keep.cumsum(-1) - 1).clamp(min=0)

    lm = vlm.language_model
    prompt_tokens = int(keep[0].sum().item())
    context_limit = getattr(lm.config, "max_position_embeddings", None)
    if context_limit is not None:
        remaining = int(context_limit) - prompt_tokens
        if remaining < 1:
            raise ValueError(
                f"멀티 턴 입력이 모델 컨텍스트 한도({context_limit})를 초과했습니다. "
                "오래된 대화 턴을 줄여 주세요."
            )
        max_new_tokens = min(max_new_tokens, remaining)
    if max_text_len is not None:
        # ids 는 이미지 자리를 1토큰으로 센 텍스트 토큰이라 학습의 max_len 과 같은 기준이다
        max_new_tokens = generation_budget(max_new_tokens, len(ids))

    eot = tokenizer.convert_tokens_to_ids("[|endofturn|]")
    gen = lm.generate(
        inputs_embeds=inputs_embeds, attention_mask=keep, position_ids=position_ids,
        max_new_tokens=max_new_tokens,
        do_sample=(temperature > 0), temperature=(temperature or None),
        top_p=0.95 if temperature > 0 else None,
        eos_token_id=eot,
        pad_token_id=tokenizer.pad_token_id,
        stopping_criteria=stopping_criteria(tokenizer, stop_on_loop, stop_without_tool_call),
    )
    # inputs_embeds 경로의 generate는 새 토큰만 반환한다.
    out = tokenizer.decode(gen[0], skip_special_tokens=True).strip()
    if return_finished:
        return out, bool((gen[0] == eot).any())
    return out


_IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def collect_images(image, image_dir):
    """파일이나 글롭으로 받은 이미지를 디렉터리 입력과 합쳐 정렬."""
    paths: list[str] = []
    for it in (image or []):
        if any(ch in it for ch in "*?["):
            paths.extend(_glob.glob(it))
        else:
            paths.append(it)
    if image_dir:
        for f in sorted(os.listdir(image_dir)):
            if f.lower().endswith(_IMG_EXTS):
                paths.append(os.path.join(image_dir, f))
    # 중복 제거 + 파일명 자연 정렬(img2 < img10)
    seen, uniq = set(), []
    for p in paths:
        if p not in seen:
            seen.add(p); uniq.append(p)

    import re
    def natkey(p):
        return [int(t) if t.isdigit() else t.lower()
                for t in re.split(r"(\d+)", os.path.basename(p))]
    return sorted(uniq, key=natkey)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", action="append")
    ap.add_argument("--image_dir", default=None)
    ap.add_argument("--prompt", default="이 이미지를 한국어로 설명해 주세요.")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.1)
    # think는 기본으로 켠다. --no-enable_thinking으로 끈다.
    ap.add_argument("--enable_thinking", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--joint", action="store_true",
                    help="모든 이미지를 한 프롬프트에 함께 넣는다(2장 이상이면 Picture k 줄). 기본은 이미지마다 따로 생성한다.")
    args = ap.parse_args()

    images = collect_images(args.image, args.image_dir)
    if not images:
        raise SystemExit("이미지가 없습니다: --image 또는 --image_dir 를 확인하세요.")

    device = resolve_device()
    tokenizer = load_klava_tokenizer()
    vlm, meta = load_vlm_for_inference(args.ckpt, device=device, marker_ids=marker_token_ids(tokenizer)) # 모델은 1회만 로드
    siglip_proc = build_siglip2_processor(
        meta["siglip_model_id"],
        max_num_patches=int(meta["siglip_num_patches"]))
    groups = [images] if args.joint else [[img] for img in images]
    mode = "한 프롬프트" if args.joint else "순차 처리"
    print(f"\n[batch] {len(images)}개 이미지 {mode} (device={device}, think={args.enable_thinking}, "
          f"prompt='{args.prompt}')\n" + "=" * 60)
    for i, group in enumerate(groups, 1):
        try:
            out = split_thinking(generate_text(
                vlm, tokenizer, group, args.prompt,
                siglip_proc=siglip_proc, max_new_tokens=args.max_new_tokens,
                temperature=args.temperature, enable_thinking=args.enable_thinking,
                device=device,
            ), args.enable_thinking)
            cap = out["response"] if out["think_closed"] else "<think가 닫히지 않음>"
            if out["reasoning"]:
                cap = f"{cap}\n       think: {out['reasoning']}"
        except Exception as e:
            cap = f"<생성 실패: {e}>"
        names = ", ".join(os.path.basename(p) for p in group)
        print(f"[{i:2d}/{len(groups)}] {names}\n       : {cap}", flush=True)
    print("=" * 60)


if __name__ == "__main__":
    main()
