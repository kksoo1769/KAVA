"""KLaVA builder"""

from __future__ import annotations

import os
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM

from kava.device import resolve_attn_implementation, resolve_device
from kava.vision.siglip2 import Siglip2Config, build_siglip2_tower, Siglip2VisionTower
from kava.data.vlm import IGNORE_INDEX, IMAGE_TOKEN_INDEX


EXAONE_ID = "LGAI-EXAONE/EXAONE-4.0-1.2B"

# 학습한 표지 토큰 임베딩 행(kava.data.tokenizer.marker_token_ids). 모든 학습 모드의 체크포인트에 저장한다.
MARKER_EMBEDDINGS_FILE = "marker_embeddings.safetensors"


def save_marker_embeddings(path: str, token_ids: list[int], rows: torch.Tensor) -> None:
    """표지 행을 token id와 함께 fp32로 저장한다."""
    rows = rows.detach().to(torch.float32).cpu().contiguous()
    if rows.ndim != 2 or rows.shape[0] != len(token_ids):
        raise ValueError(f"marker rows {tuple(rows.shape)} do not match token ids {list(token_ids)}")
    save_file({"token_ids": torch.tensor(list(token_ids), dtype=torch.int64), "embeddings": rows}, path)


def load_marker_embeddings(path: str, token_ids: list[int] | None = None) -> tuple[list[int], torch.Tensor]:
    """저장된 표지 행을 읽는다. token_ids를 주면 저장된 id와 같은지 확인한다."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"표지 임베딩 파일이 없습니다: {path}. 새 형식(KLaVA 템플릿) 체크포인트는 이 파일을 항상 저장합니다.")
    state = load_file(path)
    ids = [int(i) for i in state["token_ids"].tolist()]
    rows = state["embeddings"].to(torch.float32)
    if rows.ndim != 2 or rows.shape[0] != len(ids):
        raise ValueError(f"{path}: embeddings {tuple(rows.shape)} do not match token ids {ids}")
    if token_ids is not None and list(token_ids) != ids:
        raise ValueError(f"{path}: saved marker ids {ids} != tokenizer marker ids {list(token_ids)}")
    return ids, rows


@torch.no_grad()
def mean_marker_rows(language_model: nn.Module, count: int) -> torch.Tensor:
    """저장된 값이 없을 때의 결정적 초기값: 전체 입력 임베딩 행의 평균(fp32)을 count개 복제한다."""
    weight = language_model.get_input_embeddings().weight
    return weight.mean(dim=0, dtype=torch.float32, keepdim=True).repeat(count, 1)


def build_connector(vision_hidden: int, lm_hidden: int) -> nn.Sequential:
    # MLP만 사용
    return nn.Sequential(
        nn.Linear(vision_hidden, lm_hidden),
        nn.GELU(),
        nn.Linear(lm_hidden, lm_hidden)
    )


class KLaVA(nn.Module):
    """비전 인코더 + MLP 커넥터 + EXAONE-4.0-1.2B LM."""

    def __init__(
        self,
        language_model: nn.Module, # Exaone4ForCausalLM 또는 PEFT 모델
        vision_encoder: Siglip2VisionTower,
        lm_hidden: int,
    ):
        super().__init__()
        self.language_model = language_model
        self.vision_encoder = vision_encoder
        self.connector = build_connector(vision_encoder.hidden_size, lm_hidden)
        self.lm_hidden = lm_hidden
        self.train_vision = False # Stage 1: freeze, Stage 2: unfreeze
        # 표지 토큰 id와, LM을 직접 학습하지 않는 모드(align, freeze_lm, LoRA)에서 학습하는 그 행들의 fp32 사본
        self.marker_ids: list[int] = []
        self.register_parameter("marker_embeds", None)
        # 학습 속도 설정(train/vlm.py가 켠다). 둘 다 손실과 gradient를 바꾸지 않는다.
        # supervised_logits_only: 라벨이 있는 위치에서만 출력층과 교차 엔트로피를 계산한다(logits는 반환하지 않음).
        # pack_sequences: 위 설정과 함께, micro batch의 표본을 패딩 없이 한 줄로 이어 FlashAttention-2 가변 길이로 계산한다.
        self.supervised_logits_only = False
        self.pack_sequences = False
        # loss_chunk_tokens > 0: 라벨 위치의 출력층과 교차 엔트로피를 이 개수씩 나눠 계산하고, 역전파 때 logits를
        #   다시 계산한다(긴 답변이 모인 배치의 (위치 × 어휘) fp32 텐서를 피한다). 값은 같다.
        # adaptive_ac_tokens > 0: LM 층의 activation checkpointing을 micro batch 토큰 수가 이 값보다 클 때만 켠다
        #   (gradient_checkpointing_enable로 함수를 붙여 둔 뒤 층의 플래그만 바꾼다). gradient는 같다.
        self.loss_chunk_tokens = 0
        self.adaptive_ac_tokens = 0
        # 교사 증류(train/vlm.py가 cfg.kd_alpha로 정한다). last_kd_loss는 마지막 micro batch의 교사 표본 항 평균(기록용)
        self.kd_alpha = 0.5
        self.last_kd_loss = None
        self._ac_layers: list[nn.Module] | None = None

        # Freeze
        for p in self.vision_encoder.parameters():
            p.requires_grad_(False)
        self.vision_encoder.eval()

    # 표지 토큰 임베딩 행
    def enable_marker_training(self, token_ids: list[int], rows: torch.Tensor) -> None:
        """LM 가중치를 직접 학습하지 않는 모드에서 표지 행만 학습한다.

        bf16 기준 임베딩에 gradient mask를 거는 대신 fp32 사본 (k, D)만 파라미터로 둔다. bf16 행은 작은 lr의
        갱신을 반올림으로 잃고, 전체 어휘 크기의 gradient와 AdamW 상태가 필요 없어진다. 입력 쪽은 _merge가,
        tied lm_head 쪽은 출력 hook이 같은 사본으로 바꾸므로 tied 행을 학습하는 것과 같다. 나머지 행은
        optimizer에 들어가지 않으므로 weight decay나 모멘텀으로 바뀌지 않는다.
        """
        emb = self.language_model.get_input_embeddings()
        rows = rows.detach().to(device=emb.weight.device, dtype=torch.float32)
        if rows.shape != (len(token_ids), emb.weight.shape[1]):
            raise ValueError(f"marker rows {tuple(rows.shape)} != ({len(token_ids)}, {emb.weight.shape[1]})")
        self.marker_ids = list(token_ids)
        self.marker_embeds = nn.Parameter(rows.clone())
        out = self.language_model.get_output_embeddings()
        if getattr(self, "_marker_hook", None) is None and out is not None and out.weight is emb.weight:
            self._marker_hook = out.register_forward_hook(self._marker_logits)

    def _marker_logits(self, module, args, output):
        """tied lm_head 출력에서 표지 열을 fp32 사본으로 계산한 값으로 바꾼다(제자리 수정)."""
        hidden = args[0]
        cols = F.linear(hidden, self.marker_embeds.to(hidden.dtype))
        index = torch.as_tensor(self.marker_ids, device=output.device)
        output[..., index] = cols.to(output.dtype)
        return output

    def _embed_text(self, embed_tokens, ids: torch.Tensor) -> torch.Tensor:
        """텍스트 토큰 임베딩. 표지 행을 학습 중이면 그 자리를 fp32 사본으로 바꾼다."""
        emb = embed_tokens(ids.clamp_min(0))
        rows = getattr(self, "marker_embeds", None)
        if rows is None or ids.numel() == 0:
            return emb
        hit = ids.unsqueeze(-1) == torch.as_tensor(self.marker_ids, device=ids.device) # (n, k)
        pick = rows[hit.long().argmax(dim=-1)].to(emb.dtype)
        return torch.where(hit.any(dim=-1, keepdim=True), pick, emb)

    @torch.no_grad()
    def apply_marker_rows(self, token_ids: list[int], rows: torch.Tensor) -> None:
        """표지 행을 LM 입력 임베딩(tied lm_head와 공유)에 직접 쓴다. full 학습의 시작값과 추론 로드에 쓴다.

        처음 쓰기 전의 행을 보관해 base_marker_rows()가 adapter를 끈 감독 대화에서 되돌릴 수 있게 한다.
        """
        weight = self.language_model.get_input_embeddings().weight
        if rows.shape != (len(token_ids), weight.shape[1]):
            raise ValueError(f"marker rows {tuple(rows.shape)} != ({len(token_ids)}, {weight.shape[1]})")
        index = torch.as_tensor(list(token_ids), device=weight.device)
        if getattr(self, "_base_marker_rows", None) is None:
            self._base_marker_rows = weight[index].clone()
        weight[index] = rows.to(device=weight.device, dtype=weight.dtype)
        self.marker_ids = list(token_ids)

    @torch.no_grad()
    def marker_rows(self) -> torch.Tensor:
        """현재 표지 행(fp32, CPU). 학습 사본이 있으면 그것이고, 없으면 LM 입력 임베딩의 행이다."""
        if not self.marker_ids:
            raise RuntimeError("marker token ids are not set")
        if self.marker_embeds is not None:
            return self.marker_embeds.detach().to(torch.float32).cpu().clone()
        weight = self.language_model.get_input_embeddings().weight
        return weight[torch.as_tensor(self.marker_ids, device=weight.device)].to(torch.float32).cpu()

    @torch.no_grad()
    def set_marker_rows(self, rows: torch.Tensor) -> None:
        """저장된 표지 행으로 현재 값을 덮어쓴다(resume)."""
        if self.marker_embeds is not None:
            if rows.shape != self.marker_embeds.shape:
                raise ValueError(f"marker rows {tuple(rows.shape)} != {tuple(self.marker_embeds.shape)}")
            self.marker_embeds.copy_(rows.to(self.marker_embeds))
        else:
            self.apply_marker_rows(self.marker_ids, rows)

    @contextmanager
    def base_marker_rows(self):
        """apply_marker_rows 이전의 행으로 잠시 되돌린다(adapter를 끈 감독 대화가 원래 LM을 쓰도록)."""
        base = getattr(self, "_base_marker_rows", None)
        if base is None:
            yield
            return
        weight = self.language_model.get_input_embeddings().weight
        index = torch.as_tensor(self.marker_ids, device=weight.device)
        with torch.no_grad():
            trained = weight[index].clone()
            weight[index] = base
        try:
            yield
        finally:
            with torch.no_grad():
                weight[index] = trained

    def set_trainable(
        self,
        train_lm: bool | None = False,
        train_projector: bool = True,
        train_vision: bool = False
    ):
        """학습 단계에 맞춰 모델 구성 요소를 활성화."""
        self.train_vision = train_vision
        # 학습 단계에 맞춰 사전학습 백본의 고정 여부를 바꾼다
        for p in self.vision_encoder.backbone.parameters():
            p.requires_grad_(train_vision)
        if train_vision:
            self.vision_encoder.train()
        else:
            self.vision_encoder.eval()
        for p in self.connector.parameters():
            p.requires_grad_(train_projector)
        if train_lm is not None:
            for p in self.language_model.parameters():
                p.requires_grad_(train_lm)

    def encode_images(
        self,
        pixel_values: torch.Tensor,
        pixel_attention_mask: torch.Tensor | None = None,
        spatial_shapes: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """이미지를 시각 토큰 임베딩과 토큰 마스크로 변환."""
        device = pixel_values.device.type
        with torch.autocast(
            device_type=device,
            dtype=torch.bfloat16,
        ):
            feats, token_mask = self.vision_encoder.encode(
                pixel_values, pixel_attention_mask=pixel_attention_mask,
                spatial_shapes=spatial_shapes, frozen=not self.train_vision,
            ) # feats: (B, P, Cv)
        P = feats.shape[1]
        assert P == self.vision_encoder.num_patches, (
            f"vision tokens {P} != expected {self.vision_encoder.num_patches}"
        )
        feats = feats.to(self.connector[0].weight.dtype)
        return self.connector(feats), token_mask # (B, P, D), (B, P) | None

    def _merge(self, input_ids, attention_mask, labels, image_embeds, image_token_mask=None,
               image_counts=None):
        """오른쪽 패딩을 제외한 텍스트에 유효한 시각 토큰을 삽입하고 다시 오른쪽 패딩한다.

        image_counts가 없으면 기존 계약(행 b의 첫 자리표시 하나에 image_embeds[b])을 따른다.
        있으면 image_embeds는 배치 전체 이미지를 행 순서로 펼친 것이고, 행 b는 자기 몫
        image_counts[b]개를 자리표시 등장 순서대로 하나씩 채운다. 개수가 다르면 오류다.
        """
        merged_embeds, merged_labels = self._merge_rows(
            input_ids, attention_mask, labels, image_embeds, image_token_mask, image_counts)
        B, D, device = input_ids.shape[0], self.lm_hidden, input_ids.device
        emb_dtype = merged_embeds[0].dtype
        lens = [e.shape[0] for e in merged_embeds]
        L = max(lens)
        out_emb = torch.zeros(B, L, D, device=device, dtype=emb_dtype)
        out_keep = torch.zeros(B, L, dtype=torch.long, device=device)
        out_lab = (torch.full((B, L), IGNORE_INDEX, device=device, dtype=torch.long)
                   if labels is not None else None)
        for b in range(B):
            n = lens[b]
            out_emb[b, :n] = merged_embeds[b]
            out_keep[b, :n] = 1
            if out_lab is not None and merged_labels[b] is not None:
                out_lab[b, :n] = merged_labels[b]
        return out_emb, out_lab, out_keep

    def _merge_rows(self, input_ids, attention_mask, labels, image_embeds, image_token_mask=None,
                    image_counts=None):
        """행마다 시각 토큰을 끼운 (임베딩, 라벨)을 패딩 없이 만든다. 규칙은 _merge와 같다."""
        B = input_ids.shape[0]
        device = input_ids.device
        embed_tokens = self.language_model.get_input_embeddings()
        emb_dtype = image_embeds.dtype if image_embeds is not None else embed_tokens.weight.dtype
        if image_counts is not None:
            counts = [int(c) for c in image_counts]
            if len(counts) != B or (image_embeds is not None and sum(counts) != image_embeds.shape[0]):
                raise ValueError(f"image_counts {counts} != embedded images "
                                 f"{None if image_embeds is None else image_embeds.shape[0]}")
            offsets = [sum(counts[:b]) for b in range(B)]

        def visual(index):
            # 백본에 맞춰 유효한 시각 토큰만 선택한다
            return (image_embeds[index][image_token_mask[index].bool()]
                    if image_token_mask is not None else image_embeds[index])

        merged_embeds: list[torch.Tensor] = []
        merged_labels: list[torch.Tensor | None] = []
        for b in range(B):
            real = int(attention_mask[b].sum().item()) # 우패딩이라 앞 real개가 실제 토큰
            ids = input_ids[b, :real]
            lab = labels[b, :real] if labels is not None else None
            img_pos = (ids == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]
            if image_counts is not None:
                if img_pos.numel() != counts[b]:
                    raise ValueError(f"row {b}: {img_pos.numel()} image markers but {counts[b]} images")
                slots = [(int(p), offsets[b] + k) for k, p in enumerate(img_pos.tolist())]
            elif img_pos.numel() == 0 or image_embeds is None:
                slots = []
            elif img_pos.numel() > 1:
                # 여러 이미지는 image_counts로만 정렬할 수 있다. 조용히 첫 자리만 채우지 않는다.
                raise ValueError(f"row {b}: {img_pos.numel()} image markers require image_counts")
            else:
                slots = [(int(img_pos[0]), b)]
            if not slots:
                # 이미지 없는(순수 텍스트) 행: 그대로 임베딩.
                cur_emb = self._embed_text(embed_tokens, ids).to(emb_dtype)
                cur_lab = lab
            else:
                pieces, lab_pieces, start = [], [], 0
                for p, index in slots:
                    img_toks = visual(index)
                    pieces += [self._embed_text(embed_tokens, ids[start:p]).to(emb_dtype), img_toks]
                    if lab is not None:
                        lab_pieces += [lab[start:p], torch.full((img_toks.shape[0],), IGNORE_INDEX,
                                                                dtype=lab.dtype, device=device)]
                    start = p + 1
                pieces.append(self._embed_text(embed_tokens, ids[start:]).to(emb_dtype))
                cur_emb = torch.cat(pieces, dim=0)
                cur_lab = torch.cat([*lab_pieces, lab[start:]], dim=0) if lab is not None else None
            merged_embeds.append(cur_emb)
            merged_labels.append(cur_lab)
        return merged_embeds, merged_labels

    def _decoder(self) -> nn.Module:
        """출력층 앞의 EXAONE 본체(Exaone4Model). PEFT로 감싼 경우에도 같은 모듈을 돌려준다."""
        lm = self.language_model
        base = lm.get_base_model() if hasattr(lm, "get_base_model") else lm
        return base.model

    def _can_pack(self) -> bool:
        return getattr(self.language_model.config, "_attn_implementation", None) == "flash_attention_2"

    def _supervised_loss(self, hidden: torch.Tensor, targets: torch.Tensor, kd: dict | None = None) -> torch.Tensor:
        """라벨이 있는 위치에서만 출력층과 교차 엔트로피를 계산한다.

        targets는 이미 한 칸 당긴 다음 토큰이다. HF ForCausalLMLoss(logits를 float로 올리고, 무시 토큰을 뺀
        평균)와 같은 값이다. 표지 행을 학습하는 모드의 출력 hook도 이 출력층 호출에 그대로 적용된다.
        kd(collate_vlm의 kd_ids, kd_w, kd_mask, kd_lab)가 있으면 라벨 위치를 같은 순서로 펼친 교사 표본으로,
        kd_mask 위치의 토큰 손실을 (1 - kd_alpha) * CE + kd_alpha * CE(교사 표본 분포)로 바꾼다. 평균은 그대로
        모든 라벨 토큰에 대해 낸다.
        """
        keep = targets != IGNORE_INDEX
        if not bool(keep.any()):
            return hidden.sum() * 0.0
        h, t = hidden[keep], targets[keep]
        if kd is not None:
            return self._kd_loss(h, t, kd)
        chunk = int(self.loss_chunk_tokens or 0)
        if chunk <= 0 or t.numel() <= chunk:
            logits = self.language_model.get_output_embeddings()(h)
            return F.cross_entropy(logits.float(), t)
        from torch.utils.checkpoint import checkpoint
        total = h.new_zeros((), dtype=torch.float32)
        for s in range(0, t.numel(), chunk):
            total = total + checkpoint(self._ce_sum, h[s:s + chunk], t[s:s + chunk], use_reentrant=False)
        return total / t.numel()

    def _ce_sum(self, h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        logits = self.language_model.get_output_embeddings()(h)
        return F.cross_entropy(logits.float(), t, reduction="sum")

    def _kd_loss(self, h: torch.Tensor, t: torch.Tensor, kd: dict) -> torch.Tensor:
        ids, w, mask, lab = kd["kd_ids"], kd["kd_w"], kd["kd_mask"], kd["kd_lab"]
        if ids.shape[0] != t.numel():
            raise ValueError(f"교사 표본 {ids.shape[0]}개 != 라벨 위치 {t.numel()}개")
        if not bool((t[mask] == lab[mask]).all()):
            raise ValueError("교사 표본의 라벨 id가 학습 라벨과 다릅니다(정렬 불일치)")
        alpha = float(self.kd_alpha)
        chunk = int(self.loss_chunk_tokens or 0) or t.numel()
        from torch.utils.checkpoint import checkpoint
        total = h.new_zeros((), dtype=torch.float32)
        kd_sum = h.new_zeros((), dtype=torch.float32)
        for s in range(0, t.numel(), chunk):
            sl = slice(s, s + chunk)
            part, part_kd = checkpoint(self._kd_sum, h[sl], t[sl], ids[sl], w[sl], mask[sl], alpha,
                                       use_reentrant=False)
            total, kd_sum = total + part, kd_sum + part_kd
        n_kd = int(mask.sum())
        self.last_kd_loss = (kd_sum / n_kd).detach() if n_kd else None
        return total / t.numel()

    def _kd_sum(self, h, t, ids, w, mask, alpha):
        logp = torch.log_softmax(self.language_model.get_output_embeddings()(h).float(), dim=-1)
        ce = -logp.gather(1, t[:, None]).squeeze(1)
        soft = -(logp.gather(1, ids) * w).sum(1)
        per = torch.where(mask, (1.0 - alpha) * ce + alpha * soft, ce)
        return per.sum(), torch.where(mask, soft, torch.zeros_like(soft)).sum().detach()

    def _set_lm_checkpointing(self, tokens: int) -> None:
        """adaptive_ac_tokens가 켜져 있으면 이번 micro batch의 토큰 수로 LM 층의 checkpointing을 정한다."""
        if self.adaptive_ac_tokens <= 0 or not self.training:
            return
        if self._ac_layers is None:
            self._ac_layers = [m for m in self._decoder().modules()
                               if isinstance(getattr(m, "gradient_checkpointing", None), bool)
                               and hasattr(m, "_gradient_checkpointing_func")]
        on = tokens > self.adaptive_ac_tokens
        for m in self._ac_layers:
            m.gradient_checkpointing = on

    def forward(self, input_ids, attention_mask, labels=None, pixel_values=None,
                pixel_attention_mask=None, spatial_shapes=None, image_counts=None,
                kd_ids=None, kd_w=None, kd_mask=None, kd_lab=None):
        """텍스트와 이미지 입력으로 언어 모델의 출력을 계산.

        image_counts가 있으면 pixel_values는 배치 전체 이미지를 펼친 (N, P, C)다.
        supervised_logits_only가 켜져 있고 labels가 있으면 logits는 None이다.
        kd_*는 collate_vlm이 붙인 교사 표본이다(_supervised_loss). supervised_logits_only 경로에서만 쓴다.
        """
        kd = None
        self.last_kd_loss = None
        if kd_ids is not None:
            if labels is None or not self.supervised_logits_only:
                raise ValueError("교사 증류는 labels와 supervised_logits_only=True가 필요합니다")
            kd = {"kd_ids": kd_ids, "kd_w": kd_w, "kd_mask": kd_mask, "kd_lab": kd_lab}
        if pixel_values is not None:
            image_embeds, img_token_mask = self.encode_images(
                pixel_values, pixel_attention_mask, spatial_shapes)
        else:
            image_embeds, img_token_mask = None, None

        logits = None
        if labels is not None and self.supervised_logits_only:
            if self.pack_sequences and self._can_pack():
                # 표본을 패딩 없이 한 줄로 잇는다. position_ids가 표본마다 0부터 다시 시작하므로 FlashAttention-2가
                # 표본별 가변 길이 어텐션으로 계산하고(표본끼리 보지 않는다), 다음 토큰 라벨은 표본 안에서만 당긴다.
                rows, row_labels = self._merge_rows(
                    input_ids, attention_mask, labels, image_embeds, img_token_mask, image_counts)
                inputs_embeds = torch.cat(rows, dim=0).unsqueeze(0)
                position_ids = torch.cat(
                    [torch.arange(r.shape[0], device=r.device) for r in rows]).unsqueeze(0)
                targets = torch.cat(
                    [torch.cat([lab[1:], lab.new_full((1,), IGNORE_INDEX)]) for lab in row_labels]).unsqueeze(0)
                attn = None
            else:
                inputs_embeds, merged_labels, attn = self._merge(
                    input_ids, attention_mask, labels, image_embeds, img_token_mask, image_counts)
                position_ids = (attn.cumsum(dim=-1) - 1).clamp(min=0)
                targets = torch.full_like(merged_labels, IGNORE_INDEX)
                targets[:, :-1] = merged_labels[:, 1:]
            self._set_lm_checkpointing(int(inputs_embeds.shape[0] * inputs_embeds.shape[1]))
            hidden = self._decoder()(
                inputs_embeds=inputs_embeds, attention_mask=attn, position_ids=position_ids, use_cache=False,
            ).last_hidden_state
            loss = self._supervised_loss(hidden, targets, kd)
        else:
            inputs_embeds, merged_labels, keep = self._merge(
                input_ids, attention_mask, labels, image_embeds, img_token_mask, image_counts)

            # EXAONE는 padding을 무시하도록 attention_mask가, RoPE 정합을 위해 position_ids가 필수.
            attn = keep # (B, L) long {0,1}
            position_ids = (attn.cumsum(dim=-1) - 1).clamp(min=0)

            out = self.language_model(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                attention_mask=attn,
                position_ids=position_ids,
                labels=merged_labels,
                use_cache=False,
            )
            loss, logits = out.loss, out.logits
        # 텍스트 전용 배치에도 비전 파라미터를 연결해 DDP의 파라미터 집합을 맞춘다
        if loss is not None:
            if image_embeds is None:
                # NaFlex 더미 입력으로 비전 파라미터를 그래프에 연결한다
                dummy = self.vision_encoder.make_dummy_inputs(input_ids.device)
                image_embeds, _ = self.encode_images(**dummy)
            loss = loss + 0.0 * image_embeds.float().sum()
            if self.marker_embeds is not None: # 표지가 없는 배치에서도 사본을 그래프에 연결한다
                loss = loss + 0.0 * self.marker_embeds.sum()
        return {"loss": loss, "logits": logits}


def build_vlm(
    exaone_id: str = EXAONE_ID,
    vision_backbone: str = "siglip2",
    siglip_cfg: Siglip2Config | None = None,
    lora_config=None,
    lm_master_dtype=torch.float32,
    vis_master_dtype=torch.float32,
    con_master_dtype=torch.float32,
    device: str | None = None,
    local_files_only: bool = True,
    attn_implementation: str = "flash_attention_2",
    verbose: bool = True,
) -> KLaVA:
    """EXAONE-4.0-1.2B LM + SigLIP-2 Vision tower + MLP Connector로 KLaVA 생성."""
    if vision_backbone != "siglip2":
        raise ValueError(
            f"지원하지 않는 vision_backbone: {vision_backbone!r}. siglip2만 지원합니다."
        )
    device = resolve_device(device)
    attn_implementation = resolve_attn_implementation(attn_implementation, device)
    lm = AutoModelForCausalLM.from_pretrained(
        exaone_id, torch_dtype=lm_master_dtype, local_files_only=local_files_only,
        attn_implementation=attn_implementation,
    )
    lm_hidden = lm.config.hidden_size # EXAONE-4.0-1.2B: 2048
    if lora_config is not None:
        from peft import get_peft_model
        lm = get_peft_model(lm, lora_config)
        if verbose:
            lm.print_trainable_parameters()
    lm = lm.to(device=device)

    ve = build_siglip2_tower(
        cfg=siglip_cfg, device=device, dtype=vis_master_dtype,
        local_files_only=local_files_only, verbose=verbose,
    )
    vlm = KLaVA(lm, ve, lm_hidden=lm_hidden)
    vlm.connector = vlm.connector.to(device=device, dtype=con_master_dtype)
    return vlm
