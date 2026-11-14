# KLaVA-2 학습

README에 요약한 KLaVA-2의 학습 과정을 자세히 적은 문서입니다. LoRA로 학습한 KLaVA-1과의 차이는 [KLaVA-2 개선 보고서](improvements.md)에 있습니다. 데이터 구성은 [`dataset_samples/VLM_DATASETS.md`](dataset_samples/VLM_DATASETS.md)에, 평가 결과는 [`evaluation.md`](evaluation.md)에 있습니다.

## 1. 모델 구성

| 구성 요소 | 모델 | 파라미터 |
|---|---|--:|
| 언어 모델 | EXAONE-4.0-1.2B (전체 미세조정) | 1.28B |
| 이미지 인코더 | SigLIP2-so400m-patch16-naflex | 0.41B |
| 커넥터 | 2층 MLP (Linear, GELU, Linear) | 0.007B |
| | **합계** | **약 1.7B** |

- **이미지 입력**: SigLIP2 NaFlex 인코더가 이미지의 가로세로 비율을 유지한 채 최대 784개의 패치로 나눕니다. 커넥터는 패치 하나를 언어 모델의 임베딩 하나로 바꾸므로, 이미지 한 장은 최대 784개의 토큰 자리를 차지합니다.
- **채팅 템플릿**: EXAONE-4.0의 토큰에 EXAONE-4.5의 규칙을 적용한 템플릿을 씁니다([`src/kava/data/klava_chat_template.jinja`](../src/kava/data/klava_chat_template.jinja)). 기본 system 프롬프트가 없고, 도구 정의는 별도의 선언 턴에 둡니다. 생각(think) 블록은 마지막 사용자 질문 뒤의 답변 턴에서만 채웁니다.
- **표지 토큰**: 이미지의 시작과 끝, 도구 선언을 알리는 토큰 3개를 EXAONE-4.0의 예약 토큰(`[unused0]`, `[unused1]`, `[unused2]`)에 배정했습니다. 이 세 토큰의 임베딩은 정렬 단계에서 따로 학습하고 체크포인트의 `marker_embeddings.safetensors`에 저장합니다.
- **도구**: 학습 데이터의 도구 호출 대화는 일곱 가지 도구를 씁니다. 이미지의 일부를 확대하는 `zoom_in`, 웹 검색 `web_search`, 그리고 계산용 도구 `calculate`, `date_calc`, `statistics`, `count_text`, `convert_unit`입니다. 도구의 정의와 실행기는 [`src/kava/tooling.py`](../src/kava/tooling.py)에 있습니다.

## 2. 학습 단계

| 단계 | 시작 가중치 | 학습하는 부분 | 데이터 | 유효 배치 | 학습률 | 에폭 | 스텝 | 스크립트 |
|---|---|---|---|--:|---|--:|--:|---|
| 1. 정렬 | 공개 가중치 | 커넥터, 표지 토큰 임베딩 3개 | 한국어 이미지 캡션 751,432개 | 256 | 1e-3 | 1 | 2,936 | [`vlm_pretrain.sh`](../src/kava/scripts/vlm_pretrain.sh) |
| 2. 지시 학습 | 정렬 단계의 커넥터와 표지 임베딩 | 언어 모델 전체, 이미지 인코더, 커넥터 | 대화 1,387,729개 | 128 | 언어 모델과 커넥터 2e-5, 이미지 인코더 2e-6 | 1 | 10,842 | [`vlm_finetune.sh`](../src/kava/scripts/vlm_finetune.sh) |
| 3. DPO | 지시 학습 체크포인트 | 언어 모델 | 선호 쌍 27,486개 | 32쌍 | 5e-7 | 2 | 1,716 | [`vlm_dpo.sh`](../src/kava/scripts/vlm_dpo.sh) |

모든 단계의 공통 설정은 다음과 같습니다.

- 모든 단계를 A40 GPU 4장으로 학습했습니다.
- 옵티마이저는 AdamW(beta 0.9, 0.999, weight decay 0)이고, 기울기 크기는 1.0으로 자릅니다.
- 학습률은 선형으로 올린 뒤 코사인 곡선으로 0까지 내립니다. 올리는 구간은 정렬과 지시 학습이 전체의 3%, DPO가 10%입니다.
- 연산은 bfloat16 혼합 정밀도로 합니다. 학습할 때 데이터 하나의 최대 길이는 8,192토큰이고, 데이터 하나에 넣는 이미지는 입력과 확대 결과를 합쳐 3장까지입니다.
- 지시 학습은 FSDP로 학습하고, 메모리를 줄이려고 활성값 체크포인팅(activation checkpointing)을 켭니다.
- 로더는 이미지를 읽지 못해 건너뛴 데이터의 수를 출력하고, 그 비율이 0.1%를 넘으면 학습을 멈춥니다. `KAVA_CHECK_IMAGES=1`을 주면 학습을 시작하기 전에 모든 데이터의 이미지 파일이 있는지 확인합니다.

## 3. 지식 증류

지시 학습에서는 한국어 텍스트 대화를 teacher 모델 EXAONE-4.0-32B의 답으로 학습합니다. 이미지 학습을 하는 동안 언어 모델의 한국어 텍스트 능력이 떨어지는 것을 줄이려는 목적입니다.

- **대상**: 한국어 텍스트 대화 99,434개(생각 블록 없이 답함)와 한국어 추론 대화 2,430개(생각 블록을 쓰고 답함), 합쳐서 101,864개입니다.
- **teacher의 답**: teacher가 각 대화의 질문에 다시 답했습니다. 여러 턴 대화는 앞 턴의 답도 teacher의 답으로 바꾸어 3라운드까지 진행했습니다. temperature는 추론 대화 0.6, 그 밖의 대화 0.3이고 top_p는 0.95입니다. 답이 길이 한도에 걸리거나 형식이 맞지 않는 데이터 등은 뺐습니다.
- **teacher 표본**: teacher가 쓴 답의 각 토큰 위치에서 teacher의 다음 토큰 분포를 50번 복원 추출하고, 뽑힌 토큰과 횟수를 저장했습니다. 어휘 전체의 확률을 저장하는 대신 표본만 저장한 것으로, 101,864개의 표본이 약 1.1GiB입니다. 파일 형식은 [`src/kava/data/kd.py`](../src/kava/data/kd.py)의 머리말에 있습니다.
- **손실**: teacher가 답한 데이터의 각 토큰 위치에서 손실은 다음과 같고, α는 0.5입니다. 그 밖의 데이터는 일반 교차 엔트로피로 학습합니다.

```
loss = (1 - α) × CE(teacher가 쓴 토큰) + α × CE(teacher 표본의 분포)
```

## 4. DPO

DPO(Direct Preference Optimization)는 같은 질문에 대한 두 응답 가운데 더 나은 쪽의 확률을 높이는 학습입니다. 지시 학습을 마친 모델이 낸 응답으로 선호 쌍을 만들었습니다.

1. **질문**: 지시 학습에서 쓰지 않은 이미지로 질문 9,000개를 만들었습니다. 이미지는 차트, 표, 글자가 있는 사진, 자연 이미지이고, 질문 종류는 단답 3,000개, 서술 3,000개, 여러 이미지 비교 1,500개, 도구 사용 1,500개입니다. 자연 이미지 질문 2,950개는 정렬 단계에서 캡션으로만 학습한 이미지로 만들었습니다.
2. **응답 표본**: 지시 학습을 마친 모델이 질문마다 응답을 4개씩 냈습니다(단답과 서술은 6개). temperature 0.8, top_p 0.95로 뽑았습니다.
3. **판정**: LLM 판정 모델이 이미지를 보고 응답을 채점했습니다. 응답의 순서를 섞어 어느 표본인지 알 수 없게 했습니다. 채점 항목은 정확성, 환각 수, 생각 블록의 환각 수, 생각과 답의 일치, 도구 사용의 적절성, 상세함, 한국어의 자연스러움, 종합 점수입니다.
4. **선호 쌍**: 같은 질문의 두 응답에서 종합 점수가 2점 이상 차이 나는 쌍을 골랐습니다. 선택한 응답은 환각 수가 버린 응답보다 많지 않아야 하고, 한국어가 자연스러워야 하며, 생각과 답이 어긋나거나 도구 사용이 나쁘다는 판정을 받지 않아야 합니다. 단답 질문에서는 선택한 응답의 정확성 점수가 8 이상이어야 합니다. 이렇게 27,486쌍을 얻었습니다.
5. **학습**: 언어 모델만 학습하고 이미지 인코더와 커넥터는 고정합니다. 손실은 DPO 항에 선택한 응답의 NLL 항을 더한 것입니다.

```
loss = -log σ(β × ((π_c - ref_c) - (π_r - ref_r))) + w × (-π_c / n_c)
```

`π`는 학습 중인 모델이, `ref`는 학습 전 모델이 응답 토큰에 준 로그 확률의 합입니다. 아래 첨자 `c`는 선택한 응답, `r`은 버린 응답이고, `n_c`는 선택한 응답의 토큰 수입니다. β는 0.1, w는 1.0입니다.

- 학습 전 모델의 로그 확률은 학습을 시작하기 전에 한 번만 계산해 저장합니다. 그래서 학습 중에 모델을 두 개 올리지 않습니다.
- 중단된 학습은 같은 지점에서 이어서 할 수 있습니다. 데이터 순서를 미리 정해 두기 때문에, 이어서 한 학습은 중단 없이 한 학습과 같은 가중치로 끝납니다(CPU에서 확인).

## 5. 학습 실행

학습 데이터는 저장소에 없으므로, 아래는 같은 형식의 데이터를 준비했을 때의 실행 방법입니다. 모든 명령은 저장소 루트에서 실행합니다. 스크립트는 GPU 4장을 기본으로 하고 wandb에 기록합니다. GPU 수는 `NPROC`으로 바꾸고, wandb를 쓰지 않으려면 `USE_WANDB=false`를 붙입니다.

```bash
uv sync
uv run hf download LGAI-EXAONE/EXAONE-4.0-1.2B
uv run hf download google/siglip2-so400m-patch16-naflex

# 1. 정렬
DATA_MANIFEST=data/vlm/stage1.jsonl bash src/kava/scripts/vlm_pretrain.sh

# 2. 지시 학습: 전체 미세조정과 지식 증류
DATA_MANIFEST=data/vlm/stage2_kd32b.jsonl KD_DIR=<teacher 표본 폴더> bash src/kava/scripts/vlm_finetune.sh

# 3. DPO
INIT=<지시 학습 체크포인트> PAIRS=<선호 쌍 파일> bash src/kava/scripts/vlm_dpo.sh
```

입력 파일의 형식은 다음과 같습니다. teacher의 답과 표본, DPO 질문과 응답 표본, 선호 쌍을 만드는 스크립트는 이 저장소에 포함하지 않았습니다.

- **매니페스트**: 한 줄에 데이터 하나인 JSON Lines입니다. 정렬 데이터는 `{image, caption}`이고, 지시 학습 데이터는 `conversations`(턴의 목록, 역할은 LLaVA 형식의 `from` 값), 이미지가 있으면 `image` 또는 `images`, 도구를 주는 데이터면 `tools`를 가집니다. teacher가 답한 데이터에는 `kd_key`가 있고, 학습할 때 이 값으로 teacher 표본을 찾습니다. 읽는 규칙은 [`src/kava/data/vlm.py`](../src/kava/data/vlm.py)에 있습니다.
- **teacher 표본 폴더**(`KD_DIR`): [`src/kava/data/kd.py`](../src/kava/data/kd.py)의 머리말에 적은 `kd_<샤드>.*` 파일입니다.
- **선호 쌍 파일**(`PAIRS`): [`src/kava/train/dpo.py`](../src/kava/train/dpo.py)의 머리말에 적은 JSON Lines입니다.

지시 학습부터의 체크포인트 폴더에는 `language_model.safetensors`, `vision_encoder.safetensors`, `projector.safetensors`, `marker_embeddings.safetensors`, `meta.json`이 저장됩니다.

## 6. 코드 위치

```
src/kava/
  model_vlm.py                    KLaVA 조립, 이미지 토큰 삽입, 증류 손실
  vision/siglip2.py               SigLIP2 NaFlex 인코더와 전처리
  data/vlm.py                     학습 데이터 로더와 대화 인코딩
  data/kd.py                      teacher 표본 로더
  data/tokenizer.py               토크나이저와 표지 토큰
  data/klava_chat_template.jinja  채팅 템플릿
  tooling.py                      도구 정의와 실행기
  train/vlm.py                    정렬과 지시 학습
  train/dpo.py                    DPO 학습
  train/vlm_config.py             학습 설정
  scripts/                        단계별 실행 스크립트
  eval/                           체크포인트를 불러와 답을 생성하는 코드
tools/klava_curation/             데이터 검수와 합성 하네스
```
