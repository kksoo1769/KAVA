# KAVA

KAVA(Korean Agentic Vision Assistant)는 맥북에서 사용할 수 있는 한국어 멀티모달 어시스턴트입니다. 직접 학습한 비전-언어 모델 KLaVA-2와 이를 감싸는 에이전트, 온디바이스 추론 서버, 웹 화면으로 이루어져 있습니다.

## 구성

| 구성 요소 | 하는 일 |
|---|---|
| 웹 화면 (`services/web`) | 이미지를 3장까지 붙여 묻는 채팅 화면 |
| 에이전트 서버 (`services/agent`) | 대화 상태 관리, 이미지 종류 분류, 문서와 표의 글자 인식, 도구 실행 |
| 추론 서버 (`src/kava/serving`) | MLX로 KLaVA-2를 맥북에서 실행 |
| 모델 KLaVA-2 | 이미지와 텍스트를 읽고, 확대, 계산, 검색 도구를 스스로 호출하는 1.7B 비전-언어 모델 |

## 모델

| 모델 | 크기 | 구성 | 공개 |
|---|--:|---|---|
| **KLaVA-2** | 1.7B | SigLIP2-so400m NaFlex + 2층 MLP 커넥터 + EXAONE-4.0-1.2B | [Hugging Face](https://huggingface.co/PangS00oo/EXAONE-KLaVA-2) |

KLaVA(Korean LAnguage and Vision Assistant)는 KAVA를 위해 학습한 모델이고, KAVA는 KLaVA-2만 지원합니다. 이전 버전인 KLaVA-1에서 드러난 문제와 그 원인, KLaVA-2에서 데이터와 학습 방식을 바꾼 과정은 [KLaVA-2 개선 보고서](docs/improvements.md)에 정리했습니다.

- **데이터 검수와 합성**: 수집한 공개 데이터를 AI 모델로 판정해 고치거나 걸러 내고, 공개 데이터에 없는 도구 사용 대화를 합성해 추가했습니다.
- **도구 호출**: 이미지의 일부를 확대해 다시 보거나, 계산하거나, 웹을 검색하는 도구를 모델이 스스로 호출하고 그 결과를 답변에 사용합니다. 도구를 실제로 실행한 결과로 학습 데이터를 구성했습니다.
- **전체 미세조정과 지식 증류**: LoRA 대신 언어 모델 전체를 학습하고, 한국어 텍스트 대화는 EXAONE-4.0-32B의 답으로 증류했습니다.
- **DPO**: 지시 학습 뒤에 모델의 응답으로 만든 선호 쌍으로 한 단계를 더 학습했습니다.

## 서빙

- **추론**: MLX로 추론하며, 언어 모델은 민감한 선형층 120개만 5비트로 두고 나머지는 4비트로 양자화했습니다(1.0GiB). BF16과의 KL divergence는 4비트 구성 가운데 가장 작습니다.
- **이미지 질문**: 입력 이미지마다 종류를 나누고, 문서와 표는 Apple Vision으로 글자를 읽어 붙입니다. 모델은 학습 때와 같은 형식으로 `zoom_in`, 계산, 검색 도구를 호출해 사용합니다.
- **텍스트 질문**: 첫 응답에서 도구를 부르는지 보고, 부르지 않으면 도구 없이 다시 답하게 해서 일반 질문의 답이 짧아지지 않게 했습니다.
- **웹 화면**: 이미지를 3장까지 고르고, 답을 받는 동안에는 대화 전환과 파일 고르기를 잠가 상태가 섞이지 않게 합니다.

글자 인식 실행 파일 빌드, 환경 변수, 양자화와 에이전트 구성의 근거가 된 측정은 [서빙 문서](docs/serving.md)에 정리하였습니다.

## 실행 방법

Apple Silicon 맥, uv, Node.js 22.13 이상, pnpm이 필요합니다. 문서와 표의 글자 인식은 macOS 26 이상에서 동작합니다.

설치하고 모델을 받습니다. 세 번째 명령은 문서와 표의 글자를 읽는 Apple Vision 실행 파일을 만듭니다.

```bash
git clone https://github.com/kksoo1769/KAVA && cd KAVA && uv sync
```

```bash
uv run hf download PangS00oo/EXAONE-KLaVA-2 --local-dir runs/klava_dpo_zoompatch_c1106/ckpts/fin
```

```bash
xcrun swiftc -O -target arm64-apple-macosx26.0 services/vision/VisionOCR.swift -o services/vision/vision-ocr -framework Vision -framework ImageIO -framework DataDetection
```

웹 검색 도구를 쓰려면 [Tavily](https://tavily.com)에서 발급한 키를 저장소 루트의 `.env` 파일에 `TAVILY_API_KEY=발급받은키` 형식으로 적습니다. 키가 없어도 서버는 뜨지만, 검색이 필요한 질문에는 검색 결과 없이 답합니다.

세 서버는 저장소 루트에서 터미널을 하나씩 열어 각각 띄웁니다. 앞의 두 서버는 끝나지 않고 계속 실행되기 때문입니다.

1. 추론 서버(포트 8001)

```bash
uv run uvicorn kava.serving.klava_server:app --port 8001
```

2. 에이전트 서버(포트 8000)

```bash
uv run uvicorn kava_api.app:app --port 8000
```

3. 웹 화면(포트 3000)

```bash
cd services/web && pnpm install && cp .env.example .env.local && pnpm dev
```

세 서버가 모두 뜨면 <http://localhost:3000>에 접속합니다.

## KLaVA-2 학습 데이터

### 수집

정렬과 지시 학습 단계에는 공개된 이미지-텍스트 데이터를 수집하여 사용했습니다. DPO에는 공개 데이터 대신 지시 학습을 마친 모델의 새로운 질문에서의 답변을 사용했습니다.

| 학습 단계 | 수집한 데이터 | 출처 |
|---|--:|---|
| 1. 정렬 | 839,691개 | MS COCO 한국어 캡션, AI Hub 데이터 3종의 캡션 |
| 2. 지시 학습 | 1,480,386개 | AI Hub 데이터 6종(차트, 표, OCR, 시각화 자료 QA, 한국형 GQA, 외부 지식 QA), LLaVA-1.5 지시 데이터의 한국어 번역본(KoLLaVA), 영어 데이터, 한국어 텍스트 대화, 합성 데이터 |
| 3. DPO | 질문 9,000개 | 지시 학습에 쓰지 않은 이미지로 만든 질문과 질문마다 모델이 낸 응답 4~6개 |

### 검수와 합성

학습 데이터는 공개 데이터를 모아 검수하고, 공개 데이터로 얻기 어렵거나 도구를 사용하는 능력은 합성해 보강했습니다. 검수와 합성은 이를 자동으로 수행하는 하네스([`tools/klava_curation`](tools/klava_curation/README.md))로 진행했습니다.

- **검수**: 수집한 데이터 중 절반 정도는 영어 데이터를 직역한 것이라 번역투나 이미지의 내용과 맞지 않는 답이 많았습니다. 검수 모델이 데이터를 읽고 유지, 수정, 제외를 판정하고, 수정본은 작성 모델이 쓴 뒤 규칙 기반 검사와 검토 모델의 확인을 거칩니다.
- **합성**: 작성 모델이 대화 중에 도구를 호출하면 실제 도구가 실행되어 그 결과가 대화에 들어가고, 같은 검사와 검토를 거쳐 도구가 주어진 대화 3.6만 개를 만들었습니다.
- **감독**: 배치마다 감독 모델이 승인된 결과의 일부를 다시 판정하고, 일정 배치마다 회고 모델이 결과를 확인합니다. 문제가 보이면 실행을 멈추고, 합성 과정에서는 대화 종류별 비중과 작성 지침을 고칩니다.
- **DPO 선호 쌍**: LLM 판정 모델이 응답을 채점하고, 같은 질문에서 점수 차이가 큰 두 응답을 선호 쌍으로 골랐습니다.

검수와 합성의 흐름과 규칙, 검수에서 드러난 원본 데이터의 문제는 [검수와 합성 문서](docs/data_curation.md)에, 출처별 구성과 예시는 [데이터 문서](docs/dataset_samples/VLM_DATASETS.md)에 정리하였습니다.

## KLaVA-2 학습

정렬, 지시 학습, DPO의 세 단계로 진행했고, 모든 단계에서 A40 GPU 4장을 썼습니다.

| 단계 | 학습하는 부분 | 학습에 사용한 데이터 | 유효 배치 | 에폭 | 스텝 | 스크립트 |
|---|---|---|--:|--:|--:|---|
| 1. 정렬 | 커넥터, 표지 토큰 임베딩 | 한국어 이미지 캡션 751,432개 | 256 | 1 | 2,936 | [`vlm_pretrain.sh`](src/kava/scripts/vlm_pretrain.sh) |
| 2. 지시 학습 | 언어 모델 전체, 이미지 인코더, 커넥터 | 대화 1,387,729개 | 128 | 1 | 10,842 | [`vlm_finetune.sh`](src/kava/scripts/vlm_finetune.sh) |
| 3. DPO | 언어 모델 | 선호 쌍 27,486개 | 32쌍 | 2 | 1,716 | [`vlm_dpo.sh`](src/kava/scripts/vlm_dpo.sh) |

- **전체 미세조정**: 언어 모델에 LoRA를 붙이는 대신 언어 모델 전체를 학습했습니다. 지시 학습에서는 이미지 인코더도 함께 학습합니다.
- **지식 증류**: 언어 모델 전체를 학습하면 원래의 한국어 텍스트 능력이 떨어지기 쉽습니다. 그래서 한국어 텍스트 대화 101,864개는 teacher 모델 EXAONE-4.0-32B가 새로 쓴 답을 사용하고, teacher의 답과 다음 토큰 분포를 함께 따라가도록 학습했습니다.
- **도구 호출**: 도구 정의와 이미지 위치를 표시하는 채팅 템플릿과 표지 토큰 3개를 새로 정의했습니다.
- **DPO**: 지시 학습에 쓰지 않은 이미지(차트, 표, 글자가 있는 사진, 자연 이미지)로 단답, 서술, 여러 이미지 비교, 도구 사용의 네 종류 질문 9,000개를 만들었습니다. 지시 학습을 마친 모델이 질문마다 응답을 4~6개 내면, LLM 판정 모델이 이미지를 보며 정확성, 환각, 도구 사용의 적절성, 한국어의 자연스러움 등을 채점합니다. 같은 질문에서 종합 점수가 2점 이상 차이 나고, 더 나은 쪽에 환각이 더 많지 않은 두 응답을 선호 쌍으로 골라 학습했습니다.

단계별 설정과 실행 방법은 [학습 문서](docs/training.md)에 정리하였습니다.

## 결과

비슷한 크기의 오픈소스 모델 네 개와 12개 벤치마크에서 VLMEvalKit으로 도구 사용 없이 비교하였습니다. 객관식은 문자열 일치로 채점하고, 문자열 일치로 답을 판정할 수 없는 응답만 LLM 판정 모델로 판정했습니다.

| 모델 | K-MMBench | K-MMStar | K-SEED | K-DTCBench | MMBench-EN | MMStar | SEED-IMG | ScienceQA | GQA | POPE | MME | TextVQA |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| **KLaVA-2 (1.7B)** | 60.5 | 41.3 | 70.5 | 50.0 | 62.1 | 42.2 | 70.9 | 57.9 | 61.2 | 87.9 | 1466.0 | 51.7 |
| VARCO-VISION-2.0 (1.7B) | 70.4 | 51.0 | 72.3 | 68.8 | 76.8 | 54.7 | 74.5 | 83.9 | 51.9 | 88.6 | 1786.7 | 78.2 |
| Qwen2.5-VL-Instruct (3B) | 72.3 | 50.1 | 72.2 | 82.1 | 79.7 | 56.9 | 73.8 | 81.6 | 58.8 | 86.2 | 2166.9 | 81.0 |
| InternVL3 (2B) | 69.2 | 51.8 | 68.7 | 67.9 | 80.7 | 60.5 | 74.7 | 95.8 | 51.3 | 90.0 | 2127.0 | 79.0 |
| Kanana-1.5-V (3B) | 72.4 | 49.3 | 74.6 | 87.5 | 76.3 | 53.7 | 73.2 | 95.9 | 15.4† | 86.0 | 1980.0 | 78.0 |

`†` Kanana의 GQA 값은 서술형 출력이 단답 채점과 맞지 않아 나온 값이라 비교에서 제외합니다.

도구 호출과 DPO 전후 비교 등 평가 전체는 [평가 문서](docs/evaluation.md)에 정리하였습니다.

## 문서

| 문서 | 내용 |
|---|---|
| [`docs/serving.md`](docs/serving.md) | 추론 서버, 언어 모델 양자화, 에이전트 구성, 실행 방법 |
| [`docs/improvements.md`](docs/improvements.md) | KLaVA-2 개선 보고서: KLaVA-1의 문제와 원인, 데이터 보강, 달라진 결과와 검증 |
| [`docs/training.md`](docs/training.md) | 모델 구성, 단계별 설정, 지식 증류와 DPO의 방식, 학습 실행 방법 |
| [`docs/evaluation.md`](docs/evaluation.md) | 벤치마크, DPO 전후 비교, 도구 호출 평가, KMMLU |
| [`docs/data_curation.md`](docs/data_curation.md) | 학습 데이터의 검수와 합성 |
| [`docs/dataset_samples/VLM_DATASETS.md`](docs/dataset_samples/VLM_DATASETS.md) | 학습 데이터의 구성과 예시 |
| [`tools/klava_curation/README.md`](tools/klava_curation/README.md) | 데이터 검수와 합성 하네스 |
| [`docs/tokenizer_boundary_examples.md`](docs/tokenizer_boundary_examples.md) | 언어 모델을 고를 때 본 토크나이저 비교 |
| [`docs/vlm_comparison/README.md`](docs/vlm_comparison/README.md) | KLaVA-1 당시의 평가 기록 |

## 라이선스

- 이 저장소의 코드는 Apache License 2.0을 따릅니다([LICENSE](LICENSE)).
- 모델 가중치는 조건이 다릅니다. KLaVA는 EXAONE-4.0-1.2B에서 파생된 모델이라 EXAONE 라이선스의 비상업 조건이 그대로 적용되며, 연구와 교육 목적으로만 사용할 수 있습니다([LICENSE.EXAONE](LICENSE.EXAONE)).
- EXAONE 라이선스는 수정한 모델의 이름이 EXAONE으로 시작하도록 정하고 있습니다. 그래서 KLaVA-2의 가중치는 `EXAONE-KLaVA-2`라는 이름으로 라이선스 전문과 함께 [Hugging Face](https://huggingface.co/PangS00oo/EXAONE-KLaVA-2)에 공개했습니다.
- 학습 데이터는 저장소에 포함하지 않았습니다. AI Hub 데이터는 이용정책상 재배포할 수 없습니다.

기반 모델과 데이터별 조건은 [`docs/licenses.md`](docs/licenses.md)에 정리했습니다.
