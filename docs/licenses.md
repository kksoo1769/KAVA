# 라이선스와 출처

이 저장소의 코드, 모델 가중치, 기반 모델, 학습 데이터에 적용되는 조건을 정리한 문서입니다.

| 대상 | 라이선스 |
|---|---|
| 이 저장소의 코드 | Apache-2.0 ([LICENSE](../LICENSE)) |
| KLaVA-1 가중치 ([`EXAONE-KLaVA-1.8B`](https://huggingface.co/PangS00oo/EXAONE-KLaVA-1.8B)), KLaVA-2 가중치 ([`EXAONE-KLaVA-2`](https://huggingface.co/PangS00oo/EXAONE-KLaVA-2)) | EXAONE AI Model License Agreement 1.2 - NC ([LICENSE.EXAONE](../LICENSE.EXAONE)) |
| [EXAONE-4.0-1.2B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B) (LG AI Research) | EXAONE AI Model License Agreement 1.2 - NC |
| [SigLIP2-so400m-patch16-naflex](https://huggingface.co/google/siglip2-so400m-patch16-naflex) (Google) | Apache-2.0 |
| `src/kava/data/klava_chat_template.jinja` | EXAONE-4.0-1.2B의 채팅 템플릿을 바탕으로 고친 파일. 원본의 조건은 EXAONE AI Model License Agreement 1.2 - NC |
| AI Hub 데이터 (71866, 71357, 71711, 71730, 71706, 71709, 71812) | AI Hub 이용정책, 재배포 금지 |
| MSCOCO 2014 한국어 캡션 (AI Hub 데이터) | AI Hub 이용정책, 재배포 금지. 이미지는 COCO 원 출처의 라이선스 |
| [KoLLaVA-v1.5-Instruct-581k](https://huggingface.co/datasets/tabtoyou/KoLLaVA-v1.5-Instruct-581k) (LLaVA-1.5 지시 데이터의 한국어 번역본) | CC BY-NC 4.0 |
| [LLaVA-1.5 지시 데이터](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K) (영어 데이터 `en_replay`) | CC BY 4.0 |
| [KoAlpaca-RealQA](https://huggingface.co/datasets/beomi/KoAlpaca-RealQA) (한국어 텍스트 대화) | CC BY-SA 4.0 |
| [alpaca-gpt4-korean](https://huggingface.co/datasets/FreedomIntelligence/alpaca-gpt4-korean) (한국어 텍스트 대화) | 데이터 카드에 라이선스 표기 없음. 원본인 [alpaca-gpt4](https://huggingface.co/datasets/vicgalle/alpaca-gpt4)는 CC BY-NC 4.0 |
| [qarv-instruct-ko-mt](https://huggingface.co/datasets/iknow-lab/qarv-instruct-ko-mt) (한국어 텍스트 대화) | 데이터 카드에 라이선스 표기 없음 |
| `docs/dataset_samples/`의 샘플 사진 5장 (COCO, Visual Genome, GQA) | 각 사진의 원 출처 라이선스 |
| [K-DTCBench](https://huggingface.co/datasets/NCSOFT/K-DTCBench) 이미지 9장 (`docs/vlm_comparison/heldout_kdtc/`) | CC BY-NC 4.0, © NCSOFT |

- KLaVA는 EXAONE-4.0-1.2B에서 파생된 모델입니다. EXAONE 라이선스의 비상업 조건이 가중치에 그대로 적용되며, 연구와 교육 목적으로만 사용할 수 있습니다.
- 지식 증류의 teacher 모델은 LG AI Research의 [EXAONE-4.0-32B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-32B)입니다.
- 학습 데이터는 저장소에 포함하지 않았고, `docs/dataset_samples/`에 출처별 예시만 두었습니다. AI Hub 데이터는 이용정책상 재배포할 수 없어 이미지를 싣지 않았습니다.
- 학습에 사용한 AI Hub 데이터셋은 한국지능정보사회진흥원의 사업 결과물입니다.
- 한국어 텍스트 대화의 답은 원본의 답을 쓰지 않고 teacher 모델 EXAONE-4.0-32B가 다시 쓴 답으로 학습했습니다.
