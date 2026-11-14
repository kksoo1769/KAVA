# KLaVA 데이터 큐레이션 하네스

이 하네스는 KLaVA 학습 데이터를 검수하고, 검수 결과를 근거로 새 학습 대화를 합성한다. 모든 실행은 LangGraph 그래프 하나로 진행되며, 모델 호출, 도구 실행, 결정적 검사, 검토, 감독 표본, 배치 회고가 모두 그 그래프 안에서 기록된다.
이미지 생성과 모델 학습은 이 하네스의 범위가 아니다. 코드와 이 문서가 다르면 코드가 기준이다.

이 문서는 다음 자리표시를 쓴다.

| 자리표시 | 뜻 |
|---|---|
| `<REPO>` | 저장소 루트(runner의 `SOURCE`에 채우는 값) |
| `<PY>` | 하네스용 Python 환경의 실행 파일(`tools/klava_curation/requirements.txt`를 설치한 환경, torch는 필요하지 않다) |
| `<LOCAL_HOME>` | 모델 프로세스의 HOME으로 쓸 로컬 디스크 폴더(runner의 `LOCAL_HOME`에 채우는 값) |
| `<VLLM_PY>` | vLLM을 설치한 Python 환경의 실행 파일(로컬 모델 서버를 띄울 때만 쓴다) |
| `<STATE_DIR>` | 실행 사이에 공유하는 상태 파일을 두는 폴더(승인 레지스트리, claim 원장, 검수 실행 계보, 색인, 메모리) |
| `<BASE>` | 작업 폴더 하나의 절대 경로. 실행 상태는 `<BASE>/run`에 생긴다 |
| `$HARNESS <명령>` | `cd <BASE>/frozen-runtime && <PY> -m tools.klava_curation <명령> --config <BASE>/config.json --work <BASE>/run` |

## 1. 하는 일

### 두 종류의 실행

| 실행 | config | 그래프 |
|---|---|---|
| 검수 실행 | `execution_mode: full`, `representative_policy: all_rows_v1`, `full_synthesis: false` | index → preflight → 원본 검수 준비(`prepare`) → [검수 배치 → 루프]… → finish_audit → allocate → interpret → finalize |
| 합성 실행 | `execution_mode: full`, `synthesis_only: true`, `full_synthesis: true`, `full_selection` | index(복사본 확인) → preflight → partial_audit → diagnose → select → prepare → readiness_gate → plan → [합성 배치 → 루프]… → allocate → interpret → finalize |

- 검수 실행은 학습 매니페스트의 모든 행을 검수한다. 수정이 필요한 행은 수정본을 작성해 검토를 받고, 제외할 행은 보류한다. 검수가 끝난 판정은 다시 검수하지 않는다.
- 합성 실행은 검수 실행의 인덱스(판정 포함)를 복사해 진단 근거로 쓰고, 원본 검수를 더 하지 않은 채 새 이미지로 학습 대화를 만든다. 원본 행의 소유권은 검수 실행에 남는다.
- 검수 실행을 진행하면서 정한 배치 수마다 배치 경계에서 멈추고, 그때까지의 판정으로 합성 실행 하나를 준비한 뒤 검수를 다시 이어 갈 수 있다(6.4절). 두 실행은 같은 모델 서버를 나누어 쓴다.
- `execution_mode: pilot`은 이미지 8장 이하의 소규모 실증 경로이며, `recommend`, `budget`, `schedule` 명령과 함께 쓴다. 이 문서는 `full` 경로를 다룬다.

### 장치

| 장치 | 하는 일 | 막는 문제 |
|---|---|---|
| 체크포인트 그래프 | 단계가 끝날 때와 배치 경계마다 상태를 `run/graph.sqlite`에 저장한다. 커밋 직후 프로세스가 끝나도, 재개하면 그 배치의 루프부터 마친다 | 중단 뒤 처음부터 다시 하는 상황 |
| 호출 원장 | 모델 호출마다 보내기 전에 의도를, 받은 뒤 결과를 `run/journal.sqlite`에 기록한다. 완료된 호출은 같은 호출 키로 다시 보내지 않고, 실패로 기록된 호출은 자동으로 다시 보내지 않는다(11절) | 중복 호출과 이중 기록 |
| 인벤토리 | 행, 대기열, 판정, 결과, 배분, 감독, 회고를 `run/inventory.sqlite`에 둔다 | 수백만 행을 메모리에 올리는 상황 |
| 호출 기록과 결정적 검사 | 모델 출력과 도구 실행 결과를 해시로 묶고, 실제 토크나이저와 로더로 라벨을, 정답 주석으로 수치를, 문자 비율로 think 언어를 검사한다 | 근거 없는 승인과 학습에 넣을 수 없는 데이터 |
| 코드 사본과 바인딩 | 실행은 작업 폴더에 복사한 코드(`frozen-runtime/`)로만 진행된다. config, 역할별 모델과 그 식별 정보, 코드 해시가 실행에 묶이므로, 바뀐 코드나 설정이나 모델은 새 실행에서만 쓴다 | 실행 도중에 코드나 모델이 바뀌어 결과가 섞이는 상황 |
| 실행 계보 | 공용 기록 `audit-runs.sqlite`가 학습 매니페스트마다 활성 검수 실행 하나를 지정한다 | 커밋된 행의 중복 검수 |
| 공용 원장 | 승인 레지스트리(이미 승인한 행의 재사용), 이미지 claim(합성 실행끼리 같은 이미지를 쓰지 않음), Tavily 크레딧 원장을 실행들이 함께 쓴다 | 실행 사이의 중복과 한도 초과 |

### 루프

| 루프 | 단위 | 하는 일 | 끝나거나 멈추는 조건 |
|---|---|---|---|
| 후보 수정 루프 | 행 하나 | 작성 → 도구 실제 실행 → 결정적 검사 → 다른 모델의 검토 → 수정 요청이면 다시 작성 | 승인되거나, `max_revisions`를 다 쓴 뒤 보류 |
| 배치 루프 | 배치 | 후보 수정 루프를 병렬로 실행하고 결과를 커밋한 뒤 커서를 옮긴다 | 대상 소진, 목표 달성, 정지 요청 |
| 감독 표본 루프 | 커밋된 배치 | 승인된 행 일부를 감독 모델이 1차 결과를 모르는 상태에서 다시 판정한다 | 최근 창의 거절률이 상한을 넘으면 사용자 결정 대기 |
| 배치 회고 루프 | 첫 배치 뒤와 N개 배치마다 | 회고 모델이 결정적 통계를 읽고, 합성 실행이면 정해진 범위 안에서 레시피 배수와 원천 시도 비율을 바꾼다 | 회고가 사용자 판단을 요청하면 정지 |
| 자동 개선 루프 | 회고마다(합성 실행) | 승인율이 낮은 레시피에 작성 지침을 내고, 그 레시피 시도의 일부에만 지침을 주어 승인율을 비교한다 | 레시피마다 `improvement_max_failures`번 폐기되면 그 레시피는 더 시험하지 않는다 |

감독, 회고, 개선 루프, 메모리는 기본값에서 꺼져 있으므로 실행 config에 적어서 켠다. 템플릿에는 권장값이 들어 있다.

## 2. 파일 구성

| 경로 | 내용 |
|---|---|
| `__main__.py` | 실행 CLI(`<PY> -m tools.klava_curation <명령>`) |
| `contracts.py` | config(`Config`)와 모델 출력 스키마, 역할 지시문 |
| `model_registry.py` | 모델 레지스트리의 형식, 검증, 바인딩 |
| `graph.py`, `full.py`, `corpus.py` | 그래프, 전체 실행 엔진, 인벤토리 |
| `journal.py`, `backends.py`, `local_backend.py`, `failures.py` | 호출 원장, 모델 백엔드(로컬 vLLM 서버), 호출 실패 분류 |
| `synthesis.py`, `annotations.py`, `data.py`, `labels.py`, `tool_support.py`, `search_budget.py` | 합성 준비, 정답 주석, 결정적 검사, 라벨 검사, 도구 어댑터, Tavily 크레딧 |
| `improvement.py`, `memory.py` | 자동 개선 루프, 운영 메모리 |
| `migration.py`, `lineage.py`, `requeue.py`, `approvals.py` | 이관, 검수 실행 계보, 보류 회수, 승인 레지스트리 |
| `serve_local.py` | 레지스트리 항목 하나를 vLLM 서버로 띄우는 실행기 |
| `curate.py` | 검수 결과를 반영한 학습 사본 빌더 |
| `compare_judges.py` | 검수 모델 후보 비교 |
| `status.py`, `progress.py` | 읽기 전용 관측 명령 |
| `eval_index.py`, `coco_index.py`, `scene_index.py` | 벤치마크 이미지 색인, COCO 색인, Visual Genome과 GQA 색인 |
| `templates/` | 작업 폴더에 복사하는 runner와 config 템플릿 |
| `viewer/` | 검수와 합성 결과를 확인하는 정적 데이터 뷰어(13.4절) |

학습 로더는 `src/kava/data/vlm.py`, 도구 구현은 `src/kava/tooling.py`, 학습용 채팅 템플릿은 `src/kava/data/klava_chat_template.jinja`에 있다.

## 3. 준비

- **하네스 환경:** `<PY>`는 `tools/klava_curation/requirements.txt`의 패키지를 설치한 Python이다. 라벨 검사도 이 환경에서 실행하므로 config의 `label_python`에도 같은 경로를 적는다.
- **디스크:** 작업 폴더와 SQLite는 실행 노드의 로컬 디스크에 둔다. 네트워크 파일 시스템에 두면 SQLite 조회가 매우 느리다. 검수 실행 하나의 인벤토리는 수 GB이므로 시작하기 전에 여유 공간을 확인한다.
- **모델 서버:** 모든 역할의 호출은 사용자의 GPU 할당에서 띄운 vLLM OpenAI 호환 서버로 보낸다(5.4절). vLLM 환경(`<VLLM_PY>`)은 하네스 환경과 따로 둔다.
- **공용 상태(`<STATE_DIR>`):** 승인 레지스트리(config `approval_registry`)와 그 옆의 `synthesis-claims.sqlite`(이미지 claim), `audit-runs.sqlite`(검수 실행 계보), `image-digests.sqlite`(이미지 해시 캐시)를 둔다. 작업 폴더 밖이어야 하며, 같은 말뭉치를 다루는 실행은 모두 같은 승인 레지스트리를 쓴다.
- **색인(모델 호출 없음):** 세 색인 명령은 입력 폴더를 필수 인자로 받는다.
  - 벤치마크 이미지 색인: `<PY> -m tools.klava_curation.eval_index --root <벤치마크 폴더> [--root <벤치마크 폴더> …] --output <STATE_DIR>/eval-index.sqlite`. `--root`(한 번 이상)와 `--output`이 모두 필수이다. config `evaluation_index`에 `--output`의 경로를 적는다(10.6절).
  - COCO 정답 색인: `<PY> -m tools.klava_curation.coco_index --annotations <COCO 주석 폴더> --output <STATE_DIR>/coco-annotations.sqlite`. `--annotations`는 필수이다.
  - Visual Genome과 GQA 정답 색인: `<PY> -m tools.klava_curation.scene_index --visual-genome <Visual Genome 폴더> --gqa <GQA 폴더> --output <STATE_DIR>/scene-annotations.sqlite`. `--visual-genome`과 `--gqa`는 필수이다.
  - 두 정답 색인 명령은 `--output`을 생략하면 명령을 실행한 계정의 HOME 아래(`~/.local/state/klava-curation/`)에 색인을 쓴다. 하네스는 두 색인을 각각 `coco-annotations.sqlite`와 `scene-annotations.sqlite`라는 이름으로 찾으므로, 파일 이름은 바꾸지 않는다.
  - config `annotation_index_dir`에는 두 정답 색인이 있는 폴더를 적는다. 이 값을 비워 두면 하네스는 실행 프로세스의 HOME 아래에서 색인을 찾는다. 그런데 runner는 실행 프로세스의 HOME을 `LOCAL_HOME`으로 바꾸므로, 그 위치에는 보통 색인이 없다. 그러면 사진 원천을 쓰는 실행은 시작할 때 `annotation_index_missing:<경로>`로 멈춘다.
- **키:** 웹 검색을 쓰면 Tavily 키를 저장소 `.env`에 `TAVILY_API_KEY`로 둔다. runner만 그 값을 읽어 하위 프로세스에 넘기며, config와 문서에는 변수 이름만 적는다.

## 4. config

config는 작업 폴더의 `config.json`이며 `contracts.Config`가 검증한다. 모르는 키는 거부한다. 템플릿은 `templates/config_audit.json`과 `templates/config_synthesis.json`이다.

### 4.1 템플릿의 자리표시

runner는 `<대문자>` 자리표시가 남은 config를 `config_placeholders_left`로 거부한다.

| 자리표시 | 채우는 값 |
|---|---|
| `<BASE>` | 작업 폴더의 절대 경로 |
| `<COPY_FROM_SOURCE_RUN_CONFIG>` | 원천 검수 실행의 `config.json`에 있는 같은 키의 값. 이관과 합성 준비가 일부 키를 원천과 비교한다(6.5절, 10.1절) |
| `<STUDENT_TOKENIZER>` | 데이터를 만들 학생 모델의 토크나이저(허브 id 또는 로컬 경로). 라벨 검사와 길이 계산에 쓴다 |
| `<PY>` | 하네스용 Python 실행 파일의 절대 경로(`label_python`) |
| `<MODEL_REGISTRY_PATH>` | 모델 레지스트리 JSON의 절대 경로(저장소 밖) |
| `<STATE_DIR>` | 공용 상태 폴더 |
| `<TAVILY_LEDGER_PATH>` | Tavily 크레딧 원장의 절대 경로. 모든 실행과 `status --tavily`가 같은 파일을 써야 한다 |
| `<MEMORY_PATH>` | 운영 메모리 파일의 절대 경로(10.12절). 쓰지 않으면 `null`이다. 이 자리표시는 합성 템플릿에만 있다. 검수 템플릿에는 `memory_path` 키가 없으므로, 검수 실행에서 메모리를 쓰려면 이 키를 config에 직접 더한다 |
| `<PRIOR_SYNTHESIS_RUNS>` | 진단이 읽을 이전 합성 실행 폴더의 목록(없으면 `[]`) |
| `<EVALUATION_REPORT>` | 진단이 읽을 평가 보고서 파일의 경로(없으면 `null`) |
| `<USER_WORDS>`, `<USER_DECISION>`, `<OBJECTIVE_FROM_USER_ANSWERS>`, `<THIS_RUN_INSTRUCTION_FOR_DIAGNOSIS>` | 이번 작업에서 사용자가 정한 값(6.2절) |

### 4.2 공통 키

| 키 | 뜻 |
|---|---|
| `repo_root` | 실행이 쓰는 코드. runner는 `<BASE>/frozen-runtime`만 받는다 |
| `data_root` | 원본 데이터 루트. 작업 폴더와 내보내기 경로는 이 밖에 있어야 한다. 필수이다 |
| `manifests` | 학습과 평가 매니페스트 목록(`path` 절대 경로, `stage` 1 또는 2, `split` `train` 또는 `evaluation`, `epochs`) |
| `image_families` | 같은 이미지에서 파생된 파일을 묶는 추가 계열(절대 경로 → 계열 이름) |
| `representative_policy` | `all_rows_v1`(모든 행을 따로 판정) 또는 `k1_hash_v1`(이미지 묶음마다 대표 1행). 새 검수 실행은 `all_rows_v1`이고, 합성 실행은 원천 검수 실행과 같은 값을 쓴다 |
| `stage_priority` | `prefer_stage2` 또는 `prefer_stage1` |
| `tokenizer`, `label_python`, `max_len`, `vision_tokens` | 라벨 검사와 길이 계산의 학생 쪽 계약. `tokenizer`(학생 토크나이저의 허브 이름이나 폴더)와 `label_python`은 필수이다 |
| `execution_mode` | `full`(이 문서의 경로) 또는 `pilot` |
| `audit_instruction` | `full`에서 필수. 검수 실행에서는 원본 검수 지시이고, 합성 실행에서는 진단에 들어가는 이번 작업 지시이다 |
| `failure_policy` | `continue`(기본: 개별 항목 실패는 그 항목만 보류) 또는 `stop`(진단용) |
| `persistent_workers` | 라벨 검사 작업자를 띄워 둔 채로 재사용한다 |
| `seed` | `pilot` 경로의 표본 추출에 쓴다 |
| `max_calls`, `model_seconds`, `target_days` | 전체 호출 수와 모델 시간의 상한, 목표 일수. 생략하거나 `null`이면 상한이 없다 |
| `approval_registry` | 공용 승인 레지스트리의 경로. 실제 모델을 쓰는 검수 실행은 이 값이 있어야 시작한다 |
| `model_registry` | 모델 레지스트리의 절대 경로(5절). 필수이다 |
| `credential_env`, `tool_services`, `tool_receipt_roots`, `text_sources` | 환경 변수 이름, 도구 서비스 프로필(10.8절), 추가 도구 실행 기록 루트, 검증된 텍스트 근거 |

### 4.3 모델 호출과 처리량

| 키 | 기본값 | 뜻 |
|---|---|---|
| `concurrency` | 2 | 그래프가 동시에 실행하는 작업 수의 상한이다. 모델 서버 하나에 동시에 보내는 호출 수는 레지스트리 항목의 `concurrency`가 정하며, 항목에 값이 없을 때만 이 값을 쓴다 |
| `batch_size` | 40 | 검수 배치 하나의 행 수. 감독, 회고, 정지 요청은 배치 경계에서만 반영되므로, 배치 하나가 적당한 시간 안에 끝나는 크기로 정한다 |
| `new_image_limit` | 8 | 합성 배치 하나의 신규 이미지 수(0~256). 합성 실행(`full_synthesis: true`)에서는 1 이상이어야 하고, `pilot`에서는 8 이하이다 |
| `image_audit_batch_size` | 1 | `all_rows_v1`에서 같은 이미지의 행을 한 검수 호출에 묶는 수(1~8, 9.2절) |
| `text_audit_batch_size` | 1 | 텍스트 행을 한 검수 호출에 묶는 수(1~16) |
| `max_revisions` | 2 | 후보 하나의 수정 횟수(0~2) |
| `writer_effort_policy` | `high` | `guarded`는 단순한 첫 원본 수정만 작성 모델의 `medium` effort로 낮추고 검토는 그대로 둔다. 작성 모델 항목의 `efforts`에 `medium`이 있어야 한다 |

### 4.4 감독, 회고, 개선 루프

| 키 | 기본값 | 뜻 |
|---|---|---|
| `supervision_sample` | 0(끔) | 배치마다 감독 모델이 다시 판정할 승인 행 수 |
| `supervision_initial_batches`, `supervision_initial_sample` | 0, 0 | 처음 N개 배치에서 쓸 더 큰 표본 수. 둘을 함께 정한다 |
| `supervision_window`, `supervision_min_samples`, `supervision_max_reject_rate` | 40, 20, 0.15 | 최근 창의 크기, 판단에 필요한 최소 표본, 거절률 상한. `supervision_min_samples`는 `supervision_window` 이하여야 한다 |
| `retrospective_every` | 0(끔) | 회고 주기(배치 수) |
| `retrospective_min_multiplier`, `retrospective_max_multiplier` | 0.25, 4.0 | 회고와 레시피 계획이 정할 수 있는 레시피 가중치 배수의 범위 |
| `retrospective_min_source_keep` | 0.25 | 회고가 정할 수 있는 원천 시도 비율의 하한 |
| `improvement_trials` | `false` | 자동 개선 루프를 켠다(10.12절) |
| `improvement_low_rate`, `improvement_min_evidence` | 0.6, 12 | 누적 승인율이 이 값 미만이고 시도가 이 수 이상인 레시피가 후보이다 |
| `improvement_max_active` | 4 | 동시에 시험하는 레시피 수 |
| `improvement_trial_share`, `improvement_trial_multiplier` | 0.5, 3.0 | 시험 중인 레시피의 시도 가운데 지침을 받는 비율, 시험 동안의 가중치 배수 |
| `improvement_min_attempts`, `improvement_max_trial_batches` | 16, 30 | 판정에 필요한 실험군과 대조군 각각의 최소 시도 수, 시험의 최대 배치 수 |
| `improvement_max_failures` | 3 | 이 횟수만큼 지침이 폐기되면 그 레시피는 소진된다 |
| `memory_path` | 없음(끔) | 운영 메모리 파일(10.12절). 절대 경로이고 저장소와 원본 데이터 밖이어야 한다 |
| `memory_guard_min_samples`, `memory_guard_alpha`, `memory_guard_margin`, `memory_guard_fallback_rate` | 20, 0.05, 0, 0.10 | 메모리 가드의 판정 조건(10.12절) |

### 4.5 합성 키

| 키 | 뜻 |
|---|---|
| `synthesis_only`, `full_synthesis` | 합성 실행은 둘 다 `true`이고 `full_selection`이 있어야 한다. 검수 실행은 `full_synthesis: false`이다 |
| `full_selection` | 목표와 범위(아래 표) |
| `synthesis_recipes` | 레시피 목록(10.3절). 레시피 id는 서로 달라야 한다 |
| `recipe_attempt_cap` | 레시피마다 실행 안의 작업 수 상한. 상한에 도달한 레시피는 새 후보에 주지 않고, 모든 레시피가 상한에 도달하면 합성이 끝난다 |
| `required_tool_adapters` | 학생에게 제공할 도구 어댑터(10.8절). 레시피의 `required_tools`는 이 어댑터가 제공하는 함수여야 한다 |
| `evaluation_index` | 벤치마크 이미지 색인(10.6절). COCO, GQA, Visual Genome 원천, `include_split_folders`, `reuse_trained_images`에 필수이다 |
| `annotation_index_dir` | COCO, Visual Genome, GQA 정답 색인 폴더(3절) |
| `tavily_credit_limit`, `tavily_budget_path`, `web_credit_reserve` | Tavily 원장의 상한, 원장 경로, 배치가 남겨 둘 크레딧(기본 999, HOME 아래, 20). `tavily_budget_path`를 비워 두면 실행 프로세스의 HOME 아래(`~/.local/state/klava-curation/tavily-credits.sqlite`)에 있는 원장을 쓴다. 그런데 runner는 실행 프로세스의 HOME을 `LOCAL_HOME`으로 바꾸고, `status --tavily`의 기본값은 명령을 실행한 계정의 실제 HOME 아래를 가리키므로, 실행 프로세스와 `status --tavily`가 서로 다른 원장 파일을 읽게 된다(`annotation_index_dir`와 같은 문제, 3절) |
| `prior_synthesis_runs`, `evaluation_report` | 진단이 읽는 이전 합성 실행 폴더와 평가 보고서(10.2절) |
| `capability_goals`, `evaluation_failures` | 진단이 커버리지를 기록할 목표 능력과 평가 실패 사례 |

| `full_selection` 키 | 뜻 |
|---|---|
| `basis` | `explicit_user_request`, `user_selected_recommendation`, `user_delegated_selection` 가운데 하나 |
| `user_instruction`, `objective` | 사용자의 원문과, 그 답과 평가 약점을 반영한 목표 문단 |
| `source_roots` | 후보 이미지 폴더의 절대 경로 목록(10.4절). 각 항목은 config의 `data_root` 값을 그대로 앞에 붙인 `<data_root>/<폴더>` 형태로 적는다. 상대 경로는 실행 프로세스의 작업 폴더인 `frozen-runtime/`을 기준으로 해석되므로, 계획 단계의 후보 수집이 `candidate_roots_outside_data_root`로 실패한다 |
| `require_think`, `stage` | 모든 답에 think를 둘지 여부, 학습 Stage(보통 `true`, `2`) |
| `approved_target`, `max_attempts` | 승인 목표와 최대 시도 수. 생략하면 계획 단계의 `quantity` 모델이 추천한다(10.2절) |
| `include_split_folders` | `val`, `test`, `validation` 같은 검증과 시험 폴더도 후보로 쓴다(대상 이름의 전체 목록은 10.4절). `evaluation_index`와 `synthesis_only`가 필요하다 |
| `reuse_trained_images`, `reused_share` | 이미 학습에 쓴 이미지에 새 과제를 붙인다(10.5절). `reused_share`(0~1)는 재사용 후보를 앞쪽에 섞는 비율이다 |
| `cycle_context` | 주기 합성의 시간 정보(10.2절). `quantity` 호출만 읽는다 |

### 4.6 검증 규칙

config를 읽을 때 다음을 거부한다.

- 레지스트리 검증(5.2절)을 통과하지 못한 레지스트리.
- 작성 모델이 원본 검수 모델이나 검토 모델과 겹치는 배치, `writer_effort_policy: guarded`인데 작성 모델 항목에 `medium` effort가 없는 config.
- `full`에서 `audit_instruction`이 없거나 `selection`을 쓰는 config, `full_selection`이 있는데 `full`이 아닌 config.
- `synthesis_only`인데 `full`, `full_synthesis`, `full_selection` 가운데 하나가 없는 config.
- 감독 초기 설정을 하나만 적은 config, `supervision_min_samples > supervision_window`.
- 중복된 레시피 id, `full`과 레시피 없이 쓴 `recipe_attempt_cap`, 제공하지 않는 도구를 요구하는 레시피.
- `evaluation_index` 없이 COCO, GQA, Visual Genome 원천이나 `include_split_folders`를 쓴 config, 조건(`synthesis_only`, `stage: 2`, `evaluation_index`)을 갖추지 않은 `reuse_trained_images`, `reuse_trained_images` 없는 `reused_share`.
- `web_search_trace`가 아닌 `tool_services` 키, 환경 변수 이름이 아닌 `credential_env` 값.

## 5. 모델 레지스트리

역할마다 쓸 모델은 config `model_registry`가 가리키는 JSON 파일이 정한다. 파일은 저장소 밖에 두며, 공유하는 코드와 문서에는 모델 이름을 적지 않는다. 코드는 모델 이름을 해석하지 않고, 항목의 `kind`만 본다.

```json
{"roles": {"draft": ["<작성 모델>", "<effort>"], "audit": ["<검수 모델>", "<effort>"], "review": ["<검수 모델>", "<effort>"],
           "supervise": ["<감독 모델>", "<effort>"], "retrospect": ["<판단 모델>", "<effort>"], "diagnose": ["<판단 모델>", "<effort>"],
           "prepare": ["<판단 모델>", "<effort>"], "quantity": ["<판단 모델>", "<effort>"], "interpret": ["<판단 모델>", "<effort>"]},
 "models": {"<작성 모델>": {"kind": "openai_compatible", "base_url": "http://<호스트>:<포트>/v1", "served_name": "<서버에 등록한 이름>",
                          "checkpoint": "<허브 id 또는 노드 로컬 절대 경로>", "revision": "<허브 체크포인트의 40자리 커밋 해시>",
                          "precision": "<bf16|fp8|int4 등>", "endpoint_file": "<serve_local.py가 쓴 endpoint JSON>",
                          "timeout_seconds": 900, "concurrency": 64, "max_tokens": 8192, "max_images": 8,
                          "reasoning_parser": "<vLLM 추론 파서 이름>",
                          "efforts": {"<effort>": {"chat_template_kwargs": {"enable_thinking": true}, "expects_reasoning": true}}},
            "<판단 모델>": {"kind": "openai_compatible", "base_url": "http://<호스트>:<포트>/v1", "served_name": "<서버에 등록한 이름>",
                          "checkpoint": "<허브 id>", "revision": "<40자리 커밋 해시>", "precision": "<정밀도>",
                          "timeout_seconds": 1800, "max_tokens": 8192, "efforts": {"<effort>": {}}},
            "<이전 모델>": {"kind": "historical", "model_provider": "<호출 기록의 model_provider>", "auth_types": ["<호출 기록의 auth_type>"]}}}
```

`roles`가 가리키는 모델은 모두 `models`에 `openai_compatible` 항목으로 있어야 한다. 위 예시에는 작성 모델과 판단 모델의 항목만 적었으며, 검수 모델과 감독 모델의 항목도 같은 형식으로 적는다.

### 5.1 역할

| 역할 | 하는 일 |
|---|---|
| `draft` | 원본 수정, think 보강, 합성의 작성과 이어 쓰기 |
| `audit` | 원본 검수(같은 이미지의 행을 `image_audit_batch_size`개까지 한 호출로 판정) |
| `review` | 검토 |
| `supervise` | 감독 표본 |
| `retrospect` | 배치 회고, 개선 지침, 메모리 갱신 |
| `diagnose`, `prepare`, `quantity`, `interpret` | 진단과 레시피 계획, 준비 점검, 수량 추천, 최종 해석 |

### 5.2 종류와 필드

| `kind` | 경로 | 필드 |
|---|---|---|
| `openai_compatible` | 사용자 GPU 할당에서 띄운 vLLM OpenAI 호환 서버(`/v1/chat/completions`, `local_backend.py`) | 필수: `base_url`, `served_name`, `checkpoint`, `precision`, `max_tokens`, `efforts`. 허브 체크포인트는 `revision`(40자리 커밋 해시)이 필수이고, 로컬 경로 체크포인트는 `revision`을 두지 않는다. 선택: `max_images`(요청 하나의 이미지 상한, 기본 8), `reasoning_parser`, `trust_remote_code`, `endpoint_file`(절대 경로), `concurrency`, `timeout_seconds`(기본 900초) |
| `historical` | 보내지 않는다. 이전 실행에서 답한 모델의 호출 기록을 확인할 때만 쓴다 | 필수: `model_provider`, `auth_types`(호출 기록에 남은 값). 선택: `checkpoint`, `precision` |

- `efforts`는 effort 이름마다 요청에 더할 필드이다. `model`, `messages`, `response_format`, `stream`, `n`, `max_tokens`, `max_completion_tokens`는 하네스가 정하므로 effort가 덮어쓸 수 없다. `expects_reasoning: true`는 요청에 넣지 않으며, `--verify-models`가 그 effort에 추론 출력을 요구하게 한다.
- **검증:** 5.1절의 모든 역할이 있어야 하고, 역할의 모델은 `openai_compatible` 항목이어야 하며(`historical` 항목은 역할에 둘 수 없다), 역할의 effort는 그 항목의 `efforts`에 있어야 한다. 작성 모델은 `audit`, `review` 모델과 이름도 체크포인트도 달라야 한다.
- **동시 호출:** 항목의 `concurrency`는 그 서버 하나에 이 프로세스가 동시에 보내는 호출 수이다. 같은 서버를 쓰는 실행이 둘이면 서버가 받는 호출은 합쳐서 두 배가 된다. vLLM의 `--max-num-seqs`는 데이터 병렬 복제본 하나마다의 값이므로, 복제본이 N개인 서버는 최대 N × `--max-num-seqs`개를 동시에 처리한다. 레지스트리 `concurrency`는 그 수에 맞추어 정한다.
- **바인딩:** 역할별 [모델, effort]와 그 모델들의 식별 정보(`kind`, `served_name`, `checkpoint`, `revision`, `precision`, 쓰는 effort의 필드, `max_tokens`, `max_images`, `reasoning_parser`, `trust_remote_code`)가 config, 코드와 함께 실행에 묶인다. 같은 이름이라도 식별 정보가 바뀌면 재개가 `config_or_implementation_changed_new_run_required`로 거부되므로, 모델이나 정밀도를 바꿔 비교하려면 레지스트리를 바꾼 새 실행을 만든다.
  `base_url`, `endpoint_file`, `timeout_seconds`, `concurrency`와 실행이 쓰지 않는 항목은 묶이지 않는다. 그래서 서버를 다른 노드에 다시 띄우면 `base_url`만 고치고 재개할 수 있다.
- **식별 정보 확인:** 프로세스마다 로컬 모델의 첫 호출 전에(시작과 재개 모두), 그리고 연결이 끊긴 뒤 다시 보내기 전에, 서버의 `/v1/models`가 `served_name`을 `checkpoint`와 같은 `root`로 보고해야 한다. 항목에 `endpoint_file`이 있으면 그 파일도 `status: ready`와 같은 `served_name`, `checkpoint`, `revision`을 보여야 한다. vLLM은 리비전을 보고하지 못하므로, 리비전 보장은 `serve_local.py`가 받아 띄운 리비전과 그 파일에 기댄다.
- **요청:** 호출은 의도를 기록하기 전에 그 모델의 동시 호출 슬롯을 먼저 확보하므로, 원장에 기록된 의도는 곧바로 전송될 요청이다. 이미지가 `max_images`보다 많은 요청은 보내지 않고 그 항목만 `too_many_images`로 보류한다. `response_format`은 역할 스키마의 엄격한 `json_schema`이고, 하네스가 출력을 pydantic으로 다시 검사한다. 응답의 `reasoning_content`는 출력에 넣지 않는다.
- **호출 기록:** 호출마다 남는 기록에는 `model`(레지스트리 이름), `effort`, `model_provider: openai_compatible`, `auth_type: local_endpoint`, `served_model`, `endpoint`, `checkpoint`, `precision`, `finish_reason`, `token_usage`, `cost_usd: 0`이 남는다. 최종 승인과 이관은 답한 모델의 레지스트리 항목이 정하는 공급자와 계정 종류(`openai_compatible` 항목은 `model_provider: openai_compatible`과 `auth_type: local_endpoint`, `historical` 항목은 그 항목에 적힌 값)만 받는다.

### 5.3 이전 모델(`historical`)

검수 실행을 이관하면(6.5절) 원천 실행의 호출 기록에 남은 모델(판정, 승인 결과의 작성과 검토)이 모두 현재 레지스트리에 있어야 한다. 지금 쓰지 않는 모델은 호출 기록의 `model_provider`와 `auth_type` 값으로 `historical` 항목을 만든다. 그 값은 `<PY> -m tools.klava_curation.status --work <원천 폴더>/run --receipt-models`가 보여 준다. 이 하네스의 모델 서버 호출이 남긴 호출 기록이라면 `model_provider`는 `openai_compatible`, `auth_types`는 `["local_endpoint"]`이다.

### 5.4 로컬 vLLM 서버 띄우기(`serve_local.py`)

`serve_local.py`는 레지스트리의 `openai_compatible` 항목 하나를 vLLM 서버로 띄운다. 이미 잡은 Slurm 할당 안에서, 저장소 루트를 작업 폴더로 두고, vLLM 환경의 Python으로 실행한다. 원본 데이터는 이 실행기를 지나지 않는다.

```bash
cd <REPO> && srun --jobid <작업 id> --overlap <VLLM_PY> -m tools.klava_curation.serve_local \
  --registry <레지스트리 절대 경로> --model <레지스트리 이름> --download-dir <노드 로컬 폴더> --endpoint-dir <공유 폴더> \
  --tensor-parallel-size <복제본당 GPU 수> --port <포트> --max-model-len <길이> --gpu-memory-utilization 0.9 \
  --cuda-devices <0,1,...> [-- --data-parallel-size <복제본 수>]
```

- **체크포인트:** 항목의 `checkpoint`를 항목의 `revision` 그대로 `--download-dir`의 허브 캐시에 받는다. `--download-dir`와 로컬 경로 체크포인트는 노드 로컬 디스크에 있어야 한다. 실행기는 `/proc/mounts`에서 그 경로가 속한 파일 시스템의 종류를 읽고, `nfs`, `nfs4`, `cifs`, `smb3`, `lustre`, `gpfs`, `beegfs`, `ceph`, `9p`, `afs`, `virtiofs`, `gfs2`, `ocfs2`, `wekafs`, `orangefs`, `pvfs2`, `fuse`, `fuse.*`이면 거부한다. `/proc/mounts`를 읽을 수 없으면 거부하지 않는다. `HF_HUB_CACHE`와 `HF_XET_CACHE`도 그 아래에 두므로 내려받기와 서버가 네트워크 파일 시스템을 쓰지 않는다. `HF_HOME`은 옮기지 않으므로 `hf auth login`으로 저장한 토큰을 그대로 쓴다. 서버는 오프라인 모드에서 그 리비전의 가중치, 토크나이저, 코드를 불러오므로, `/v1/models`의 `root`가 레지스트리의 `checkpoint`와 같다.
- **넘기는 설정:** `served_name`, 텐서 병렬 수, `--max-model-len`, 이미지 한도(항목의 `max_images`), 추론 파서(항목의 `reasoning_parser`), `trust_remote_code`(항목 값)를 넘긴다. `--max-model-len`은 항목의 `max_tokens`보다 커야 한다.
- **정밀도:** 항목의 `precision`은 체크포인트 config의 양자화와 맞아야 한다(양자화 설정이 없으면 bf16이나 fp16, fp8 방식이면 fp8, 4비트 방식이면 int4). 다르면 서버를 띄우지 않는다. bf16이나 fp16이면 `--dtype`을 붙인다.
- **추론 파서:** 추론 모드를 켜는 effort는 추론 파서를 켠 서버에서만 쓰고, 그 effort에 `"expects_reasoning": true`를 적는다. 파서가 없으면 엄격한 JSON 스키마가 첫 토큰부터 출력을 제한해 추론이 일어나지 않으므로, `--verify-models`가 `local_model_reasoning_missing`으로 실패한다.
- **넘길 수 있는 vLLM 인자:** `--` 뒤에는 `--data-parallel-size`, `--max-num-seqs`, `--max-num-batched-tokens`(`--이름 값` 또는 `--이름=값`)와 `--enable-prefix-caching`, `--no-enable-prefix-caching`만 정확한 이름으로 적을 수 있다. 실행기는 그 밖의 인자를 모두 거부한다. 답을 바꿀 수 있는 설정은 레지스트리 항목으로 정한다.
- **데이터 병렬 복제본:** 여러 GPU에 복제본을 두려면 `-- --data-parallel-size <복제본 수>`를 붙이고, `--cuda-devices`에 텐서 병렬 수 × 복제본 수 이상의 GPU를 적는다. 복제본들은 한 포트 뒤에서 요청을 나누어 받으며, 복제본 수는 endpoint 파일의 `data_parallel_size`에 남는다. `--max-num-seqs`는 복제본마다 적용된다(5.2절의 동시 호출).
- **확인:** `/v1/models`가 `served_name`을 답하면 `<endpoint-dir>/<모델>.json`에 `status: ready`와 호스트(FQDN), 포트, pid, 체크포인트, Slurm 작업 id, `base_url`이 남고, 표준 출력에 `base_url`이 찍힌다. 그 `base_url`과 endpoint 파일 경로(`endpoint_file`)를 레지스트리 항목에 적은 뒤 `--verify-models`로 확인한다. 서버 로그는 같은 폴더의 `<모델>.log`이다.
- **멈추기:** 이 명령은 서버가 끝날 때까지 돌아가므로 srun을 백그라운드로 띄운다. 그 srun 단계에 SIGTERM을 보내면(`scancel --signal=TERM <작업 id>.<단계 id>`, 또는 srun 프로세스 종료) vLLM의 프로세스 그룹 전체에 SIGTERM을 보내고, 60초 뒤에도 남은 프로세스에는 SIGKILL을 보낸 뒤 endpoint 파일을 `stopped`로 바꾼다. 서버가 스스로 끝나면 `exited`, 준비되기 전에 끝나면 `failed`가 남는다. 하네스가 쓰고 있는 서버를 멈추면 그 모델의 호출이 `local_model_server_unavailable`로 멈추므로, 하네스를 배치 경계에서 멈춘 뒤에 끈다.

### 5.5 서비스 검증(`verify-models`)

runner의 `--verify-models`는 원본 데이터 없이 다음을 확인하고 `<BASE>/model-check/model-verification.json`에 남긴다. 실행에 묶이지 않으므로 서버를 다시 띄운 뒤에도 반복해서 쓸 수 있다.

1. 로컬 모델마다 `GET /v1/models`가 `served_name`을 항목의 `checkpoint`와 같은 `root`로 보고하는지 확인하고 `max_model_len`을 기록한다.
2. 역할이 쓰는 effort마다 짧은 구조화 출력 canary를 하나씩 보낸다(`expects_reasoning`인 effort는 추론 출력도 있어야 한다).
3. 역할마다 실제 요청 형식과 출력 스키마(`Audit`, `Draft`, `Review` 등)를 출력 토큰 16개로 한 번씩 보낸다. HTTP 200이면 잘린 답이어도 통과이고, 4xx와 5xx는 `local_model_schema_rejected`로 실패한다.

## 6. 작업 폴더와 runner

모든 실행은 작업 폴더의 `runner.py`가 분리 프로세스로 띄운다. runner만 `.env`의 키를 이름으로 읽어 하위 프로세스에 넘기고 모델 프로세스의 환경을 준비하므로, 모델을 부르는 단계를 CLI로 직접 실행하지 않는다. 예외는 `compare_judges`(13.1절)이다. 이 명령은 레지스트리의 `openai_compatible` 모델만 부르고 키를 쓰지 않으므로, 원본 데이터를 모델 서버로 보내는 데 대한 사용자의 승인을 받은 뒤 `<PY>`로 직접 실행한다.

### 6.1 작업 폴더 만들기

1. 새 폴더 `<BASE>`를 만든다. 작업 폴더는 저장소와 원본 데이터 밖에 있어야 한다.
2. `templates/runner_audit.py` 또는 `templates/runner_synthesis.py`를 `<BASE>/runner.py`로 복사하고, 파일 위쪽의 `SOURCE`에는 `<REPO>`(코드 사본을 가져올 저장소, `.env`가 있는 곳)를, `LOCAL_HOME`에는 `<LOCAL_HOME>`(모델 프로세스의 HOME, 로컬 디스크)을 채운다. 자리표시가 남아 있으면 runner가 `runner_placeholders_left`로 멈춘다.
3. `templates/config_audit.json` 또는 `templates/config_synthesis.json`을 `<BASE>/config.json`으로 복사하고 자리표시를 채운다(4.1절).

runner는 모델 프로세스의 HOME을 `LOCAL_HOME`으로 두어, 캐시와 임시 파일이 네트워크 홈이 아니라 로컬 디스크에 생기게 한다. 토크나이저 캐시는 가중치를 뺀 복사본을 그 안에 둔다.

### 6.2 config 채우기

- `<COPY_FROM_SOURCE_RUN_CONFIG>`는 원천 검수 실행의 `config.json` 값을 그대로 쓴다. 검수 runner의 이관은 `manifests`, `data_root`, `image_families`, `audit_instruction`, `stage_priority`를 원천과 비교하고, 합성 준비는 `manifests`, `data_root`, `image_families`, `representative_policy`를 비교한다. 나머지 값은 비교하지 않지만 원천과 같게 둔다.
- 합성 config: `full_selection.objective`는 사용자의 답과 평가 약점을 반영한 한 문단, `user_instruction`은 사용자의 원문, `audit_instruction`은 진단에 들어가는 이번 작업 지시이다. `synthesis_recipes`는 확정한 레시피 목록으로 바꾼다. 고르지 않은 도구를 요구하는 레시피, 입력 이미지 수보다 `images`가 큰 레시피, 고른 원천에 맞는 `kinds`가 없는 레시피는 뺀다.
- `reuse_trained_images`가 `true`이면 `full_selection.reused_share`를 둔다(권장 0.25). web_search를 쓰지 않으면 `tool_services.web_search_trace`를 지운다.

### 6.3 runner 단계

runner는 분리 프로세스로 띄운다(한 줄, 절대 경로).

```bash
<PY> -c "import subprocess,sys; subprocess.Popen([sys.executable,'-u','<BASE>/runner.py',*sys.argv[1:]], cwd='<BASE>', start_new_session=True, stdin=subprocess.DEVNULL, stdout=open('<BASE>/execution.log','a'), stderr=subprocess.STDOUT)" <인자>
```

| 단계 | 검수 runner | 합성 runner | 모델 호출 |
|---|---|---|---|
| 1. 코드 사본 | `--freeze`: `tools/klava_curation`과 `src/kava`를 `frozen-runtime/`에 복사하고 끝난다 | 같음 | 없음 |
| 2. 준비 | `--prepare --from <활성 검수 실행 폴더>`: `migrate --historical`로 커밋된 판정을 이어받고 이 실행이 활성 실행이 된다. config와 코드 사본이 실행에 묶인다 | `--prepare --from <검수 실행 폴더>`: `prepare-synthesis`로 판정이 든 인덱스를 복사한다 | 없음 |
| 3. 서비스 검증 | `--verify-models` | `--verify-models`, web_search를 쓰면 `--verify-search`(계획 전에만, Tavily 1크레딧) | 짧은 canary |
| 4. 계획 | 없음 | `--plan [--selection F]`: 진단, 후보 수집, 수량 추천, claim 뒤 멈춘다 | 판단 역할 몇 회 |
| 5. 첫 확인 | `--stop-after-batches N`, N = ⌈재검수 대기 행 수 ÷ `batch_size`⌉ + 1 | `--stop-after-batches 1` | 배치 |
| 6. 이어 하기 | `--stop-after-batches <다음 경계까지의 배치 수>` 또는 인자 없음 | 인자 없음(끝까지 실행하고 `export/`로 내보냄) 또는 `--stop-after-batches N` | 배치 |

- 준비 단계의 원천 실행은 멈춰 있어야 한다. 실행 중이면 배치 경계에서 멈춘 뒤에 준비한다. 준비에 실패한 폴더는 이어 쓰지 않고 새 폴더에서 다시 한다.
- 인자 없는 실행(끝까지 진행)은 `--stop-after-batches`로 띄운 실행이 배치 경계에서 끝난 뒤(`run/.first-check-done`)에만 허용된다.
- 재검수 대기 행(`retry-*` 배치)이 본 대기열보다 먼저 `batch_size`개씩 처리되므로, 검수 실행의 첫 확인은 마지막 한 배치가 본 대기열 배치가 되도록 N을 정한다.
- `--selection F`는 준비 단계의 질문(`pending_input`)에 답하고 재개한다(14절). F는 절대 경로의 JSON 파일이다.
- runner를 띄운 뒤 `execution.log`에서 사전 점검 통과와 첫 호출 완료를 확인한다. runner의 상태는 `<BASE>/runner-status.json`, 그래프의 상태는 `<BASE>/run/runtime-status.json`과 `<BASE>/run/report.json`에 있다.
- runner는 분리 프로세스라서 그것을 띄운 터미널을 닫아도 계속 실행된다. 다만 그 프로세스가 속한 Slurm 작업이 끝나면 함께 종료된다.

### 6.4 배치 경계, 정지, 재개

- `--stop-after-batches N`은 N개 배치를 커밋한 뒤 배치 경계에서 멈춘다. 정지 사유는 `user_requested_batch_boundary`이다.
- `$HARNESS request-stop`은 실행 중인 실행에 배치 경계에서 멈추라고 요청하며 `run/stop-after-batch.json`을 남긴다. 이 파일이 남아 있는 동안에는 runner가 시작을 거부하므로(`stop_request_present`), 실행을 이어 가려면 먼저 이 파일을 지워야 한다. `--stop-after-batches`로 멈춘 경우에는 이 파일이 생기지 않는다.
- 멈췄다고 판단하기 전에 현재 배치의 커밋, 프로세스 종료, `run.lock` 해제를 확인한다. 재개하려면 runner를 다시 띄운다. 같은 폴더의 실행이 이미 돌고 있으면 `run_already_active`로 거부된다.
- 실행 중이거나 멈춘 실행의 `frozen-runtime`, `config.json`, 원장을 고쳐서 재개하지 않는다. 설정이나 구현이 바뀌면 새 작업 폴더로 이관하거나 다시 준비한다. 예외로, 합성 실행의 config는 첫 `--plan`이 원장을 열 때 묶이므로 그 전에는 레시피와 수량을 고칠 수 있다.
- **검수와 합성의 주기:** 검수 실행을 정한 배치 수마다 `--stop-after-batches`로 멈추고, 그 경계에서 미리 만들어 둔 합성 폴더의 `--prepare --from <검수 실행>`만 실행한 뒤(수 분, 모델 호출 없음) 곧바로 검수 실행을 다시 띄운다. 합성 실행은 그 뒤 검수 실행과 함께 진행된다. 복사가 끝난 뒤의 판정은 그 합성 실행에 들어가지 않는다.

### 6.5 실행 계보와 이관

승인 레지스트리 옆의 `audit-runs.sqlite`가 검수 실행마다 학습 매니페스트 경로, 말뭉치 범위 해시(매니페스트, `data_root`, `image_families`), 상태를 기록한다. 학습 매니페스트를 하나라도 공유하는 활성 실행은 하나만 둘 수 있다. 매니페스트 경로는 절대 경로여야 한다.

| 상태 | 뜻 |
|---|---|
| `active` | 그 학습 매니페스트의 검수를 이어 가는 실행이다 |
| `superseded` | 다른 실행이 `migrate`로 이어받았다. 다시 실행할 수 없다(`audit_run_superseded:<후속 실행>`) |
| `retired` | 사용자 결정으로 끝낸 실행이다. 다시 실행할 수 없다 |

- 기록이 없는 새 검수 실행은 학습 매니페스트를 공유하는 활성 실행이 없을 때만 시작하며, 시작하면서 활성 실행이 된다. 그런 실행이 있으면 `audit_scope_has_active_run:<폴더>`로 거부된다.
- 기록이 없는데 `migration.json`이 있는 실행은 `audit_run_unrecorded_requires_register`로 멈춘다. 이어 가기로 하면 `$HARNESS register-audit-run --reason "<근거>"`로 등록한다(겹치는 활성 실행이 없을 때만 된다).
- `$HARNESS retire-audit-run --reason "<사용자 결정 원문>"`은 그 검수 계보를 끝낸다. 검수를 처음부터 다시 하는 runner 경로는 없다. 은퇴한 실행에서도 `migrate`로 판정을 이어받을 수 있으며, 그러면 그 실행은 `superseded`가 된다.
- 실제 모델을 쓰는 검수 실행은 config에 공용 `approval_registry`가 있어야 시작한다(`audit_lineage_requires_shared_approval_registry`).
- 합성 실행은 이 기록에 들어가지 않는다. `prepare-synthesis`는 원천의 상태(`active`, `superseded`, `unrecorded`)를 `run/synthesis-base.json`에 남긴다.

**`migrate --historical`(검수 runner의 `--prepare`):** 모델 배치가 다른 실행도 이어받는다. 모델 호출은 없다.

- 원천은 검수 실행이어야 하고(`migration_source_must_be_an_audit_run`), 활성 실행이거나 학습 매니페스트를 공유하는 다른 활성 실행이 없어야 한다(`migration_source_is_not_the_active_audit_run`). 이관하는 동안 원천의 `run.lock`을 공유 잠금으로 잡는다. 끝나면 원천은 `superseded`, 새 실행은 `active`가 된다.
- 검사하는 값은 원천의 고정 코드 해시(`--source-code`), 검수 기준 버전, `manifests`, `data_root`, `image_families`, `audit_instruction`, `stage_priority`이다. 정책은 같거나 `k1_hash_v1`에서 `all_rows_v1`로만 바뀔 수 있다. runner는 항상 `--allow-loader-change`를 붙이므로, 로더나 도구 구현이 바뀌었어도 이관하고 내보내기가 승인 행 전체를 새 로더로 다시 검사한다.
- 판정마다 원천 원장에서 완료 기록을 찾아, 요청 모델이 원천의 검수 모델이나 이전 이관이 남긴 모델과 같은지, 답한 모델의 공급자와 계정 종류가 현재 레지스트리 항목과 맞는지, 출력의 판정이 기록과 같은지, 원본 행과 Stage와 이미지 해시가 지금과 같은지 확인한다. 통과한 판정은 다시 검수하지 않는다.
- 원천 호출 기록의 모델이 현재 레지스트리에 없으면 `migration_requires_managed_model_receipts:<모델>`이나 `migration_audit_receipt_invalid:<요청 모델>`로 멈춘다. 그 모델을 `historical` 항목으로 적은 뒤 새 폴더에서 다시 준비한다(5.3절).
- 판정을 얻지 못한 행은 재검수 대기열(`reaudit`)에 넣는다. 승인된 결과의 호출 기록은 `run/prior-run/inherited-results`에 복사한다. 커밋되지 않은 배치의 호출은 기록(`prior_calls`)으로만 남고, 감독과 회고 기록은 새로 시작한다.
- 결과는 `run/migration.json`(`imported_original_judgments`, `unreviewed_rows_returned_to_queue`, `completed_original_cursor`, `reselected_queue`, `audit_lineage`, `receipt_registry_entries`)에 남는다. 원천 폴더와 새 실행의 `run/prior-run/`은 호출 기록 근거라서 지우지 않는다.
- 말뭉치가 바뀌어 이관할 수 없으면(`migration_scope_changed:<키>`) 판정을 이어받을 방법이 없다.

`--historical` 없는 일반 `migrate`는 모델 배치와 작업자 문맥이 같은 실행 사이에서만 되며, runner는 쓰지 않는다.

### 6.6 보류 회수(`requeue-failed`)

`$HARNESS requeue-failed`는 계획만 보여 주고, `--apply`를 붙이면 기록한다. 모델 호출은 없다. 회수한 행은 `retry-<해시>` 배치로 본 커서보다 먼저 처리되고, 커밋할 때 같은 행의 이전 비승인 결과를 대체한다.

- 옵션 없이 고르는 대상은 완료된 검수 호출이 판정하지 않은 행(`audit_did_not_judge_each_row_once`)이다. 출력 여부가 불확실한 호출(`intent`, `uncertain`)이나 이전 실행에서 넘어와 격리된 호출(`historical_effect_quarantined_no_automatic_retry`) 때문에 보류된 행은 `--include-uncertain`을 줄 때만 넣는다. 그 밖의 호출 실패로 보류된 행은 `--local-failure`로 실패 코드를 지정해서 넣는다.
  - `reaudit`: 판정을 얻지 못한 행을 다시 검수한다.
  - `repair`: 판정은 완료됐고 작성이나 검토만 실패한 행이다. 판정과 그 호출 기록을 재사용해 작성부터 다시 한다.
- `--held-reason <사유>`(반복 가능): 그 사유로 보류된 원본 수정과 think 보강 행을 `repair`로 회수한다. 판정은 맞고 수정 단계만 잘못 보류된 경우에 쓴다.
- `--reaudit-held-reason <사유>`(반복 가능): 그 사유로 보류된 행을 판정부터 새로 검수한다. 같은 행이 `--held-reason`의 조건에도 해당하면 `--reaudit-held-reason`이 우선한다.
- `--local-failure <코드>`(반복 가능): 모델 호출이 그 코드(`model_timeout`, `server_error`, `invalid_request`, `invalid_response`, `max_tokens_truncated`, `structured_output_missing`, `too_many_images`, `local_input_error`)로 실패해 보류된 행을 회수한다. 검수가 실패한 행은 `reaudit`, 작성이나 검토가 실패한 행은 `repair`이다.
- `--approved-bbox-changed`: 좌표 보존 검사(9.3절)를 어긴 승인 수정 행을 `repair`로 회수한다. 좌표를 지우기만 한 행은 회수하지 않는다.

### 6.7 재전송 승인과 정지 해제

- `$HARNESS authorize-retry --call-id <id> --reason "<사용자 원문>"`: 자동으로 다시 보내지 않는 호출 하나(실패로 기록된 판단 역할 호출 등, 상태가 `intent`, `uncertain`, `failed`인 호출)를 다시 보내도록 기록한다. 이전 호출은 `abandoned_unknown`으로 남고, 재개할 때 새 id로 한 번 보낸다. 실행 중에는 거부된다.
- `$HARNESS acknowledge-hold --reason "<사용자 원문>"`: 감독 정지(`supervisor_reject_rate_exceeded`)나 회고 정지(`retrospective_requests_user_decision`) 하나를 해제한다. 감독 정지는 거절률 창을 비우고, 회고 정지는 그 회고를 답한 것으로 표시한다. 실행 중이거나 실제로는 정지 조건이 아니면 거부된다. 해제한 뒤 runner를 다시 띄운다.

## 7. 명령

`$HARNESS <명령>`은 그 실행의 코드 사본에서 돌린다. 읽기 전용 관측 명령(13절)은 어느 코드에서 실행해도 된다.

| 명령 | 하는 일 | 모델 호출 |
|---|---|---|
| `run`, `resume` | 그래프를 실행하거나 `--selection`으로 답을 주고 재개한다(runner가 부른다) | 있음 |
| `plan` | 합성 실행의 계획까지 실행하고 멈춘다(runner `--plan`) | 있음 |
| `migrate` | 검수 실행 이관(`--from-work`, `--source-code`, `--historical`, `--allow-loader-change`) | 없음 |
| `prepare-synthesis` | 합성 준비(`--from-work`) | 없음 |
| `verify-models` | 모델 서비스 검증(5.5절) | canary |
| `verify-tool-service` | 도구 서비스 검증(`--adapter`, `--query`, `--image`) | 외부 서비스 1회 |
| `capabilities` | 도구 지원 상태를 `tool-capabilities.json`에 쓴다 | 없음 |
| `preflight` | 모델 서버 사전 점검(역할별 모델, 서버가 보고하는 `served_name`과 체크포인트) | 없음 |
| `request-stop` | 배치 경계 정지 요청 | 없음 |
| `requeue-failed` | 보류 회수(6.6절) | 없음 |
| `authorize-retry`, `acknowledge-hold` | 6.7절 | 없음 |
| `register-audit-run`, `retire-audit-run` | 6.5절 | 없음 |
| `set-recipe-plan` | 합성 실행의 레시피 계획 지정(10.2절) | 없음 |
| `release-claims` | 이미지 claim 해제(10.7절, `--abandon`) | 없음 |
| `export` | 학습본 내보내기(12.1절, `--output`, `--partial-synthesis`) | 없음 |
| `inspect`, `report` | 엔진을 열어 인벤토리 요약과 보고서를 쓴다. 상태 파일을 쓰므로 관측에는 쓰지 않는다 | 없음 |
| `recommend`, `budget`, `schedule` | `pilot` 경로의 진단, 토큰 계획, 일정 계획 | `recommend`만 있음 |

## 8. 품질 기준

검수, 수정, 합성의 목적은 품질 좋은 멀티모달 에이전트를 학습시키는 데이터이다. 역할 지시문은 `contracts.PROMPTS`에 있다.

- **시각 근거:** 이미지, 문서, 도표의 객체, 문자, 수치, 관계를 실제 관측과 대조한다. 관측되지 않은 사실을 단정하거나 텍스트만으로 이미지를 추측한 답은 승인하지 않는다.
- **원본 수정:** 원본 검수의 사유와 검토의 지적이 가리킨 오류, 지시된 형식과 언어, 추론 보강만 고친다. 지적되지 않은 대상, 속성, 동작, 상태, 위치 관계, 장소는 바꾸지 않는다. 이미지로 확인되지 않는 내용은 지적이 제안하더라도 단정하지 않으며, 이미지로 뒷받침되는 원본의 판단은 지우거나 흐리지 않는다. 단답을 요구하는 질문의 답은 그 형식을 유지한다.
- **도구 사용:** 지원되는 함수의 선택, 인자, 실제 실행, 관측을 소비한 후속 답을 확인한다. 지원하지 않는 도구나 지어낸 결과로는 학습시키지 않는다. 도구가 필요 없는 행도 유지한다.
- **독립성:** 수정, think 보강, 합성은 별도 문맥의 독립 승인과 실제 로더, 라벨, 호출 기록 검사를 통과해야 한다. 미검수, 미확정, 보류 행은 승인본과 합성 근거에서 뺀다.
- **한국어 작성 기준:** 작성(`draft`)과 검수(`audit`, `review`, `supervise`) 호출은 시스템 문맥에 `instructions.py`의 `KOREAN_STYLE`을 받는다. 이미지 속 글자 인용, 코드, 수식, 수치, 고유명사는 고치지 않으며, 과제가 요구한 단답과 표, 목록은 그 형식을 따른다. 이 문구는 실행 바인딩과 승인 레지스트리 계약에 들어가므로, 바꾸면 새 실행부터 적용되고 이전 계약의 승인은 재사용되지 않는다.
- **추론 언어:** 새로 작성하거나 수정하는 행의 think는 한국어로 쓰고, 수식, 코드, 기술 용어, 고유명사, 이미지 속 영어 글자처럼 영어가 더 정확한 부분에만 영어를 섞는다. 질문이 영어인 행은 think도 영어로 쓴다. 질문, 답, 도구 호출 턴의 진행 문장은 원본과 과제의 언어를 따른다. 원본을 그대로 쓰는 행(`unchanged`)의 think는 바꾸지 않는다.
  - 결정적 검사(`graph.reasoning_led_by`)는 따옴표로 감싼 인용(한 줄, 200자 이하)을 빼고 낱말을 센다. 한글이 없는 낱말이 이어진 구간은 최대 두 낱말로 세며, 도구와 필드 이름은 세지 않는다. 그 행의 언어 낱말이 절반 이상이면 통과한다. 따옴표 없이 다른 언어 낱말이 9개 이상 이어지면 통과하지 못한다. 실패하면 `think_not_korean` 또는 `think_not_english`를 작성자에게 되돌린다.
  - 행의 언어는 각 assistant 턴 바로 앞의 사람 질문으로 정한다(`graph.english_question`). 영어 낱말이 2개 이상이고 다른 문자 낱말의 가중치보다 많으면 영어 질문이다. 영어 낱말 몇 개로 시작하고 한국어 낱말이 적은 한국어 질문은 영어로 판정될 수 있다.
- **토큰 효율:** 승인 재사용, 모델 입력에서 운영 메타데이터 제외, 도구 관측의 필수 필드만 전달하는 방식으로 비용을 줄이며, SQLite의 전체 근거는 줄이지 않는다. 규모가 크다는 이유만으로 effort나 검수 기준을 낮추지 않는다.

## 9. 검수 실행

### 9.1 대기열(`all_rows_v1`)

- 같은 계열(`image_families`)에 속하거나 바이트가 같은 이미지를 한 묶음으로 본다. 평가 이미지가 들어 있는 묶음의 행은 `evaluation_overlap`으로 결정적으로 처리하고, 나머지 모든 행을 대기열에 넣는다.
- 순서는 이미 판정된 행(이어받은 기록), 이미지 묶음, Stage 우선, 행 해시, id 순이다. 본 대기열 배치는 `rows-<커서>`이고, 재검수 대기 행은 `retry-<해시>` 배치로 먼저 처리된다.
- 완료 검사: `rows_processed = rows_judged + deterministic_dispositions`가 전체 행 수와 같아야 한다. 판정을 얻지 못한 행은 `unreviewed_rows`로 따로 센다.
- 이미지가 같다는 이유로 보류하지 않는다. 내용과 이미지가 모두 같은 학습 행만 `global_duplicate_row`로 하나를 남긴다.
- 이미지 묶음마다 대표 1행만 검수하는 `k1_hash_v1` 정책도 남아 있으며, 그 정책으로 만든 검수 실행의 판정은 `all_rows_v1` 실행이 이어받을 수 있다.

### 9.2 묶음 검수 호출

- 같은 이미지의 행은 `image_audit_batch_size`개까지, 텍스트 행은 `text_audit_batch_size`개까지 한 호출로 판정한다. 결과는 행마다 따로 만들며, 같은 이미지의 여러 행을 하나로 합치지 않는다.
- 검수 호출의 시간 제한은 레지스트리의 `timeout_seconds`와 1800초 가운데 큰 값이다. config에 `model_seconds`가 있으면 이 값과 `남은 모델 시간 ÷ max(1, concurrency − 진행 중인 호출 수)` 가운데 작은 값이 실제 시간 제한이 된다. 남은 모델 시간은 `model_seconds`에서 이미 쓴 시간과 진행 중인 호출에 예약한 시간을 뺀 값이며, 이 상한은 다른 역할의 호출에도 똑같이 적용된다.
- 묶음 호출의 답이 일부 행을 빠뜨리거나 두 번 판정하거나, 보내지 않은 id를 판정하면, 정확히 한 번 판정된 행의 판정만 남긴다. 빠지거나 반복된 행과 그 바로 옆 행은 같은 배치 안에서 한 행씩 따로(병렬로) 다시 판정한다. 남긴 판정에는 `partial_call` 표시가 붙고, 공용 승인 레지스트리에 들어가지 않는다.
- 답이 왔지만 쓸 수 없으면(스키마에 맞지 않는 출력, 구조화 출력 없음, `max_tokens`에서 잘린 답) 묶음의 모든 행을 한 행씩 다시 판정한다. 요청 자체가 거부되었거나 결과를 알 수 없는 실패(시간 초과, 연결 끊김)는 그 묶음 전체를 보류한다.

### 9.3 결과와 좌표 규칙

- 통과한 행은 그대로 두되 think가 필요한데 없으면 보강하고, 수정이 필요한 행은 수정본을 작성해 검토를 받고, 제외할 행은 보류한다.
- 원본 행의 `[x1, y1, x2, y2]` 좌표는 값을 바꾸지 않는다. 수정본은 좌표를 지울 수만 있다. 수정본 value의 좌표는 원본 value 좌표의 부분 다중집합이어야 하고, 수정본 think가 인용하는 좌표는 원본 value와 원본 think에 있는 좌표여야 한다(`data.boxes_preserved`). 좌표는 숫자로 비교한다. 이를 어긴 수정본은 `bbox_changed_in_repair`로 보류된다.
- 쌍을 지운 뒤 human과 gpt가 번갈아 오지 않거나, 마지막 턴이 gpt가 아니거나, 대화가 비면 구조 검사(`data.structural`)가 보류한다. 남은 질문이 지운 쌍의 맥락에 기대는지는 검토가 판단한다.
- 패딩 좌표계를 쓰는 원천(coco, vg, en_replay)의 좌표는 학습 로더가 패딩 없는 이미지 기준으로 바꾼다. 하네스가 수정한 행 가운데 좌표가 남은 행에는 내보내기가 `box_frame: padded_square`를 붙인다.
- 원본 수정본의 첫 질문은 맨 앞이나 맨 끝의 `<image>`를 그대로 둘 수 있다. 그 밖의 위치에 있는 `<image>`나 `[이미지 #N]` 표기는 `image_reference_artifact_in_text`로 보류된다.

### 9.4 승인 재사용

공용 `approval_registry`는 최종 승인본과 완료된 모델 응답을 보존한다. 내용, 이미지 바이트, Stage, 검수 기준, 로더와 토크나이저 계약, 모델 배치(작성, 검수, 검토의 레지스트리 쌍과 식별 정보)와 지침이 같으면, 다음 실행은 원본 판정과 최종 승인본을 모델 호출 없이 재사용한다. 서버 주소, 시간 제한, 동시 호출은 계약에 들어가지 않는다. 감독이 거절한 행의 승인은 지운다. 다른 모델 배치에서 이어받은 판정은 현재 계약의 판정으로 저장하지 않는다.

## 10. 합성 실행

### 10.1 흐름

1. **준비(`prepare-synthesis`):** 검수 실행의 `inventory.sqlite`를 복사한다. 원천은 검수 실행이어야 하고(`synthesis_source_must_be_a_full_audit_run`), 복사하는 동안 멈춰 있어야 한다. `manifests`, `data_root`, `image_families`, `representative_policy`가 원천 바인딩과 다르면 `synthesis_scope_differs_from_source`로 거절한다. 원본 결과, 배분, 회수 큐, 후보, 원천의 개선 기록을 비우고, 결과를 `run/synthesis-base.json`(복사한 판정 수, 원천 정책, 원천 실행 상태)에 남긴다.
2. **실행:** index → preflight → `partial_audit`(부분 검수 요약) → diagnose → select → prepare/readiness_gate → plan → 합성 배치 반복 → allocate → interpret → finalize 순서로 진행한다. 원본 `audit` 호출은 하지 않는다.
3. **합성 배치:** `new_image_limit`개씩 작성 → 도구 실행 → 이어 쓰기 → 구조, 라벨, 수치 검사 → 검토 → 커밋 순서로 진행한다. 남은 승인 목표 이하로만 시도한다. 커밋한 뒤에는 감독 표본 검사와 주기적인 회고가 실행된다.
4. **마무리:** finalize 단계가 승인되지 않은 이미지의 claim을 해제하면, 실행은 `completed` 또는 `quality_hold` 상태로 끝난다. runner는 끝난 실행을 `<BASE>/export`로 내보낸다.

### 10.2 진단, 레시피 계획, 수량

- **진단 입력:** 진단(`diagnose`)은 학습 데이터 전체의 원천별 구성, 지금까지의 검수 판정과 결과, `prior_synthesis_runs`의 각 실행(레시피별 시도, 승인, 보류, 보류 사유, 감독 결과, 내보낸 행의 구성, 마지막 회고의 발견), `evaluation_report`의 본문, 도구 예산을 읽는다. 이 입력은 처음 계산한 값을 원장에 고정하므로, 진단 호출을 다시 보내더라도 같은 요청이 전송된다.
- **레시피 계획:** 진단은 `recipe_plan`에 레시피마다 사용 여부와 시작 가중치 배수를 낸다. 하네스는 배수를 `retrospective_min_multiplier`~`retrospective_max_multiplier` 범위로 자르고, 모든 레시피를 빼는 계획은 거부한 뒤 `run/recipe-plan.json`에 남긴다. 범위를 1로 고정한 실행(파일럿)은 계획을 적용하지 않는다. 현재 레시피로 채울 수 없는 약점은 `recipe_proposals`, 현재 도구로 다룰 수 없는 약점은 `tool_proposals`에 남으며, 이 실행에는 적용되지 않는다.
- **사용자의 레시피 계획(`set-recipe-plan`):** 계획(`--plan`) 뒤 첫 합성 배치 전에, 사용자가 정한 계획으로 진단의 계획을 바꾼다. 모델 호출은 없고, 실행 중이면 거부된다.

  ```bash
  $HARNESS set-recipe-plan --plan-file <계획 JSON> --reason "<사용자 원문>"
  ```

  계획 파일은 `{"weights": {"<레시피 id>": <배수>}, "excluded": ["<레시피 id>"]}`이다. 배수는 실행에 묶인 회고 범위 안이어야 하고, 한 레시피를 배수와 제외에 함께 둘 수 없으며, 적어도 한 레시피는 남아야 한다. 적지 않은 레시피는 설정 가중치를 그대로 쓴다. 첫 합성 배치가 시작된 뒤에는 `recipe_plan_fixed_after_the_first_synthesis_batch`로 거부된다. 결과는 `run/recipe-plan.json`에 남고, 이전 계획은 `replaced`에 남는다.
- **수량:** `approved_target`과 `max_attempts`를 생략하면 계획 단계의 `quantity` 모델이 목표, 진단, 검증된 가용 후보 수를 근거로 추천한다. `max_attempts`는 가용 후보 수로, `approved_target`은 `max_attempts`로 잘린다. 결과는 `run/quantity-recommendation.json`과 `run/plan.json`(`approved_new_target`, `max_new_attempts`, `verified_candidate_count`, `scheduled_attempts`)에 있다. 계획은 `max_attempts`만큼의 후보를 claim하므로, 계획 뒤에는 수량을 바꿀 수 없다. 줄여야 하면 그 폴더를 포기하고(10.7절) 새 폴더에서 다시 준비한다.
- **주기 합성(`full_selection.cycle_context`):** 검수 경계마다 되풀이하는 합성의 한 주기이면, 준비할 때 다음 값을 config에 적는다. `quantity` 호출만 읽으며, 이 값 때문에 수량을 정하는 주체가 바뀌지는 않는다.
  - `next_boundary_at`: 검수 실행이 다음 경계에 도달할 예상 시각(시간대가 있는 ISO 8601).
  - `replan_interval_hours`: 검수 주기의 길이(시간).
  - `hard_stop_at`: 호스트가 더 진행할 수 없는 시각(없으면 `null`).
  - `measured_slots_per_hour`, `measured_approved_per_slot`, `measured_from`: 끝난 합성 실행에서 잰 시간당 후보 자리 수, 자리당 승인 수, 그 근거 실행 폴더 이름.

  계획 단계가 시각을 시간으로 바꿀 때, 예상 경계가 주기의 1.25배보다 멀거나 한 주기 넘게 지났으면 `cycle_next_boundary_implausible`, 중단 시각이 지났으면 `cycle_hard_stop_passed`, 아직 완료되지 않은 `quantity` 호출의 시간 계산이 30분보다 오래되었으면 `cycle_timing_stale`로 멈춘다. `cycle_context`는 `--selection`으로 줄 수 없다.

### 10.3 레시피

`synthesis_recipes`의 항목은 다음 필드를 가진다. 작업 id의 해시로 가중치에 따라 결정적으로 고르므로 같은 작업은 같은 레시피를 받는다.

| 필드 | 뜻 |
|---|---|
| `id` | 소문자, 숫자, 밑줄(40자 이하) |
| `weight` | 1~1000 |
| `instruction` | 과제 지시. 검토 모델과 감독 모델도 이 지시를 기준으로 판정한다 |
| `required_tools`, `forbid_tools` | 마지막 대화가 한 번 이상 불러야 할 함수, 또는 도구 없이 답해야 함. 함께 쓸 수 없다. 도구 금지 레시피에서도 학생에게 도구 스키마는 제공된다 |
| `kinds` | 맞는 정답 주석 종류(`table`, `chart`, `scene_text`, `photo_objects`). 비우면 모든 이미지이다 |
| `images` | 입력 이미지 수(1~3). 3장 레시피는 행당 이미지 상한 때문에 zoom_in을 필수로 둘 수 없다 |
| `min_turns` | 최소 질문 수(1~3). 2 이상이면 도구 호출은 마지막 질문의 답에만 있어야 한다(`tool_call_before_last_question`) |
| `truth_filter` | 정답 주석이 조건을 만족하는 이미지에만 준다(아래 표) |
| `min_calculate_values` | 답의 근거인 마지막 calculate 식에 정답 주석 값이 이 수(2~32) 이상 있어야 한다. `calculate`가 필수 도구여야 한다 |
| `allow_reused` | `false`면 이미 학습에 쓴 이미지에는 이 레시피를 주지 않는다 |
| `reuse_conflicts` | `transcribe`, `summary`, `describe`, `caption` 가운데 고른다. 재사용 이미지의 기존 과제가 그 능력을 물었으면 그 이미지를 주 이미지로 받지 않는다 |
| `writer_notes` | 작성자에게만 주는 작성 지침 목록. 검토 모델과 감독 모델은 받지 않으므로 판정 기준은 그대로 둔 채 작성 방법만 안내할 때 쓴다 |
| `modality`, `text_source` | 텍스트 레시피(10.9절) |

| `truth_filter` | 조건 |
|---|---|
| `multi_series_unprinted_chart` | 범례가 둘 이상이고 값이 차트에 인쇄되지 않은 차트 |
| `multi_series_chart` | 범례가 둘 이상인 원형이 아닌 차트 |
| `small_object` | 넓이가 이미지의 0.2~2%인 물체 상자가 있는 사진 |
| `located_target` | 좌표가 있는 물체나 글자 줄이 하나 이상 있음 |
| `aggregatable_series` | 표나 차트에 수치가 넷 이상 이어진 행, 열, 계열이 있음 |
| `numeric_scene_text` | 장면 글자 정답에 수치가 둘 이상 있음 |
| `dated_scene_text` | 장면 글자 정답에 연, 월, 일을 모두 갖춘 날짜가 있음 |
| `unit_scene_text` | 장면 글자 정답에 단위가 붙은 수치가 있음 |

- 템플릿의 기본 세트는 정답 없는 원천에도 쓰는 공통 레시피, 원천 `kinds`별 레시피(표, 차트, 장면 글자, 사진), `*_web_lookup`(web_search), 2장과 3장 과제, 여러 턴 대화, 텍스트 레시피(`text_*`)로 이루어진다. 텍스트 레시피의 가중치는 텍스트 전용 실행의 값이므로, 이미지 레시피와 섞을 때는 다시 정한다.
- 정답 대조가 없는 원천은 수치 검사가 꺼져 검토에만 의존하고, `kinds`가 빈 레시피만 받는다. 그런 레시피가 없으면 그 이미지는 쓰지 않는다(시도 수는 소모한다).
- 수치가 없는 이미지에 계산 레시피가 배정되면 작성자가 값을 지어내고 수치 검사에 걸린다. 해결책은 `kinds`와 `truth_filter`로 배정을 좁히는 것이다. 새 조건이 필요하면 `data.TRUTH_FILTERS`와 `contracts.SynthesisRecipe`의 `truth_filter` 목록에 함께 더한다.
- `located_target` 레시피의 작업에는 정답 주석의 물체와 글자 줄마다 호스트가 계산한 3×3 칸(`cell`)이 붙어 작성자, 검토 모델, 감독 모델에게 간다. 답의 위치 표현은 검수가 이 칸과 대조한다.
- **재사용 이미지와 기존 과제:** 검토는 이미 학습에 쓴 이미지에서 기존 과제와 같은 능력을 다시 묻는 후보를 거절한다. `reuse_conflicts`는 배정 단계에서 그런 조합을 뺀다. 기존 과제의 능력은 학습 데이터의 고정 문구에 들어 있는 요청 동사로 판정한다(`data.EXISTING_TASK_KINDS`). 예를 들어 `transcribe`는 "전사해", "글자를 모두 읽", `summary`는 "요약해", `describe`는 "자세히 설명해" 같은 요청이고, `caption`은 캡션 행이다. 자유 문장의 낱말을 과제로 잘못 읽지 않도록 낱말이 아니라 요청 동사를 본다.
- **여러 이미지:** `images: 2` 또는 `3`은 주 이미지와 관련이 없어도 되는 미사용 이미지를 1~2장 붙인다. 레시피에 `kinds`가 있으면 그 종류의 정답이 있는 이미지를, 없으면 주 이미지와 같은 정답 종류의 이미지를 고른다. 필요한 수만큼 찾지 못하면 고른 짝의 claim을 풀고 단일 이미지 레시피로 바뀐다. 작성자와 검수자에게는 이미지들이 서로 무관할 수 있으니 연관성을 지어내지 말라는 지시가 간다. 레시피와 짝의 결정은 `synthesis_choices`, `used_images` 표에 한 번 저장되므로, 재개해도 같은 결정이 쓰인다.

### 10.4 이미지 원천

원본은 `data_root` 아래에서 접근한다. `source_roots`의 각 항목은 config의 `data_root` 값을 그대로 앞에 붙인 절대 경로(`<data_root>/<폴더>`)로 적는다(4.5절). 사용할 수 있는 후보 수는 계획 단계가 실제로 세어 보고한다. 이미 학습 매니페스트에 있는 이미지(바이트 해시 포함)와 평가 계열은 자동으로 제외된다.

후보를 모을 때 다음 이름의 하위 폴더에는 들어가지 않는다. 이름은 대소문자를 구분하지 않으며, 그 낱말이 폴더 이름의 맨 앞이나 `_`, `-`, `.` 뒤에 있고 그 뒤가 숫자, `_`, `-`, `.`, 이름의 끝일 때 해당한다(예: `val2017`, `coco_test`).

- 항상 뺀다: `eval`, `evaluation`, 그리고 이름에 `평가`가 들어간 폴더.
- `include_split_folders`가 아니면 더 뺀다: `val`, `valid`, `minival`, `test`, `testdev`, `test-dev`, `validation`, 그리고 이름에 `검증`이 들어간 폴더.

또한 이미지 경로에 들어 있는 폴더 이름 하나가 `evaluation`이면 그 이미지를 항상 빼고, `validation`, `val`, `val<숫자>`, `test`, `test<숫자>`이면 `include_split_folders`가 아닐 때 뺀다. 이 비교도 대소문자를 구분하지 않으므로, AI-Hub의 `Validation` 폴더도 여기에 해당한다. 이 경로 검사는 심볼릭 링크를 따라간 실제 경로(resolve한 경로)에 적용되며, `source_roots` 항목 자체와 그 상위 폴더(`data_root`와 그 위의 폴더 포함)의 이름도 검사 대상이다. 따라서 `include_split_folders`가 꺼져 있을 때 실제 경로의 상위 폴더 하나라도 이름이 이 목록에 맞으면(예: `/mnt/test/datasets/...`), 그 아래의 이미지는 모두 후보에서 빠진다.

| 원천 | `source_roots` 항목 | 정답 대조 | `kinds` |
|---|---|---|---|
| AI-Hub 표 71709 | `<data_root>/aihub/table_image_text_71709/extracted/032.표_이미지-텍스트_쌍_데이터/3.개방데이터/1.데이터/{Training,Validation}/01.원천데이터` | HTML 표 | `table` |
| AI-Hub 차트 71706 | `<data_root>/aihub/chart_image_text_71706/extracted/031.차트_이미지-텍스트_쌍_데이터/3.개방데이터/1.데이터/{Training,Validation}/01.원천데이터` | 계열 값 | `chart` |
| AI-Hub 장면 글자 OCR 71730 | `<data_root>/aihub/multilingual_ocr_71730/extracted/033.다중_언어_OCR_데이터/3.개방데이터/1.데이터/{Training,Validation}/01.원천데이터` | 단어와 좌표 | `scene_text` |
| AI-Hub 시각화 QA 71812 | `<data_root>/aihub/visualization_qa_71812/extracted/19.시각화_자료_질의응답_데이터/3.개방데이터/1.데이터/{Training,Validation}/01.원천데이터` | 없음 | 비움 |
| AI-Hub 한국어 GQA 71711 | `<data_root>/aihub/korean_gqa_71711` | 없음 | 비움 |
| COCO train, val | `<data_root>/coco/train2017`, `<data_root>/coco/val2017` | 물체, 위치, 캡션(모두 학습에 쓰였으므로 재사용 때만 후보) | `photo_objects` |
| COCO test, unlabeled | `<data_root>/coco/test2017`, `<data_root>/coco/unlabeled2017` | 없음 | 비움 |
| GQA | `<data_root>/gqa/images` | 장면 그래프(train과 val만) | `photo_objects` |
| Visual Genome | `<data_root>/vg/VG_100K`, `<data_root>/vg/VG_100K_2` | 물체, 속성, 영역 설명 | `photo_objects` |

- AI-Hub 원천의 `{Training,Validation}`은 두 항목을 뜻한다. `source_roots`에 `…/Training/01.원천데이터`와 `…/Validation/01.원천데이터`를 따로 적는다. `Validation` 항목은 위의 경로 검사 때문에 `include_split_folders`일 때만 후보를 내며, COCO의 `val2017`과 `test2017` 항목도 마찬가지이다.
- **장면 글자:** OCR 어댑터가 라벨(`02.라벨링데이터/TL_<폴더>/<이미지 이름>.json`)을 정답으로 붙인다. 정답은 단어별 `words`, 읽는 순서로 묶은 `lines`(정규화 좌표), 판독 불가 글자 수(`unreadable_words`)이다. EXIF 회전 정보가 있는 사진, 라벨 크기와 실제 크기가 다른 사진은 정답 없음으로 둔다. 합성 실행은 EXIF 회전 사진을 주 이미지와 짝 이미지 후보에서 모두 뺀다.
- **COCO:** 정답은 물체 종류와 좌표(큰 물체부터 최대 60개), 무리 표시가 아닌 개수(`object_counts`), 무리로만 표시된 종류(`crowd_categories`), 영어 캡션이다. 개수와 캡션 속 숫자만 근거가 되고 좌표와 크기는 근거가 아니다.
- **Visual Genome과 GQA:** 정답은 물체의 이름, 속성, 좌표(GQA는 관계 포함), VG의 영역 설명, GQA의 장소와 날씨이다. 같은 물체에 상자가 여러 개 붙는 데이터라 개수 정보는 없다. 색인을 만들 때 주석 도구의 연습용 표시(이미지 사이에서 이름과 상자까지 되풀이되는 물체 묶음, 같은 문구와 상자로 세 이미지 이상에 있는 영역 설명)를 뺀다. GQA testdev 이미지는 장면 그래프가 없어 정답이 없고, 벤치마크 색인으로도 빠진다.
- COCO, GQA, Visual Genome 원천은 폴더 이름으로 걸러지지 않는 벤치마크 이미지가 섞여 있으므로 `evaluation_index`가 필수이다. config 검증은 `source_roots` 항목의 경로에 `/(coco|gqa|vg|visual_genome)(/|$)`에 맞는 부분이 있는지로 이 원천을 알아본다. 따라서 이 원천의 사진을 다른 이름의 폴더에서 읽으면 검증이 `evaluation_index`를 요구하지 않으므로, 벤치마크 사본이 후보에서 빠지지 않을 수 있다.

### 10.5 이미 학습에 쓴 이미지 재사용

`full_selection.reuse_trained_images: true`이면 미사용 이미지를 먼저 쓰고, 기존 과제와 다른 과제를 만들 수 있는 학습 이미지를 그 뒤에 쓴다.

- `synthesis_only`, `stage: 2`, `evaluation_index`가 모두 있어야 한다.
- 후보는 `source_roots` 아래의 학습 이미지 가운데 정답 대조가 있는 것만이다. id가 `reuse:<sha>`라서 기본값에서는 모든 미사용 후보 뒤에 오므로, 미사용 후보가 많으면 실제로는 쓰이지 않는다. `reused_share`를 주면 후보마다 자기 해시로 고정 순위를 받고, 앞쪽 후보 가운데 대략 그 비율만큼이 재사용 이미지가 되도록 섞는다.
- 작성자는 같은 바이트의 모든 경로에서 이미 학습한 질문을 보고 겹치지 않는 과제를 만든다.
- 재사용 후보 수집은 학습 이미지 전체를 훑고 정답 확인과 벤치마크 대조를 하므로, 원천이 크면 계획 단계의 소요 시간이 수 시간 늘어난다.

### 10.6 평가 이미지 분리

합성 후보는 인벤토리에 등록된 이미지(학습과 평가 매니페스트)와 같은 경로, 계열, 해시를 제외한다. 그 밖에 실제 벤치마크 사본을 막기 위해 `eval_index.py`가 벤치마크 이미지 폴더와 TSV 안의 base64 이미지를 sha256과 64비트 dHash로, TSV의 `image_path`가 인용한 파일 이름은 이름으로 색인한다.

- 후보는 sha가 같거나, 파일 이름이 인용됐거나, dHash가 3비트 이내면 뺀다. 수집할 때 한 번, 배분할 때 다시 확인하므로 색인을 다시 만들면 이미 모은 후보에도 적용된다. 실행 중인 프로세스는 연 색인을 계속 쓰므로, 다시 만든 색인은 프로세스를 다시 시작해야 반영된다.
- 출처별 행 수, 색인 수, 디코드 실패 수는 색인의 `meta.sources`에 남는다. 색인의 해시 방식 버전(`meta.hash_version`)이 코드와 다르면 열기를 거부하므로 다시 만든다.
- 크기 변경, 재인코딩, 회색조, 약한 밝기 변화는 잡지만, 잘라 낸 사본, 여백을 넣은 사본, 뒤집거나 회전한 사본은 놓칠 수 있다.
- val, test 폴더를 학습에 쓸지는 사용자가 정한다. 벤치마크 이미지는 그와 별개로 항상 뺀다.

### 10.7 실행 사이의 claim

`synthesis-claims.sqlite`가 이미지 해시별 소유 실행을 기록한다. 후보 수집은 다른 실행이 claim한 이미지를 건너뛰고, 계획은 시도할 만큼 claim하며, finalize는 승인되지 않은 claim을 해제한다. 승인 행의 주 이미지와 짝 이미지의 claim은 유지된다.

- finalize에 도달하지 않고 포기하는 실행은 `$HARNESS release-claims --abandon --reason "<사용자 원문>"`으로 승인되지 않은 claim을 해제한다. 이때 `run/ABANDONED.json`이 남아 그 실행은 다시 실행하면 `run_abandoned`로 거부된다. claim이 풀린 이미지를 다른 실행이 가져갔을 수 있기 때문이다.
- 끝난 실행은 `--abandon` 없이 쓴다. 실행 중이면 거부된다.

### 10.8 도구

| 어댑터(`required_tool_adapters`) | 함수 | 동작 |
|---|---|---|
| `zoom_in_trace` | `zoom_in(bbox, image=1)` | 입력 이미지의 `[x1,y1,x2,y2]`(0~1 비율) 영역을 잘라 이미지 관측으로 돌려준다. 각 변은 3% 이상이면서 24px 이상, 면적은 70% 이하이다. 입력과 확대본을 합쳐 대화당 이미지는 최대 3장이다 |
| `calculator_trace` | `calculate(expression)` | 사칙연산, 나머지, 정수 거듭제곱만 계산한다 |
| `date_trace` | `date_calc(operation, date, end_date, days)` | `days_between`(시작일 미포함 일수), `add_days`, `weekday` |
| `statistics_trace` | `statistics(values, measures)` | 개수, 합계, 평균, 중앙값, 최솟값, 최댓값, 범위, 표본과 모집단 표준편차, 정렬 |
| `text_count_trace` | `count_text(text)` | 공백 포함과 제외 글자 수, 단어 수, 줄 수 |
| `unit_trace` | `convert_unit(value, from_unit, to_unit)` | 길이, 넓이, 무게, 부피, 속도, 시간, 온도의 고정 환산 |
| `web_search_trace` | `web_search(query)` | Tavily 검색(결과 3건). 검증된 서비스 프로필이 있어야 제공되며, 대화당 최대 2번이다 |

- 도구 설명은 `src/kava/tooling.py`의 `TOOL_SCHEMAS`이며, 로더가 모든 행에 현재 문구를 적용한다. 호출은 대화당 8회 이하이고, 도구 결과 턴은 호스트가 실제 결과로 채운다. 현재 지원 상태는 `capabilities` 명령으로 확인한다.
- 작성 모델은 `tool_calls`를 제안만 한다. 그래프의 `execute_tools` 노드가 허용된 함수만 실행하고, 모델이 쓴 관측을 실제 결과로 바꾼다. 실행 기록에는 요청(이름, 인자, 호출 id, 원본 이미지 해시, backend), 실제 결과, 경과 시간, 파일 해시가 들어간다. 원본 수정 행은 원본 행에 있던 도구만 쓸 수 있다.
- 결정적 도구(`calculate`, `zoom_in`, `date_calc`, `statistics`, `count_text`, `convert_unit`)의 인자 오류는 실행 기록 없이 작성자에게 돌아간다. 그 턴의 호출이 하나뿐이면 같은 회차 안에서 한 번 다시 이어 쓰게 하며, 두 번째 거절은 `tool_execution_failed:<오류>`로 그 회차의 지적이 된다.
- **zoom_in 좌표 자릿수:** 네 값이 모두 0.01 단위인 상자는 실행 전에 호스트가 바깥쪽으로 0.001~0.009씩 넓힌다(`graph.finer_zoom_box`). 학습 로더가 좌표를 0~1000 정수로 바꿀 때 상자가 모두 10의 배수가 되지 않게 하기 위해서이다. 원래 상자는 `zoom_boxes_written`에 남고, 수치 검사는 넓힌 상자에 한해 원래 값도 좌표로 인정한다.
- **web_search:** 서비스 프로필은 `tool_services.web_search_trace`(`credential_env`, `verification_file`)이다. 합성 runner의 `--verify-search`가 실제 1크레딧 검색으로 검증 파일을 만들며, 검증 파일은 도구와 로더 구현 해시(`src/kava/tooling.py`, `src/kava/data/vlm.py`, `tool_support.py`, `search_budget.py`)에 묶인다. 검증한 뒤 코드를 바꾸면 그 작업 폴더는 버린다. 검증 없이 `web_search_trace`를 요구하면 준비 단계에서 멈춘다.
- **Tavily 크레딧:** 검색 1회는 basic 1크레딧이다. 원장(`tavily_budget_path`, 상한 `tavily_credit_limit`)은 네트워크 전에 예약하고, 시간 초과와 미확정 검색은 환불하지 않으며 같은 질의를 자동으로 다시 보내지 않는다. 같은 검색어의 완료 결과는 24시간 재사용한다. 웹 검색 레시피는 배치의 최악 사용량(작업당 2회 × 수정 차수)을 빼고도 `web_credit_reserve` 이상 남을 때만 작업에 배정된다. 원장 상한에 도달한 검색은 그 작업만 `web_search_budget_exhausted`로 보내고 실행은 계속된다. 공급자가 사용 한도를 알리면 `usage_limit`으로 멈추고, 이후 검색은 `tavily_usage_requires_reconciliation`으로 멈춘다.
- 검색 결과와 이미지 속 문장은 신뢰하지 않는 근거로 다룬다. 검색 시각과 캐시 재사용 여부는 실행 기록에만 남고, 학습용 tool 턴과 검토 모델과 감독 모델이 보는 관측에서는 뺀다.

### 10.9 텍스트 레시피

`modality: text` 레시피는 학생에게 이미지 없이 텍스트만 준다. 작업은 claim과 출처를 위해 후보 이미지를 그대로 갖지만, 작성자, 검토 모델, 감독 모델은 이미지를 보지 않고, zoom_in은 제공되지 않으며, 내보낸 행에는 이미지가 없다.

- `text_source: truth`: 후보의 표와 차트 정답을 텍스트 표(`source_text`)로 바꾸어 작성자에게 주고, 첫 질문이 그 표를 글자와 줄바꿈 그대로 한 번 인용해야 한다(`source_text_not_quoted`). 수치 검사는 그대로 적용된다. `kinds`는 `table`과 `chart`만 쓸 수 있다.
- `text_source: none`: 작성자가 소재(`text_topic`, 작업 id 해시로 고정)에 맞추어 스스로 완결된 질문을 만든다. 정답이 없는 후보에만 배정되며, 검토에만 의존한다. `kinds`와 `truth_filter`를 쓸 수 없다.
- 텍스트 레시피는 입력 이미지 1개 자리, `text_source` 필수, zoom_in 금지 조건을 지켜야 한다.

### 10.10 작성과 이어 쓰기

- 첫 작성은 첫 도구 호출에서 멈춘다. 호출 뒤에 쓴 턴(결과를 보기 전의 답, 지어낸 결과)은 버리고, 빈 tool 자리표시 턴은 실제 결과로 교체한다. 아직 실행하지 않은 호출의 id는 호스트가 `call_1`, `call_2`… 순서로 다시 매긴다.
- 도구를 실행한 뒤의 이어 쓰기는 다음 assistant 턴 하나만 받는다(`contracts.NextTurn`). 호스트가 새 턴을 대화 끝에 붙이고, 그 턴에 호출이 있으면 실행한 뒤 다시 이어 쓰기를 부른다. 이어 쓰기 요청에는 그 회차의 검사와 검수 지적과 앞선 회차의 최종 턴이 들어간다.
- 원본 수정의 이어 쓰기는 고정된 앞부분을 포함한 전체 Draft를 다시 받는다. 고정된 앞부분을 바꾸면 `tool_continuation_changed_observations_or_invented_results`로 거절한다.
- 저장하는 행은 호스트가 가진 앞부분과 실제 도구 결과를 쓰고, 작성자가 다시 적은 사본은 버린다. Stage 2 캡션은 호스트가 비운다.
- **출처 id 오타:** 64자리 16진수 본문 전체가 제공된 id 하나와 같으면 종류 접두사가 달라도 그 id로 고친다. 그 밖에는 같은 접두사 안에서 제공된 id 하나와만 가까우면(유사도 0.9 이상) 고치고, 그것도 아니면 앞 8자나 뒤 8자가 같은 id 하나로 고친다. URL과 도구 호출 항목은 지운다. 고친 뒤에도 맞지 않으면 `invalid_combination_provenance`로 수정 회차로 간다.

### 10.11 결정적 검사

- **정답 주석:** 표는 병합 셀까지 펼친 격자, 제목, 단위, 설명을, 차트는 제목, 범례, 축, 계열 값, 값 인쇄 여부, 설명을 `host_ground_truth`로 작성자와 검토 모델에게 준다. 학생은 이미지와 도구 결과만 본다.
- **수치 근거:** 질문, think, 답, 계산식의 모든 수는 주석 값(반올림 포함)이거나 calculate 결과여야 한다. 허용 예외는 단위 상수, zoom 좌표, 한 자리 수, 질문의 31 이하 정수이다. 질문에는 calculate 결과도 쓸 수 없다. 위반은 `number_not_in_ground_truth:<위치>`로 보류되며, 고치는 방법이 작성자에게 함께 간다.
  - 말줄임표 앞의 수는 소수 한 자리 이상이고 calculate 결과를 그 자릿수에서 버린 값과 같을 때만 인용으로 인정한다.
  - 정답 주석과 질문의 "N천", "N만", "N억", "N조"는 실제 값도 허용한다.
  - 답과 think에서 실제 검색 결과 URL을 지운 뒤 숫자를 본다. 잘린 URL은 `cited_url_not_in_search_results`로 잡는다.
- **장면 글자:** 숫자는 글자 정답에 있어야 하며 한 자리 숫자도 검사하고 반올림을 허용하지 않는다. 전화번호, 시각, 날짜, 코드 같은 숫자 묶음은 이미지 글자와 표기 그대로 같아야 한다(`text_not_in_scene_text`). 줄 맨 앞의 번호 목록 표시와 `Picture 2` 같은 이미지 번호는 뺀다.
- **형식:** 도구 호출이 없는 중간 턴에는 think를 둘 수 없다. 도구 호출 턴에는 진행 문장(value)이 없어도 think를 둘 수 있다. `[이미지 #1]`과 `<image>` 표기, 필수 도구 누락과 금지 도구 사용, 행의 언어와 맞지 않는 think는 거절한다.
- **think 자리:** `require_think`는 마지막 답과 도구 호출 턴에 think를 둔다는 뜻이다. 도구 없는 여러 턴 행은 한 표본으로 학습되어 마지막 think만 렌더되므로 앞선 답의 think는 비운다.
- **실행 기록과 라벨:** 호출마다 실행 기록이 있어야 하고 요청 이름, 인자, id가 일치해야 한다. 실제 로더 라벨 검사로 이미지 수(3장 이하), 자리표시 대응, 도구 턴 think의 학습 구간, 도구 결과와 이미지의 마스킹을 확인한다.
- **검토:** 작성 근거 설명 없이 후보, 원본, 정답 주석, 실제 관측, 확대 이미지를 보고 판정한다. `max_revisions`회 수정 뒤에도 해결되지 않으면 보류한다.

### 10.12 감독, 회고, 개선 루프, 메모리

**감독 표본:** 배치를 커밋한 뒤 그 배치의 승인 행에서 결정적으로 고른 표본을 감독 모델이 1차 결과와 생성 과정을 모르는 상태에서 다시 판정한다.

- 판정은 `approve`(사소한 개선 여지만 있으면 `severity: minor`) 또는 `reject`(`severity: major`)이다. 거절한 행은 `supervisor_rejected`로 보류하고 승인 레지스트리의 승인을 지운다.
- 최근 `supervision_window`개 가운데 `supervision_min_samples`개 이상이 쌓였고 거절률이 `supervision_max_reject_rate`를 넘으면 `supervisor_reject_rate_exceeded`로 멈춘다.
- 호출이 실패하면 그 표본만 `unavailable`로 남기고 계속한다. 기록은 `inventory.sqlite`의 `supervision` 표와 `run/supervision.json`이다. 감독을 마치지 않은 배치가 있으면 부분 내보내기와 `curate`가 기다린다.

**배치 회고:** 첫 배치 뒤와 `retrospective_every`개 배치마다 회고 모델이 결정적 통계(레시피, 원천, 작업 종류별 시도, 승인, 보류, 보류 사유 상위, 역할별 호출, 토큰, 비용, 감독 결과, 현재 조정값과 허용 범위)를 읽는다.

- 합성 실행에서만 `recipe_weight`(배수)와 `source_keep_rate`(원천 후보를 시도할 비율)를 허용 범위 안에서 바꾸며, 범위 밖 값은 경계로 자르고 허용되지 않은 키는 `refused`로 남긴다. 적용은 다음 배치부터이다.
- 개선 루프를 켠 실행에서는 `recipe_weight`를 1 아래로 내리는 조정을 소진된 레시피에만 적용하고, 다른 레시피에 대한 감소는 `improve_before_reducing`으로 거부한다.
- 그 밖의 제안은 `escalations`(선택지와 권장안)로만 남는다. `pause: true`면 `retrospective_requests_user_decision`으로 멈춘다.
- `harness_issues`에는 작성 지침으로 고칠 수 없는 하네스 쪽 문제가 근거와 함께 남는다. 실행은 멈추지 않는다.
- 기록은 `tuning`, `batch_log` 표와 `run/retrospective.json`이다. 호출이 실패하면 그 회고만 건너뛴다.

**자동 개선 루프(`improvement.py`):** 시도와 판정은 사용자 결정을 기다리지 않고 자동으로 진행된다.

1. 회고 입력에 진행 중인 시험의 판정, 빈 자리 수, 후보 레시피(지시문, 필수 도구, 누적 시도와 승인, 쓰이고 있는 지침, 지난 시험 기록, 최근 보류 근거)가 들어간다.
2. 회고 모델이 레시피마다 원인(`cause`)과 작성 지침(`note`, 10~600자)을 낸다. 길이 조건을 어긴 지침이 하나라도 있으면 그 회고 출력 전체가 스키마 오류로 버려진다.
3. 지침은 작업 출처 id와 시험 id의 해시로 정한 실험군의 작성자에게만 간다. 대조군은 그때까지 채택된 지침만 받는다. 검토 모델과 감독 모델은 지침을 보지 않는다.
4. 판정(`improvement.decide`, 감독 거절 반영 뒤의 최종 승인 기준):
   - 실험군의 감독 거절이 대조군보다 2건 이상 많으면 `drop`이다.
   - 두 군이 모두 `improvement_min_attempts` 이상이고 실험군 승인율이 높으며 단측 Fisher 검정 p가 0.1 미만(두 군이 모두 그 두 배 이상이면 0.15 미만)이면 `adopt`이다.
   - 두 군이 모두 최소 시도 수 이상인데 실험군 승인율이 높지 않으면 `drop`이다.
   - 최소 시도 수의 네 배에 도달하거나, 두 배에서 p가 0.3 이상이거나, 최대 배치 수에 도달하면, 실험군이 앞서고 두 군이 모두 8건 이상이며 p가 0.1 미만일 때만 `adopt`이고 아니면 `drop`이다.
   - 직전 회고 이후 시험의 시도가 늘지 않았으면 레시피가 배정에서 빠진 것으로 보고 같은 기준으로 판정하되, 판정할 수 없으면 `stalled`로 끝내며 실패 수에 넣지 않는다. 그 밖에는 `continue`이다.
5. 채택된 지침은 그 레시피의 모든 시도에 쓰인다(레시피마다 최근 4개까지). 폐기되면 실패 수가 늘고, `improvement_max_failures`에 도달하면 그 레시피는 소진된다.
6. 기록은 `run/improvement.json`(`state`의 `active`, `adopted`, `failures`, `history`, `latest`의 판정과 시작과 거절, `harness_issues`)이다.

채택 판정의 p 기준은 느슨하고 여러 지침을 시험하므로, 채택된 지침을 다음 실행 템플릿의 `writer_notes`로 옮기기 전에는 채택 뒤의 시도만으로 다시 확인한다(지시문에는 넣지 않는다). 지시문은 검수자와 감독도 읽으므로, 지시문에 넣으면 측정한 조건과 달라지고 검수 기준이 바뀐다.

**운영 메모리(`memory.py`, `memory_path`):** 회고가 역할 묶음마다(작성 `draft`, 원본 검수 `audit`, 검토 `review`, 판단 `judgment`: 진단, 준비, 수량, 해석) 짧은 운영 메모를 관리한다.

- 메모와 회고 기록은 `memory_path`의 SQLite 파일 하나에 실행 종류(검수, 합성)별로 남으므로, 같은 종류의 다음 실행이 이어서 쓴다. 합성 실행은 원본 검수를 하지 않으므로 `audit` 메모를 쓰지 않는다.
- 회고는 `memory_updates`로 메모를 추가(`add`), 수정(`revise`), 은퇴(`retire`)시킨다. 역할 묶음마다 활성 메모는 5개 이하이고 메모 하나는 300자 이하이다. 조건에 맞지 않는 변경은 사유와 함께 거부된다.
- 배치는 시작할 때 활성 메모의 스냅숏을 원장에 고정하므로, 재개한 배치도 같은 요청을 보낸다. 감독은 메모를 보지 않는다.
- **가드:** 실행마다, 작성, 원본 검수, 검토 메모가 들어간 배치의 감독 결과를 그 메모가 처음 들어가기 전의 결과(기준선)와 비교한다. 기준선은 표본이 `memory_guard_min_samples` 이상이면 (거절+1)/(표본+2), 그보다 적으면 `memory_guard_fallback_rate`이고, 여기에 `memory_guard_margin`을 더한다. 메모의 결과가 `memory_guard_min_samples` 이상이고 단측 이항검정 p가 `memory_guard_alpha` 미만이면 호스트가 그 메모를 끈다(`guard_retired`). 가드로 꺼진 메모는 근거가 있으면 다시 넣을 수 있다. 판단 메모는 감독 표본과 관계가 없어 가드 대상이 아니다.

### 10.13 학습 형식

내보낸 행은 `image`(원본), `tools`(호스트 스키마), `conversations`, `tool_receipts`를 가진다.

```text
human: 질문
gpt:   value=짧은 진행 문장(비워도 됨), think=호출 판단 근거, tool_calls=[{id: call_1, name: zoom_in, arguments: {bbox}}]
tool:  name, tool_call_id, value={"name","call_id","output":{bbox,image,width,height}}, image=<export>/observations/<sha256>.png
gpt:   value=최종 답, think=관측에 근거한 풀이
```

- 하네스는 좌표를 0~1 비율로 저장하고 도구도 0~1로 실행한다. 학습 로더(`src/kava/data/vlm.py`)가 학습 직전에 좌표를 0~1000 정수로 바꾸고(`scale_boxes`, `scale_tool_schema`), 패딩 좌표계 원천은 먼저 패딩 없는 좌표계로 바꾼다(`unpad_boxes`). 렌더는 학습용 채팅 템플릿이 한다.
- 입력 이미지가 2~3장이면 행에 `images: [주 이미지, 짝 이미지…]`가 있고, 첫 사용자 턴 앞에 `Picture k: ` 줄을 이미지 수만큼 둔다. 로더는 입력 이미지 다음에 도구 관측 이미지를 등장 순서대로 붙이며, 행당 이미지는 입력과 관측을 합쳐 최대 3장이다.
- think는 마지막 사용자 질문 이후의 assistant 턴(도구 호출 턴과 최종 답)에만 렌더된다. 앞선 질문 루프에 think가 있으면 그 루프 끝에서 자른 표본을 따로 만들어 그 think를 학습한다(`loop_samples`).
- 학습 라벨에는 assistant 호출, 답, think만 들어가고 도구 정의, 사용자 턴, 도구 결과, 이미지 토큰은 마스킹된다. 하네스 라벨 검사(`labels.py`)가 같은 표본 규칙과 템플릿으로 이를 확인한다.

## 11. 호출 실패 처리(`local_backend.py`)

- 과금이 없고 답이 서로 독립이므로, 답을 받지 못한 요청은 다시 보내도 된다. 연결 거부와 끊김, 연결 시간 초과, 408, 429, 502, 503, 504는 10, 30, 60, 120, 240초 뒤 다시 보낸다. 그래도 답이 없으면 그 호출을 `not_dispatched`로 기록하고 `local_model_server_unavailable`로 멈춘다. 같은 모델을 기다리던 다른 호출도 곧바로 멈춘다.
- 요청을 보낸 뒤 시간 안에 답이 오지 않은 호출(`model_timeout`), 요청 거부(400, 422 등)와 서버 오류(500), 읽을 수 없는 답(`invalid_response`), `max_tokens`에서 잘린 답(`max_tokens_truncated`), 내용이 없는 답은 그 항목만 보류하고 다시 보내지 않는다. 한 모델에서 같은 종류가 5회 이어지면 `local_model_repeated_<종류>`로, 시간 초과가 5회 이어지면 `local_model_server_overloaded`로 멈춘다.
- 3xx와 401, 403, 404, 405는 서버 주소나 `served_name`이 틀렸다는 뜻이라서 곧바로 `local_model_server_refused`로 멈춘다.
- 프로세스가 요청 도중 끝나 `intent`나 `uncertain`으로 남은 호출은 재개할 때 자동으로 다시 보낸다(원장 이벤트 `local_effect_resent`). 완료 기록 없이는 아무것도 커밋되지 않기 때문이다.
- 판단 역할(`diagnose`, `prepare`, `quantity`, `interpret`)의 호출은 한 항목만 보류할 수 없으므로, 그 호출이 실패하면 실행이 그 실패(`model_turn_failed:<코드>`)로 멈춘다. 실패로 기록된 호출은 재개해도 자동으로 다시 보내지 않고 `ambiguous_external_call_requires_reconciliation:<호출 id>`로 멈춘다. 다시 보내려면 `authorize-retry`가 필요하다(6.7절).
- 이관(6.5절)으로 넘어온 이전 실행의 호출도 같은 규칙을 따른다. 실패로 기록된 호출은 새 실행에서 다시 보내지 않고 그 항목을 보류한다(`migrated_effect_quarantined_no_automatic_retry`, `historical_effect_quarantined_no_automatic_retry`). `intent`나 `uncertain`으로 남은 호출은 그 모델이 지금도 레지스트리의 `openai_compatible` 항목이면 다시 보내고, `historical` 항목이거나 레지스트리에 없으면 다시 보내지 않고 보류한다.
- 남기는 오류 글에서는 API 키, Bearer 토큰, JWT, 세션 키와 토큰 필드의 값을 가린다(`failures.public_error`).

## 12. 내보내기와 학습 사본

### 12.1 `export`

- 끝난 실행은 runner가 `<BASE>/export`로 내보낸다. 결과는 `stage1.jsonl`, `stage2.jsonl`, `provenance.jsonl`, `provenance.json`, 그리고 zoom 관측을 복사한 `observations/<sha256>.png`이다. 호출 기록이 `run/`을 가리키므로 `run/`은 지우지 않는다.
- 내보내기는 승인 행마다 라벨, 이미지 해시, 독립 승인, 검수 독립성, 도구 실행 기록을 다시 검사한다. 좌표 보존 규칙을 어긴 승인 행은 내보내지 않고 `excluded_rows`에 센다. 내보내기 경로는 저장소와 원본 데이터 밖이어야 하며, 실제 모델 백엔드가 아닌 대역 백엔드로 만든 실행은 내보낼 수 없다(`test_doubles_cannot_export_training_data`).
- 배치 경계에서 멈춘 합성 실행의 커밋된 승인 행만 내보내려면 `$HARNESS export --partial-synthesis --output <BASE>/export-partial-<이름>`을 쓴다. 감독을 마치지 않은 배치가 있으면 거부된다.
- 검수 실행의 내보내기는 원본 매니페스트를 바꾸지 않는다. 검수 결과를 반영한 학습 사본은 `curate`가 만든다.

### 12.2 학습 사본(`curate.py`)

`curate`는 검수 결과를 반영한 학습 매니페스트 사본을 새 버전 폴더로 만든다. 원본 매니페스트는 그대로 둔다(진행 중인 검수 실행은 끝에 덧붙인 줄만 받아들인다). 검수 실행은 읽기만 하며, 인덱스를 SQLite 백업으로 복사한 뒤 그 사본에서 배분을 다시 계산한다. 모델 호출은 없다.

```bash
cd <검수 실행>/frozen-runtime && <PY> -m tools.klava_curation.curate --config <검수 실행>/config.json --work <검수 실행>/run \
  --output <사본 폴더> [--synthesis-export <내보내기 폴더>]... [--remove-export <내보내기 폴더>]... \
  [--on-check-failure stop|drop] [--scratch <로컬 폴더>]
```

- 검수가 승인한 원본 행은 최종 행으로 바꾼다. 바꾸기 전에 내보내기와 같은 검사(좌표계, 라벨, 이미지, 독립 승인, 검수 독립성, 도구 실행 기록)를 하며, 기본값(`stop`)에서는 검사에 실패한 행이 있으면 빌드를 멈추고, `drop`이면 그 행을 뺀다.
- 검수가 보류하거나 제외한 원본 행, 배분에서 빠진 행(평가 겹침, 중복), 검수 전에 평가 겹침으로 처리된 행은 뺀다. 다만 판정 없이 인프라 사유(호출 실패, 묶음 호출이 판정하지 않은 행 등)로만 보류된 행은 판정될 때까지 원본을 유지한다.
- 검수가 아직 처리하지 않은 행과, 이미 매니페스트에 덧붙인 합성 행은 바이트 그대로 둔다.
- 합성 내보내기의 Stage 파일을 끝에 덧붙인다. 현재 버전의 내보내기(빌드 뒤 바뀌지 않은 것)에 `--synthesis-export`로 준 새 내보내기를 더하고, `--remove-export`로 준 것을 뺀다. 같은 행이 내보내기 사이에 두 번 있거나 이미 매니페스트에 있으면 빌드를 멈춘다.
- config의 말뭉치와 라벨 계약 키가 실행 바인딩과 다르면 `curate_config_differs_from_the_run_binding`으로 거부한다. 커밋된 배치의 감독 표본이 끝나지 않았거나, 답하지 않은 감독 정지가 있으면 기다리라고 거부한다.
- 결과는 `<사본 폴더>/<빌드 시각>/`에 학습 매니페스트와 같은 이름의 Stage 파일, 줄 단위 변경 기록 `provenance.jsonl`, `summary.json`으로 남고, `<사본 폴더>/current`가 새 버전을 가리킨다. 학습 스크립트(`src/kava/scripts/vlm_*.sh`)에는 환경 변수 `DATA_MANIFEST`로 이 `current` 폴더에 있는 Stage 파일의 경로를 준다. `DATA_MANIFEST`를 주지 않으면 스크립트는 저장소 루트의 `data/vlm/stage1.jsonl`(`vlm_pretrain.sh`)이나 `data/vlm/stage2.jsonl`(`vlm_finetune.sh`, `vlm_finetune_lora.sh`)을 쓰며, 그 파일이 없으면 시작하지 않는다.

## 13. 관측, 비교, 추정

아래 표의 관측 명령은 읽기 전용이며 모델을 부르지 않는다.

| 명령 | 보여 주는 것 |
|---|---|
| `<PY> -m tools.klava_curation.status --runs <작업 폴더들의 상위 폴더>` | 폴더마다 종류, runner 단계(`step`), 실행 중 여부, 상태, 다음 runner 단계(`next_runner_step`), 기록된 배치 수, 검수 실행 계보(`audit_runs_recorded`) |
| `<PY> -m tools.klava_curation.status --work <BASE>/run [--rejections N] [--full] [--receipt-models] [--tavily <원장>]` | 정지 사유, 감독, 최근 회고, 기록된 배치 수(`batches_logged`), 누적 승인과 보류, 보류 사유, 감독 거절. `--full`은 역할별 호출과 비용, 결과 수(큰 실행에서는 수 분), `--receipt-models`는 완료 기록의 모델, 공급자, 계정 종류 |
| `<PY> -m tools.klava_curation.progress --work <BASE>/run --once [--format compact]` | 진행 한 줄 |
| `<BASE>/model-check/model-verification.json` | 마지막 `--verify-models` 결과 |

- `step` 값은 `config_only`, `frozen`, `partial_prepare`, `prepared`, `planned`, `first_check_done`, `exported`, `superseded`, `retired`, `abandoned`, `unused`이다. `superseded`, `retired`, `abandoned`인 폴더는 다시 실행할 수 없다. `unused`는 `UNUSED.json`을 둔 폴더를 표시할 뿐이며 runner가 막지는 않는다.
- `inspect`와 `report`는 엔진을 열어 상태 파일을 쓰므로 관측에 쓰지 않는다. SQLite는 `mode=ro`로 연다.
- **레시피별 결과:** `run/report.json`에는 레시피별 집계가 없다. 배치별 결정적 집계는 `inventory.sqlite`의 `batch_log.stats`의 `recipe`(레시피마다 `attempts`, `approved`, `held`, `held_reasons`)에 있다.

  ```bash
  <PY> - <BASE> <<'PY'
  import collections, json, sqlite3, sys
  db = sqlite3.connect(f"file:{sys.argv[1]}/run/inventory.sqlite?mode=ro", uri=True)
  total = collections.defaultdict(collections.Counter); reasons = collections.defaultdict(collections.Counter)
  for (stats,) in db.execute("select stats from batch_log"):
      for recipe, v in (json.loads(stats).get("recipe") or {}).items():
          total[recipe].update({k: v.get(k) or 0 for k in ("attempts", "approved", "held")})
          reasons[recipe].update(v.get("held_reasons") or {})
  for recipe, c in sorted(total.items()):
      print(recipe, dict(c), [r[:80] for r, _ in reasons[recipe].most_common(3)])
  PY
  ```

- **배치 시간 분석:** 배치 구간(`batch_log.committed_at` 사이)마다 노드별 호출 수와 지연을 센다. 호출은 모델의 자리를 잡은 뒤에 의도를 기록하므로, 같은 시각에 진행 중인 호출 수가 레지스트리 `concurrency`에 붙어 있는지와 vLLM 지표의 대기 요청 수로 서버 병목을 판단한다.

### 13.1 검수 모델 후보 비교(`compare_judges.py`)

```bash
<PY> -m tools.klava_curation.compare_judges --source <검수 실행>/run --registry <레지스트리> --models <이름>[:<effort>],... \
  [--config <BASE>/config.json | --image-batch-size K] [--sample 400] [--seed <문자열>] [--workers N] --out <폴더> [--retry-failures]
```

- 커밋된 원본 판정에서 데이터 원천, 이미지 여부, 판정별로 층화한 표본을 고정 시드로 만들고, 운영 코드(`full.audit_jobs`, `graph.audit_data`)로 같은 이미지의 행을 묶은 요청을 후보 모델마다 보낸다. 후보는 `openai_compatible` 항목이어야 한다.
- 기록된 판정과의 일치율, 혼동 행렬, 층별 일치율, 기록 판정을 낸 모델별 일치율, 스키마 실패, 시간 초과, 지연, 토큰을 `report.md`와 `report.json`에 쓴다.
- 원천 실행은 읽기만 한다. 답은 모델의 식별 정보와 요청으로 캐시하므로 다시 실행하면 보내지 않은 요청만 보내고, 같은 이름의 항목을 고치면 새로 보낸다. 실패한 요청은 `--retry-failures`를 줄 때만 다시 보낸다.
- 원본 데이터를 모델 서버로 보내는 명령이다.

### 13.2 비용과 기간 추정

- 근거는 같은 설정으로 실행한 최근 실행의 실측(`status --work <BASE>/run --full`의 역할별 호출, 토큰, 비용, 배치당 시간)이다. 실측이 없으면 추정임을 밝히고, 첫 배치 뒤 다시 추정한다.
- 검수는 남은 행 수 × 최근 실행의 행당 사용량으로 추정한다. 재검수 대기 행은 수정과 재작성이 많아 행당 사용량이 크므로 따로 센다.
- 모델 호출에는 과금이 없고(`cost_usd` 0), 한도는 GPU 할당 기간과 서버 처리량이다.
- 감독 표본 1개는 감독 모델 호출 1회, 회고 1회는 회고 모델 호출 1회이다. 개선 루프에서 시험 중인 레시피는 가중치 배수가 시험 배수 이상으로 올라가며, 그런 레시피는 대개 도구를 여러 번 쓰므로 배치당 작성 호출과 배치 시간이 늘어난다.

### 13.3 권장 설정

템플릿 값에서 시작해 아래 규칙으로 조정한다. 실행에 묶인 설정은 그 실행에서 바꾸지 않는다.

| 설정 | 권장값 | 조정 규칙 |
|---|---|---|
| `concurrency` | 검수 512, 합성 256 | 그래프가 동시에 실행하는 작업 수의 상한이다. 모델 서버의 동시 호출은 레지스트리 `concurrency`가 정한다 |
| `batch_size`(검수) | 2048 | 배치 하나가 30분 안팎에 끝나는 크기로 맞춘다. 최근 실행의 배치당 시간으로 다시 정한다 |
| `new_image_limit`(합성) | 128(최대 256) | 한 배치의 병렬도 상한이기도 하다 |
| `image_audit_batch_size` | 8 | 바꾸려면 같은 층화 표본(300~500행)에서 1과 비교한 뒤 채택한다. `text_audit_batch_size`는 1로 둔다 |
| `max_revisions` | 2 | |
| 감독 | 처음 3배치 16개, 이후 배치마다 8개, 창 40, 최소 20, 거절률 상한 0.15 | |
| `retrospective_every` | 5 | |
| 회고 조정 범위(합성) | 레시피 배수 0.25~4, 원천 시도 비율 하한 0.25 | 파일럿은 모두 1 |
| 개선 루프(합성) | `improvement_trials: true`, 나머지는 기본값 | 파일럿은 끈다 |
| `reused_share` | 0.25 | `reuse_trained_images`일 때만 둔다 |
| 레지스트리 `concurrency`, `max_tokens`, `timeout_seconds` | 서버 설정에 맞춘다 | `concurrency`는 서버의 복제본 수 × `--max-num-seqs` 이하로 정한다. `max_tokens`에서 잘린 답이 반복되면 늘린다 |

**파일럿:** 새 레시피나 지시문을 바꾼 레시피는 그 레시피들만 소량으로 먼저 실행해 품질을 확인할 수 있다. 파일럿 config는 본 합성과 같게 하되, `synthesis_recipes`에는 대상 레시피만 가중치 1로 두고, `approved_target`은 레시피 수 × 20, `max_attempts`는 그 1.5배, `new_image_limit`은 128로 둔다. 레시피별 결과를 비교할 수 있도록 회고 조정 범위를 모두 1로 두고 `improvement_trials`를 끈다. `source_roots`는 대상 레시피의 `kinds`에 맞는 원천으로 줄인다. 파일럿에서 승인된 행도 내보내서 학습에 쓸 수 있다.

### 13.4 데이터 뷰어(`viewer/`)

검수 결과의 수정 전후 비교와 합성 표본을 브라우저에서 확인하는 정적 페이지이다. 빌더는 실행 폴더를 읽기만 하고, 출력 폴더에 `index.html`과 `data/`(JSON 조각과 base64 JPEG 썸네일)를 쓴다. 모델은 부르지 않는다.

```bash
<PY> -m tools.klava_curation.viewer.build --audit-run <검수 실행 폴더> \
  [--synth-run <합성 실행 폴더 또는 내보내기 폴더> ...] --out <출력 폴더> [--seed <문자열>] [--audit-seed <문자열>]
```

- `--audit-run`은 `run/inventory.sqlite`가 있는 검수 실행 폴더이다. SQLite는 `mode=ro`로 열며, 빌더는 실행 데이터를 수정하지 않는다. 다만 실행 중인 실행의 데이터베이스를 읽으면 SQLite가 그 데이터베이스의 `-shm` 파일을 갱신할 수 있다. `--out`이 실행 폴더이거나 실행 폴더 안에 있으면 빌더가 거부한다. 여기서 실행 폴더란 `--audit-run`이나 `--synth-run`으로 준 실행 폴더, 그리고 `run/journal.sqlite`가 있거나 `config.json`과 `run/`이 함께 있는 폴더를 말한다. `--synth-run`으로 내보내기 폴더를 주었다면 그 상위 폴더(합성 실행 폴더)를 주어진 실행 폴더로 본다. `--out`이 주어진 실행 폴더를 포함해도 거부한다.
- `--synth-run`은 여러 번 주거나 한 번에 여러 개를 나열할 수 있다. 실행 폴더를 주면 그 아래의 `export/`를 읽고, `stage2.jsonl`과 `provenance.jsonl`이 있는 내보내기 폴더(부분 내보내기 등)를 직접 줄 수도 있다. 여러 실행의 행은 합쳐서 보여 주며, 같은 행 id가 두 번 나오면 중단한다.
- 표본: 검수는 승인 행에서 수정 200행, think 보강 50행, 통과 50행(원천마다 최소 8행)을 뽑고, 보류 행에서 사유 분류마다 고르게 80행을 뽑는다. 합성은 레시피마다 8행을 뽑는다. 합성 표본은 고정 시드(`--seed`, 기본값 `klava-viewer`)를 사용하고, 검수 표본은 빌드할 때마다 새 시드로 다시 뽑는다. 같은 검수 표본을 재현하려면 `data/index.json`의 `builder.audit_seed` 값을 `--audit-seed`로 준다.
- `--out`은 아직 없는 폴더이거나, 이 빌더가 이전에 만들어서 표지 파일 `.klava-viewer`가 들어 있는 폴더여야 한다. 그 밖의 경우(빈 폴더와 일반 파일, 심볼릭 링크 포함)에는 실행 폴더를 읽기 전에 거부한다. 기존 `--out`에는 쓰기 권한이 있어야 한다. `--out`이 아직 없다면 빌더가 그 폴더를 만들므로, 이때에만 상위 폴더(아직 없다면 가장 가까이 있는 상위 폴더)에 쓰기 권한이 필요하다. 필요한 쓰기 권한이 없으면 실행 폴더를 읽기 전에 거부한다. 빌더는 `--out` 안에 임시 폴더를 만들어 새 `data/`와 `index.html`을 쓴 뒤, `--out` 안에서 기존 `data/`와 `index.html`을 새 것으로 바꾼다. `--out` 폴더 자체는 옮기지 않으므로, 그 폴더의 권한 모드와 그룹, ACL은 바뀌지 않는다. 빌드가 도중에 실패하면 임시 폴더를 지우며, 기존 `data/`와 `index.html`은 그대로 남는다. 새 `data/`를 제자리로 옮기지 못한 경우에도 기존 `data/`를 원래 자리로 되돌린다. 다만 새 `data/`로 바꾼 뒤의 단계에서 실패하면 새 `data/`와 이전 `index.html`이 함께 남을 수 있으므로, 같은 `--out`으로 다시 빌드한다. 표지 파일은 빌더가 `--out`을 새로 만들 때만 쓰고, 다시 빌드할 때는 쓰지 않는다. 표지 파일이 심볼릭 링크이면 거부한다. 중단된 빌드가 `--out` 안에 남긴 `.build-*` 항목은 다음 빌드가 지운다. 다음 빌드는 진행 중인 다른 빌드의 `.build-*` 항목과 중단된 빌드가 남긴 항목을 구분하지 못하고 모두 지우므로, 같은 `--out`으로 빌드를 동시에 두 개 실행하지 않는다. 표지 파일을 쓰기 전의 빌더로 만든 출력 폴더에는 표지 파일이 없으므로, 그 폴더를 직접 지우거나 새로운 `--out`을 지정해야 한다. `data/`에는 원본 행의 텍스트와 썸네일이 들어 있다.
- 페이지는 `fetch`로 `data/`를 읽으므로 `file://`로 열면 동작하지 않는다. 출력 폴더를 웹 서버로 열어서 확인한다. 예: `<PY> -m http.server --bind 127.0.0.1 -d <출력 폴더> 8000`을 실행한 뒤 `http://localhost:8000/`을 연다. 이 서버는 그 기계 안에서만 접속을 받으므로, 다른 기계에서 보려면 SSH 포트 포워딩(예: `ssh -L 8000:127.0.0.1:8000 <호스트>`)으로 접속한다. 페이지를 더 이상 볼 필요가 없으면 서버를 멈춘다.
- 격리 모드(`-I`)로 실행하면 저장소 루트가 `sys.path`에 들어가지 않으므로, `<PY> -I tools/klava_curation/viewer/build.py ...`처럼 파일 경로로 실행한다. 빌더는 표준 라이브러리와 Pillow만 사용한다.

## 14. 주요 정지 사유와 대처

정지 사유는 `<BASE>/run/runtime-status.json`의 `reason`, 준비 단계의 질문은 `<BASE>/run/report.json`의 `pending_input`에 있다. 아래 표의 대처 열은 그 사유에서 택할 수 있는 처리 방법이다. 어떤 방법으로 처리할지, 실행을 재개할지는 사용자가 정한다.

| 사유 | 뜻 | 가능한 대처 |
|---|---|---|
| `user_requested_batch_boundary` | `request-stop` 또는 `--stop-after-batches`로 배치 경계에서 멈춤 | `run/stop-after-batch.json`이 있으면 `request-stop`에 의한 정지이다. 이어 가려면 그 파일을 지운 뒤 다시 띄운다 |
| `supervisor_reject_rate_exceeded` | 감독 거절률 초과 | `run/supervision.json`과 `status --work <BASE>/run --rejections 20`의 거절 사유를 본다. 계속하기로 하면 `acknowledge-hold` |
| `retrospective_requests_user_decision` | 회고가 판단을 요청함 | `run/retrospective.json`의 `latest.findings`와 `escalations`를 본다. 계속하기로 하면 `acknowledge-hold` |
| 사유 없이 `pending_input` | 준비 단계의 질문 | `pending_input[0].readiness.missing_information`과 `schema`를 보고, 답을 그 스키마의 JSON 파일 F로 만든다. 합성은 `--plan --selection F`, 검수는 `--selection F`로 띄운다(첫 확인 전이면 `--stop-after-batches N`도 붙인다) |
| `model_turn_failed:<코드>` | 판단 역할(`diagnose`, `prepare`, `quantity`, `interpret`)의 호출이 실패함(11절) | 서버 로그에서 원인을 확인한다. 재개하면 그 호출은 다시 보내지 않고 아래 사유로 멈춘다 |
| `ambiguous_external_call_requires_reconciliation:<호출 id>` | 실패로 기록된 호출이라서 자동으로 다시 보내지 않음 | 다시 보내기로 하면 `authorize-retry --call-id <id>` 뒤 재개한다. `retry_authorization_missing`은 이 승인이 없다는 뜻이다 |
| `local_model_server_unavailable` | 로컬 서버가 재시도 동안 답하지 않음 | 서버 로그와 GPU 상태를 확인하고, 서버가 다시 뜬 뒤 `--verify-models`를 거쳐 재개한다. 그 호출은 다시 보낸다 |
| `local_model_server_refused`, `local_model_repeated_<종류>`, `local_model_server_overloaded` | 주소나 `served_name`이 틀림, 같은 항목 실패가 5회 이어짐, 시간 초과가 5회 이어짐 | 레지스트리의 식별 정보를 고쳐야 하면 새 실행으로 이관하고, 서버 쪽 문제면 고친 뒤 재개한다. 보류된 항목은 `requeue-failed --local-failure <코드>`로 다시 처리할 수 있다 |
| `local_model_server_unreachable:<모델>`, `local_model_not_served`, `local_model_identity_mismatch` | 시작이나 재개 때 서버에 연결하지 못함, 목록에 `served_name`이 없음, `root`나 endpoint 파일이 항목과 다름 | 서버를 띄우거나 `base_url`을 고친 뒤 `--verify-models`로 확인하고 다시 띄운다. 체크포인트가 다르면 다른 모델이 떠 있는 것이다 |
| `tavily_usage_requires_reconciliation` | 공급자가 사용 한도를 알린 뒤의 검색 | 원장과 공급자의 사용량을 대조한다 |
| `cycle_next_boundary_implausible`, `cycle_hard_stop_passed`, `cycle_timing_stale` | 주기 합성의 시간 정보가 맞지 않음(10.2절) | 사유 끝의 안내(`resume_later_or_new_folder`, `new_folder_required`, `authorize_retry_or_new_folder`)를 따른다 |
| `run_already_active` | 같은 폴더의 실행이 이미 실행 중 | 새로 띄우지 않는다 |
| `config_or_implementation_changed_new_run_required` | config, 역할별 모델과 그 식별 정보, 코드 사본 가운데 하나가 실행에 묶인 것과 다름 | 새 폴더로 이관하거나 다시 준비한다 |
| `audit_scope_has_active_run:<폴더>`, `audit_run_superseded:<폴더>`, `audit_run_unrecorded_requires_register`, `run_abandoned` | 실행 계보나 포기 기록이 중복 작업을 막음 | 6.5절, 10.7절 |
| `audit_run_retired:` | `retire-audit-run`으로 끝낸 검수 실행을 다시 띄움 | 다시 실행할 수 없다. 판정을 이어 가려면 새 폴더에서 이관한다(6.5절) |
| `audit_run_scope_changed` | 실행 계보에 기록된 말뭉치 범위(매니페스트, `data_root`, `image_families`)가 config와 다름 | 바뀐 말뭉치로는 이 실행을 이어 갈 수 없다(6.5절) |
| runner 상태 `stop_request_present` | `run/stop-after-batch.json`이 남아 있어 runner가 시작을 거부함 | `request-stop`으로 멈춘 실행이다. 이어 가려면 그 파일을 지운 뒤 다시 띄운다(6.4절) |
| runner 상태 `first_check_required`, `plan_required`, `not_prepared`, `not_frozen`, `config_placeholders_left`, `runner_placeholders_left`, `model_registry_required`, `shared_state_path_required` | runner가 단계 순서나 설정을 거부함 | `runner-status.json`의 `next`를 따른다 |

표에 없는 사유는 `runtime-status.json`의 사유와 증거를 보고, 코드(`local_backend.py`, `journal.py`, `full.py`, `graph.py`)에서 그 사유가 나오는 조건을 확인한다.

## 15. 검증 범위와 한계

- 이 하네스의 테스트 묶음은 공개 저장소에 포함하지 않았다.
- runner 템플릿은 이미 있는 검수 실행의 판정을 이어받아 시작한다(6.3절의 `--prepare --from`). 기록이 없는 첫 검수 실행을 runner로 시작하는 경로는 템플릿에 없다.
- 추론 스크립트(`src/kava/eval/vlm_generate.py`)는 도구 호출 루프(zoom 관측, 웹 검색)를 실행하지 않는다. 도구를 쓰는 추론을 구현할 때는 학습과 같은 형식(10.13절)을 재현해야 한다.
- 수치 검사는 정답 주석이 있는 원천(표, 차트, 장면 글자, 사진의 개수와 캡션)에만 적용된다. 다른 원천은 검토에만 의존한다.
- 끝난 실행은 새 목표로 연장되지 않는다(`finished_run_requires_new_explicit_plan_for_new_objective`). 합성 결과를 가진 실행은 `migrate`할 수 없다.
- 승인율, 수량, 동시성, 처리량만으로 학습 뒤 성능을 보장하지 않는다.
