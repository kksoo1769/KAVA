#!/usr/bin/env python3
"""KLaVA-2 MLX 언어 모델 폴더를 준비하고 검증하는 명령줄 도구."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
from pathlib import Path
from typing import Any, Optional

from kava.paths import REPO_ROOT

from . import default_ckpt_dir, mlx_root

DEFAULT_MODEL_ID = "LGAI-EXAONE/EXAONE-4.0-1.2B"
# KLAVA_CKPT 를 존중한다. 서버(runtime.py)가 읽는 것과 같은 규칙이어야 한다.
DEFAULT_CKPT = Path(default_ckpt_dir())

GIB = 1024**3

# 변환 뒤 원본에서 복원할 토크나이저 파일
TOKENIZER_FILES = (
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
)

# 토크나이저와 도구 템플릿 검증에 사용할 고정 입력
_VERIFY_MESSAGES = [
    {"role": "user", "content": "서울 날씨 알려줘"},
]
_VERIFY_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "도시의 현재 날씨를 조회한다.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "도시 이름"}},
                "required": ["city"],
            },
        },
    }
]

# verify 서브커맨드가 쓰는 고정 한국어 프롬프트. 매번 같은 입력이어야 출력 비교가 된다.
VERIFY_PROMPT = "임진왜란이 일어난 연도와 그 당시 조선의 왕을 알려주세요."
VERIFY_MAX_TOKENS = 16


# 공통 유틸
def _hr(title: str) -> None:
    print("=" * 78)
    print(title)
    print("=" * 78)


def _fmt_bytes(n: Optional[float]) -> str:
    if n is None:
        return "n/a"
    v = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(v) < 1024 or unit == "TiB":
            return f"{v:,.2f} {unit}"
        v /= 1024
    return f"{v}"


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """텐서 데이터를 불러오지 않고 safetensors 헤더만 읽는다."""
    with path.open("rb") as fh:
        raw = fh.read(8)
        if len(raw) < 8:
            raise ValueError(f"safetensors 헤더를 읽을 수 없다(파일이 너무 짧다): {path}")
        n = struct.unpack("<Q", raw)[0]
        if n <= 0 or n > 256 * 1024 * 1024:
            raise ValueError(f"safetensors 헤더 길이가 이상하다({n}): {path}")
        return json.loads(fh.read(n).decode("utf-8"))


def resolve_model_id(ckpt: Path) -> tuple[str, str]:
    """체크포인트 meta.json 에서 베이스 모델 ID를 읽는다. 실패하면 기본값.

    반환: (model_id, 출처 설명)
    """
    meta_path = ckpt / "meta.json"
    if not meta_path.is_file():
        return DEFAULT_MODEL_ID, f"meta.json 없음 ({meta_path}): 기본값 사용"
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception as exc: # noqa: BLE001
        return DEFAULT_MODEL_ID, f"meta.json 파싱 실패({exc}): 기본값 사용"
    mid = meta.get("exaone_id")
    if not mid:
        return DEFAULT_MODEL_ID, f"meta.json 에 exaone_id 없음: 기본값 사용"
    return str(mid), f"{meta_path}의 exaone_id"


def hub_cache_root() -> Path:
    """HF 허브 캐시 루트. 환경변수를 존중한다."""
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def resolve_snapshot(model_id: str) -> tuple[Optional[Path], str]:
    """필요한 파일이 있는 최신 로컬 스냅샷을 찾는다."""
    root = hub_cache_root()
    repo_dir = root / ("models--" + model_id.replace("/", "--"))
    if not repo_dir.is_dir():
        return None, f"허브 캐시에 없음: {repo_dir}"
    snaps_dir = repo_dir / "snapshots"
    if not snaps_dir.is_dir():
        return None, f"snapshots/ 없음: {snaps_dir}"

    candidates: list[tuple[float, Path]] = []
    rejected: list[str] = []
    for snap in sorted(snaps_dir.iterdir()):
        if not snap.is_dir():
            continue
        has_config = (snap / "config.json").is_file()
        has_weights = bool(list(snap.glob("model*.safetensors")))
        if has_config and has_weights:
            candidates.append((snap.stat().st_mtime, snap))
        else:
            missing = []
            if not has_config:
                missing.append("config.json")
            if not has_weights:
                missing.append("model*.safetensors")
            rejected.append(f"{snap.name}({','.join(missing)} 없음)")

    if not candidates:
        note = f"쓸 만한 스냅샷 없음: {snaps_dir}"
        if rejected:
            note += " | 후보 탈락: " + ", ".join(rejected)
        return None, note

    candidates.sort()
    chosen = candidates[-1][1]
    note = f"스냅샷 {len(candidates)}개 중 최신 선택 (rev={chosen.name})"
    if rejected:
        note += f" | 탈락 {len(rejected)}개"
    return chosen, note


def snapshot_weight_bytes(snapshot: Path) -> int:
    """스냅샷 안 safetensors 총 바이트. 심볼릭 링크를 따라간다."""
    total = 0
    for p in snapshot.glob("model*.safetensors"):
        try:
            total += p.resolve().stat().st_size
        except OSError:
            pass
    return total


def estimate_output_bytes(src_weight_bytes: int) -> int:
    """출력 크기 추정. bf16 변환은 dtype이 그대로라 원본 가중치 크기와 같다."""
    return src_weight_bytes


def disk_guard(
    target_dir: Path,
    projected_bytes: int,
    min_free_gb: float,
    *,
    label: str,
) -> tuple[bool, str]:
    """변환 후 남을 공간을 계산하고, 하한 아래면 거부한다.

    반환: (진행해도 되는가, 사람이 읽을 설명)
    """
    probe = target_dir
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    free_before = usage.free
    free_after = free_before - projected_bytes
    min_free = int(min_free_gb * GIB)

    lines = [
        f"  마운트 지점 기준 : {probe}",
        f"  변환 전 여유     : {_fmt_bytes(free_before)}",
        f"  예상 출력 크기   : {_fmt_bytes(projected_bytes)}  ({label}, 추정치 +15% 여유 포함)",
        f"  변환 후 여유(추정): {_fmt_bytes(free_after)}",
        f"  하한(--min-free-gb): {_fmt_bytes(min_free)}",
    ]
    if free_after < min_free:
        lines.append(
            f"  판정: 거부: 변환 후 여유 {_fmt_bytes(free_after)} < 하한 {_fmt_bytes(min_free)}. "
            "디스크가 꽉 차면 macOS가 스왑 파일을 늘리지 못해 시스템 전체가 멈출 수 있다."
        )
        return False, "\n".join(lines)
    lines.append("  판정: 통과")
    return True, "\n".join(lines)


# 토크나이저 복원과 검증
def restore_tokenizer_files(snapshot: Path, out_dir: Path) -> list[str]:
    """원본 스냅샷의 토크나이저 파일을 변환 결과 위에 덮어쓴다."""
    restored: list[str] = []
    for name in TOKENIZER_FILES:
        src = snapshot / name
        if not src.is_file():
            continue
        dst = out_dir / name
        before = dst.stat().st_size if dst.is_file() else 0
        shutil.copyfile(src.resolve(), dst) # resolve(): 허브 캐시는 심볼릭 링크다
        after = dst.stat().st_size
        restored.append(f"{name}: {before:,} B: {after:,} B")
    return restored


def verify_tokenizer(model_dir: Path) -> list[str]:
    """토크나이저만 로드해서 두 가지를 확인한다. 모델 가중치는 로드하지 않는다.

    문제 목록을 반환한다(비어 있으면 정상).
    """
    problems: list[str] = []
    try:
        from transformers import AutoTokenizer # noqa: PLC0415
    except ImportError as exc:
        return [f"transformers import 실패: 토크나이저 검증 불가: {exc}"]

    try:
        tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    except Exception as exc: # noqa: BLE001
        return [f"토크나이저 로드 실패: {type(exc).__name__}: {exc}"]

    # 종료 토큰 id를 확인한다
    eot = tok.convert_tokens_to_ids("[|endofturn|]")
    unk = getattr(tok, "unk_token_id", None)
    if eot is None or (unk is not None and eot == unk):
        problems.append(f"[|endofturn|] 가 실제 토큰으로 풀리지 않는다 (id={eot}, unk={unk})")
    else:
        print(f"  OK   [|endofturn|]: id {eot}")
        # 설정의 eos_token_id와 실제 토큰 id를 비교한다
        cfg_path = model_dir / "config.json"
        if cfg_path.is_file():
            try:
                cfg_eos = json.loads(cfg_path.read_text(encoding="utf-8")).get("eos_token_id")
            except Exception: # noqa: BLE001
                cfg_eos = None
            if isinstance(cfg_eos, int) and cfg_eos != eot:
                problems.append(
                    f"config.json eos_token_id={cfg_eos} 인데 [|endofturn|]={eot}: 불일치"
                )
            elif isinstance(cfg_eos, int):
                print(f"  OK   config.json eos_token_id={cfg_eos} 와 일치")

    # 도구 호출 템플릿을 확인한다
    try:
        prompt = tok.apply_chat_template(
            _VERIFY_MESSAGES,
            tools=_VERIFY_TOOLS,
            add_generation_prompt=True,
            tokenize=False,
        )
    except Exception as exc: # noqa: BLE001
        problems.append(f"apply_chat_template(tools=...) 실패: {type(exc).__name__}: {exc}")
        return problems

    if "<tool_call>" not in prompt:
        problems.append(
            "apply_chat_template(tools=...) 결과에 <tool_call> 이 없다: "
            "chat_template.jinja 가 유실됐거나 도구 분기를 타지 않았다"
        )
    else:
        print(f"  OK   apply_chat_template(tools=...) 에 <tool_call> 포함 ({len(prompt):,}자)")

    if "get_weather" not in prompt:
        problems.append("도구 이름(get_weather)이 템플릿 출력에 없다: 도구가 전달되지 않았다")

    return problems


# convert-base
def out_dir_for_base(ckpt: str | os.PathLike | None = None) -> Path:
    """<ckpt>/mlx/exaone4-1.2b-bf16. convert-full 이 설정 파일과 토크나이저를 가져오는 원래 EXAONE 변환본이다."""
    return mlx_root(ckpt) / "exaone4-1.2b-bf16"


def cmd_convert_base(args) -> int:
    _hr("convert-base: bf16" + ("  [DRY RUN]" if args.dry_run else ""))

    ckpt = Path(args.ckpt).expanduser()
    model_id, id_src = resolve_model_id(ckpt)
    print(f"모델 ID        : {model_id}")
    print(f"  출처         : {id_src}")

    snapshot, snap_note = resolve_snapshot(model_id)
    print(f"허브 캐시 루트 : {hub_cache_root()}")
    if snapshot is None:
        print(f"로컬 스냅샷    : 없음: {snap_note}")
        if not args.allow_download:
            print(
                "\n거부: 로컬 스냅샷을 못 찾았다. 저장소 ID를 그대로 넘기면 허브에서\n"
                "      약 2.4 GiB를 새로 받는다. 받으려면 --allow-download 를 명시하라."
            )
            return 1
        source = model_id
        src_weight_bytes = 2_600_000_000 # 다운로드 전이라 실측 불가. 알려진 대략치.
        print("경고: --allow-download 지정됨: 허브에서 새로 받을 수 있다.")
    else:
        source = str(snapshot)
        src_weight_bytes = snapshot_weight_bytes(snapshot)
        print(f"로컬 스냅샷    : {snapshot}")
        print(f"  선택 근거    : {snap_note}")
        print(f"  가중치 크기  : {_fmt_bytes(src_weight_bytes)}")
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
                     "chat_template.jinja", "special_tokens_map.json"):
            p = snapshot / name
            mark = "OK  " if p.is_file() else "MISS"
            size = f"{p.resolve().stat().st_size:>12,} B" if p.is_file() else " " * 14
            print(f"  {mark} {name:26s}{size}")

    out_dir = Path(args.out).expanduser() if args.out else out_dir_for_base(ckpt)
    print(f"\n출력 경로      : {out_dir}")
    if out_dir.exists():
        print(
            "  주의: 이미 존재한다. mlx_lm.convert 는 기존 경로에 쓰기를 거부한다.\n"
            "        지우고 다시 만들거나 --out 으로 다른 경로를 주어야 한다."
        )

    projected = estimate_output_bytes(src_weight_bytes)
    label = "bf16"
    print("\n디스크 가드")
    ok, report = disk_guard(out_dir, projected, args.min_free_gb, label=label)
    print(report)

    print("\n변환 인자 (mlx_lm.convert.convert)")
    conv_kwargs: dict[str, Any] = {
        "hf_path": source,
        "mlx_path": str(out_dir),
        "quantize": False,
        "dtype": args.dtype,
    }
    for k, v in conv_kwargs.items():
        print(f"  {k:16s} = {v!r}")

    if args.dry_run:
        print("\nDRY RUN: 여기서 멈춘다. 가중치는 읽지도 쓰지도 않았다.")
        print("다음 단계 (실제 변환):")
        print("  python -m kava.serving.klava_mlx.convert convert-base")
        # dry-run은 거부 판정을 출력해도 성공으로 끝낸다
        return 0

    if not ok:
        print("\n중단: 디스크 가드 거부. --min-free-gb 를 낮추려면 그 위험을 이해하고 하라.")
        return 2
    if out_dir.exists():
        print(f"\n중단: 출력 경로가 이미 있다: {out_dir}")
        return 2

    out_dir.parent.mkdir(parents=True, exist_ok=True)

    from mlx_lm.convert import convert # noqa: PLC0415  (import 시점 부작용 회피)

    print("\n[convert] 시작")
    convert(**conv_kwargs)
    print("[convert] 완료")

    actual = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    print(f"실제 출력 크기 : {_fmt_bytes(actual)} (추정 {_fmt_bytes(projected)})")

    if snapshot is not None:
        print("\n토크나이저 원본 복원")
        for line in restore_tokenizer_files(snapshot, out_dir):
            print(f"  복원 {line}")
    else:
        print("\n토크나이저 복원 건너뜀: 로컬 스냅샷 경로를 모른다(허브에서 직접 받았다)")

    print("\n토크나이저 검증")
    problems = verify_tokenizer(out_dir)
    if problems:
        print("검증 실패:")
        for p in problems:
            print("  -", p)
        return 3
    print("\n완료:", out_dir)
    return 0


# convert-full
# 언어 모델 폴더(<ckpt>/mlx/ 아래). 서버는 KLAVA_MLX_QUANT 값으로 고른다.
# bf16 은 convert-full, q8 은 convert-q8 이 만든다. mix45_g64(민감한 층 120개는 5비트, 나머지는 4비트, 그룹 64)는
# 이미지가 들어간 보정 자료가 필요해서 kava.serving.klava_mlx.quantize 로 만든다(공개 가중치에도 들어 있다).
LM_DIR_NAMES = {"bf16": "klava-lm-bf16", "q8": "klava-lm-q8", "mix45_g64": "klava-lm-mix45_g64"}
FULL_DIR_NAME = LM_DIR_NAMES["bf16"]


def out_dir_for_full(ckpt: str | os.PathLike | None = None) -> Path:
    """<ckpt>/mlx/klava-lm-bf16. 이름은 runtime이 찾는 폴더 이름과 맞아야 한다."""
    return mlx_root(ckpt) / FULL_DIR_NAME


def cmd_convert_full(args) -> int:
    """전체 미세조정한 언어 모델(language_model.safetensors)을 MLX bf16 폴더로 바꾼다.

    KLaVA-2는 LoRA 어댑터가 없고, 학습한 언어 모델 전체가 fp32로 저장되어 있다.
    텐서 이름과 크기는 MLX의 EXAONE-4 모델과 같으므로 이름은 그대로 두고
    dtype만 bf16으로 바꾼다. 설정과 토크나이저 파일은 기반 모델 폴더에서 복사한다.
    """
    _hr("convert-full: bf16" + ("  [DRY RUN]" if args.dry_run else ""))

    ckpt = Path(args.ckpt).expanduser()
    src = ckpt / "language_model.safetensors"
    base = Path(args.base).expanduser()
    out_dir = Path(args.out).expanduser() if args.out else out_dir_for_full(ckpt)
    print(f"원본 가중치     : {src}")
    print(f"설정, 토크나이저: {base}")
    print(f"출력 경로       : {out_dir}")

    if not src.is_file():
        print(f"\n중단: 원본 가중치가 없다: {src}")
        return 1
    if not (base / "config.json").is_file():
        print(f"\n중단: 기반 모델 폴더에 config.json 이 없다: {base}")
        return 1
    if out_dir.exists():
        print(f"\n중단: 출력 경로가 이미 있다. 지우고 다시 실행한다: {out_dir}")
        return 2

    # fp32(4바이트)를 bf16(2바이트)으로 바꾸므로 원본의 절반 정도가 된다
    projected = estimate_output_bytes(src.stat().st_size // 2)
    print("\n디스크 가드")
    ok, report = disk_guard(out_dir, projected, args.min_free_gb, label="bf16")
    print(report)
    if args.dry_run:
        print("\nDRY RUN: 여기서 멈춘다. 가중치는 읽지도 쓰지도 않았다.")
        return 0
    if not ok:
        print("\n중단: 디스크 가드 거부.")
        return 2

    import mlx.core as mx # noqa: PLC0415

    weights = mx.load(str(src))
    # EXAONE-4는 출력층(lm_head)이 입력 임베딩 행렬을 그대로 다시 쓴다(tie_word_embeddings).
    # 체크포인트에는 둘 다 저장되어 있으니, 정말 같은지 확인한 뒤 lm_head를 뺀다.
    head = weights.pop("lm_head.weight")
    if not mx.array_equal(head, weights["model.embed_tokens.weight"]).item():
        print("\n중단: lm_head.weight 와 model.embed_tokens.weight 가 다르다. 묶인 가중치가 아니다.")
        return 3
    del head

    weights = {key: value.astype(mx.bfloat16) for key, value in weights.items()}
    out_dir.mkdir(parents=True)
    mx.save_safetensors(str(out_dir / "model.safetensors"), weights, metadata={"format": "mlx"})
    print(f"\n저장: model.safetensors, 텐서 {len(weights)}개")

    print("\n설정과 토크나이저 복사")
    for name in ("config.json", "generation_config.json", *TOKENIZER_FILES):
        if (base / name).is_file():
            shutil.copyfile(base / name, out_dir / name)
            print(f"  복사 {name}")

    print("\n토크나이저 검증")
    problems = verify_tokenizer(out_dir)
    if problems:
        print("검증 실패:")
        for p in problems:
            print("  -", p)
        return 3

    print("\n표지 행 확인")
    problem = check_converted_markers(out_dir, ckpt)
    if problem:
        print(f"검증 실패: {problem}")
        return 3
    print("\n완료:", out_dir)
    return 0


def check_converted_markers(model_dir: Path, ckpt: Path) -> Optional[str]:
    """변환한 언어 모델 폴더의 표지 행이 체크포인트의 학습 값과 같은지 본다. 문제가 없으면 None 을 돌려준다.

    서버도 뜰 때 같은 확인을 한다(model.check_marker_rows). 변환 단계에서 먼저 막아 잘못된 폴더가 남지 않게 한다.
    """
    from mlx_lm.utils import load_model # noqa: PLC0415

    from .model import MARKER_EMBEDDINGS_FILE, MARKER_TOLERANCE, _klava_get_classes, check_marker_rows # noqa: PLC0415

    lm, cfg = load_model(model_dir, get_model_classes=_klava_get_classes)
    try:
        diff = check_marker_rows(lm, ckpt / MARKER_EMBEDDINGS_FILE, int(cfg["hidden_size"]), model_dir)
    except (RuntimeError, FileNotFoundError) as exc:
        return str(exc)
    print(f"  최대 차이 {diff:.5f} (허용 {MARKER_TOLERANCE})")
    return None


# convert-q8
# 8비트 affine 양자화, 64개 값마다 scale 과 bias 를 하나씩 둔다(mlx-lm 기본 그룹 크기)
Q8_BITS = 8
Q8_GROUP_SIZE = 64


def cmd_convert_q8(args) -> int:
    """convert-full 이 만든 bf16 언어 모델 폴더를 8비트로 줄여 <ckpt>/mlx/klava-lm-q8 을 만든다.

    서빙 기본 구성이다(근거는 runtime.py 의 DEFAULT_QUANT 주석). 비전 인코더와 커넥터는 체크포인트의
    bf16 그대로 쓰고, 언어 모델의 선형층과 임베딩(출력층과 공유)만 8비트로 줄인다.
    """
    _hr("convert-q8: 8bit" + ("  [DRY RUN]" if args.dry_run else ""))

    ckpt = Path(args.ckpt).expanduser()
    src_dir = Path(args.src).expanduser() if args.src else out_dir_for_full(ckpt)
    out_dir = Path(args.out).expanduser() if args.out else mlx_root(ckpt) / LM_DIR_NAMES["q8"]
    print(f"bf16 언어 모델 : {src_dir}")
    print(f"표지 행 기준   : {ckpt}")
    print(f"출력 경로      : {out_dir}")
    print(f"양자화         : {Q8_BITS}비트 affine, 그룹 {Q8_GROUP_SIZE}")

    if not (src_dir / "config.json").is_file():
        print(f"\n중단: bf16 언어 모델 폴더가 없다: {src_dir}. convert-full 을 먼저 실행한다.")
        return 1
    if out_dir.exists():
        print(f"\n중단: 출력 경로가 이미 있다. 지우고 다시 실행한다: {out_dir}")
        return 2

    # 8비트는 bf16(16비트)의 절반에 그룹마다 붙는 scale 과 bias 가 더해져 원본의 약 55% 가 된다
    src_bytes = sum(f.stat().st_size for f in src_dir.glob("*.safetensors"))
    projected = estimate_output_bytes(src_bytes * 55 // 100)
    print("\n디스크 가드")
    ok, report = disk_guard(out_dir, projected, args.min_free_gb, label="q8")
    print(report)
    if args.dry_run:
        print("\nDRY RUN: 여기서 멈춘다. 가중치는 읽지도 쓰지도 않았다.")
        return 0
    if not ok:
        print("\n중단: 디스크 가드 거부.")
        return 2

    # 원본부터 이 체크포인트의 학습 값이 들어 있어야 한다
    print("\n원본 표지 행 확인")
    problem = check_converted_markers(src_dir, ckpt)
    if problem:
        print(f"중단: {problem}")
        return 3

    from mlx_lm import convert as mlx_lm_convert # noqa: PLC0415

    print("\n양자화")
    mlx_lm_convert(hf_path=str(src_dir), mlx_path=str(out_dir), quantize=True,
                   q_bits=Q8_BITS, q_group_size=Q8_GROUP_SIZE)

    # mlx-lm 이 토크나이저 설정을 다시 저장하므로 bf16 폴더의 파일로 되돌린다(서빙과 같은 토크나이저와 템플릿)
    print("\n토크나이저 파일 되돌리기")
    for line in restore_tokenizer_files(src_dir, out_dir):
        print("  ", line)
    if (src_dir / "generation_config.json").is_file():
        shutil.copyfile(src_dir / "generation_config.json", out_dir / "generation_config.json")

    print("\n토크나이저 검증")
    problems = verify_tokenizer(out_dir)
    if problems:
        print("검증 실패:")
        for p in problems:
            print("  -", p)
        return 3

    print("\n변환본 표지 행 확인")
    problem = check_converted_markers(out_dir, ckpt)
    if problem:
        shutil.rmtree(out_dir)
        print(f"검증 실패: {problem}\n잘못 만들어진 폴더라서 지웠다: {out_dir}")
        return 3

    size = sum(f.stat().st_size for f in out_dir.glob("*.safetensors"))
    print(f"\n완료: {out_dir} ({_fmt_bytes(size)})")
    return 0


# verify
def cmd_verify(args) -> int:
    ckpt = Path(args.ckpt).expanduser()
    # --model 을 안 주면 convert-full 이 만든 bf16 언어 모델 폴더를 검증한다
    model_dir = Path(args.model).expanduser() if args.model else out_dir_for_full(ckpt)
    if not model_dir.is_absolute():
        model_dir = (REPO_ROOT / model_dir).resolve()

    _hr(f"verify: {model_dir.name}" + ("  [DRY RUN]" if args.dry_run else ""))

    print(f"모델 디렉터리  : {model_dir}")
    problems: list[str] = []
    if not model_dir.is_dir():
        problems.append(f"디렉터리 없음: {model_dir}")
    else:
        weights = sorted(model_dir.glob("*.safetensors"))
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
            p = model_dir / name
            mark = "OK  " if p.is_file() else "MISS"
            print(f"  {mark} {name}")
            if not p.is_file():
                problems.append(f"파일 없음: {name}")
        print(f"  {'OK  ' if weights else 'MISS'} *.safetensors  ({len(weights)}개, "
              f"{_fmt_bytes(sum(p.stat().st_size for p in weights))})")
        if not weights:
            problems.append("safetensors 가중치 없음")
        cfg_p = model_dir / "config.json"
        if cfg_p.is_file():
            cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            q = cfg.get("quantization")
            print(f"  model_type   = {cfg.get('model_type')}")
            print(f"  eos_token_id = {cfg.get('eos_token_id')}")
            print(f"  quantization = {q if q else '없음 (비양자화)'}")
            if cfg.get("model_type") != "exaone4":
                problems.append(f"model_type 이 exaone4 가 아니다: {cfg.get('model_type')}")

    print(f"\n생성 계획      : greedy {VERIFY_MAX_TOKENS} 토큰")
    print(f"  프롬프트     : {VERIFY_PROMPT}")

    if args.dry_run:
        if problems:
            print("\n확인된 문제:")
            for p in problems:
                print("  -", p)
        print("\nDRY RUN: 여기서 멈춘다. 모델을 로드하지 않았다.")
        return 0

    if problems:
        print("\n중단: 로드 전 검사에서 문제가 있다.")
        for p in problems:
            print("  -", p)
        return 2

    import mlx.core as mx # noqa: PLC0415
    from mlx_lm import load, stream_generate # noqa: PLC0415

    mx.reset_peak_memory()
    print("\n[load] ...")
    model, tokenizer = load(str(model_dir))
    print(f"[load] 완료. eos_token_ids={sorted(tokenizer.eos_token_ids)}")

    prompt_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": VERIFY_PROMPT}],
        add_generation_prompt=True,
        tokenize=True,
    )
    print(f"[gen] 프롬프트 {len(prompt_ids)} 토큰, greedy {VERIFY_MAX_TOKENS} 토큰 생성")

    pieces: list[str] = []
    ids: list[int] = []
    for resp in stream_generate(model, tokenizer, prompt_ids, max_tokens=VERIFY_MAX_TOKENS):
        pieces.append(resp.text)
        ids.append(resp.token)
    text = "".join(pieces)

    print("\n--- 생성 결과 ---")
    print(text)
    print("--- 끝 ---")
    print(f"토큰 {len(ids)}개: {ids}")
    print(f"mx.get_peak_memory() = {mx.get_peak_memory():,} B ({_fmt_bytes(mx.get_peak_memory())})")
    print(f"mx.get_active_memory() = {_fmt_bytes(mx.get_active_memory())}")
    print(f"mx.get_cache_memory()  = {_fmt_bytes(mx.get_cache_memory())}")

    if not text.strip():
        print("\n실패: 생성 결과가 비어 있다.")
        return 3
    return 0


# CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m kava.serving.klava_mlx.convert",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "MLX 모델 아티팩트 준비 (<ckpt_dir>/mlx/ 아래에 만든다).\n\n"
            f"현재 기본 ckpt : {DEFAULT_CKPT}\n"
            f"현재 기본 출력 : {mlx_root(DEFAULT_CKPT)}\n\n"
            "예:\n"
            "  python -m kava.serving.klava_mlx.convert convert-base --dry-run\n"
            "  python -m kava.serving.klava_mlx.convert convert-full --base <convert-base 결과 폴더>\n"
            "  python -m kava.serving.klava_mlx.convert convert-q8\n"
        ),
        epilog=(
            "모든 서브커맨드에 --dry-run 이 있다. 변환본은 수 GB를 차지하므로\n"
            "실제 변환 전에 --dry-run으로 예상 크기와 디스크 상태를 확인한다.\n"
        ),
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def _common(sp):
        sp.add_argument("--dry-run", action="store_true",
                        help="무엇을 할지만 출력하고 가중치는 건드리지 않은 채 종료한다(exit 0).")
        sp.add_argument("--min-free-gb", type=float, default=6.0,
                        help="변환 후 남아 있어야 하는 최소 여유 공간(GiB). 기본 6.0. "
                             "이 아래로 내려가면 변환을 거부한다.")
        return sp

    # 베이스 모델 검증
    cb = _common(sub.add_parser(
        "convert-base",
        help="베이스 EXAONE 을 MLX bf16 포맷으로 변환",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="베이스 EXAONE 을 <ckpt>/mlx/exaone4-1.2b-bf16/ 로 변환한다.",
    ))
    cb.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16",
                    help="가중치 dtype. 기본 bfloat16: torch 베이스라인이 bfloat16 이라 맞춘 것.")
    cb.add_argument("--ckpt", default=str(DEFAULT_CKPT),
                    help="meta.json 에서 exaone_id 를 읽고, 출력 경로도 여기서 파생시킨다. "
                         "기본값은 KLAVA_CKPT 또는 저장소 기본 체크포인트.")
    cb.add_argument("--out", default=None,
                    help="출력 경로 (기본: <ckpt>/mlx/exaone4-1.2b-bf16)")
    cb.add_argument("--allow-download", action="store_true",
                    help="로컬 스냅샷이 없을 때 허브에서 받는 것을 허용한다. 기본은 거부다"
                         "(2.4 GiB 를 다시 받을 여유가 없다).")
    cb.set_defaults(func=cmd_convert_base)

    # 전체 미세조정 언어 모델 변환
    cf = _common(sub.add_parser(
        "convert-full",
        help="전체 미세조정한 KLaVA 언어 모델을 MLX bf16 포맷으로 변환",
        description="<ckpt>/language_model.safetensors 를 <ckpt>/mlx/klava-lm-bf16/ 로 변환한다.",
    ))
    cf.add_argument("--ckpt", default=str(DEFAULT_CKPT),
                    help="language_model.safetensors 가 있는 체크포인트 디렉터리. "
                         "기본값은 KLAVA_CKPT 또는 저장소 기본 체크포인트.")
    cf.add_argument("--base", required=True,
                    help="config.json 과 토크나이저 파일을 가져올 EXAONE-4.0-1.2B 폴더 "
                         "(예: convert-base 결과 폴더)")
    cf.add_argument("--out", default=None, help="출력 경로 (기본: <ckpt>/mlx/klava-lm-bf16)")
    cf.set_defaults(func=cmd_convert_full)

    # 8비트 변환(서빙 기본 구성)
    cq = _common(sub.add_parser(
        "convert-q8",
        help="bf16 언어 모델 폴더를 8비트로 줄인다(서빙 기본 구성)",
        description="<ckpt>/mlx/klava-lm-bf16/ 을 8비트(affine, 그룹 64)로 줄여 <ckpt>/mlx/klava-lm-q8/ 을 만든다.",
    ))
    cq.add_argument("--ckpt", default=str(DEFAULT_CKPT),
                    help="표지 행 기준(marker_embeddings.safetensors)과 기본 경로를 가져올 체크포인트 디렉터리.")
    cq.add_argument("--src", default=None, help="bf16 언어 모델 폴더 (기본: <ckpt>/mlx/klava-lm-bf16)")
    cq.add_argument("--out", default=None, help="출력 경로 (기본: <ckpt>/mlx/klava-lm-q8)")
    cq.set_defaults(func=cmd_convert_q8)

    # 전체 검증
    cv = _common(sub.add_parser(
        "verify",
        help="변환된 모델 스모크 테스트 (고정 한국어 프롬프트로 16토큰 greedy 생성)",
    ))
    cv.add_argument("--ckpt", default=str(DEFAULT_CKPT),
                    help="기본 모델 경로를 파생시킬 체크포인트 디렉터리.")
    cv.add_argument("--model", default=None,
                    help="검증할 MLX 모델 디렉터리 (기본: <ckpt>/mlx/klava-lm-bf16)")
    cv.set_defaults(func=cmd_verify)

    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
